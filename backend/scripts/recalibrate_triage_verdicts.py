"""Idempotent reconciliation for existing d1_triage_v2 rows under Stage-4 needs_review >= 0.50."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import settings
from app.db.connection import db_manager
from app.pipeline.ingestion_manager import (
    compute_needs_review_fused_score,
    is_strong_triage_signal,
)
from inference_worker.d1_service import D1TriageService, ROUTINE_BEHAVIORS


def _parse_json_field(raw: Any, default: Any) -> Any:
    if isinstance(raw, type(default)):
        return raw
    try:
        parsed = json.loads(str(raw or ""))
        return parsed if isinstance(parsed, type(default)) else default
    except Exception:
        return default


def reconstruct_pre_vlm_risk_and_flag(row: Dict[str, Any]) -> tuple[float, float]:
    """Recompute pre-VLM Stage-3 fused risk and peak flag from a persisted d1_triage_v2 row."""
    d1_risk = round(float(row.get("d1_risk_score", 0.0) or 0.0), 4)
    behavior = str(row.get("behavior_label") or "empty_corridor")
    flags = _parse_json_field(row.get("flags_json"), {})
    kin = _parse_json_field(row.get("kinematics_json"), {})
    kin_events = list(kin.get("events") or [])
    max_flag = round(max((float(v or 0.0) for v in flags.values()), default=0.0), 4)
    kin_floor = round(
        float(D1TriageService._compute_gated_kinematic_floor(kin_events, d1_risk, max_flag)),
        4,
    )
    non_routine_floor = (
        0.40
        if (behavior and behavior not in ROUTINE_BEHAVIORS and (d1_risk >= 0.28 or max_flag >= 0.42))
        else 0.0
    )
    pre_vlm_risk = round(
        float(min(1.0, max(d1_risk, 0.85 * max_flag, kin_floor, non_routine_floor))),
        4,
    )
    return pre_vlm_risk, max_flag


def recalibrate_d1_triage_table(
    triage_tbl: Any,
    videos_tbl: Any,
    apply: bool = False,
    backup_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan refuted rows and upgrade strong pre-VLM signals (>= D1_NEEDS_REVIEW_THRESHOLD) to needs_review."""
    triage_rows = triage_tbl.to_arrow().to_pylist()
    video_rows = videos_tbl.to_arrow().to_pylist() if videos_tbl is not None else []
    filename_by_vid = {
        str(v.get("id") or ""): str(v.get("filename") or "")
        for v in video_rows
        if v.get("id")
    }

    candidates: List[Dict[str, Any]] = []
    backup_rows: List[Dict[str, Any]] = []

    for row in triage_rows:
        if str(row.get("vlm_status") or "unverified") != "refuted":
            continue
        pre_vlm_risk, max_flag = reconstruct_pre_vlm_risk_and_flag(row)
        if not is_strong_triage_signal(pre_vlm_risk, max_flag):
            continue

        row_id = str(row.get("id") or "")
        vid = str(row.get("video_id") or "")
        new_fused = compute_needs_review_fused_score(pre_vlm_risk)
        new_priority = "high_risk" if new_fused >= float(settings.D1_RISK_THRESHOLD) else "routine"
        candidates.append({
            "id": row_id,
            "video_id": vid,
            "filename": filename_by_vid.get(vid, vid),
            "scene_id": str(row.get("scene_id") or ""),
            "d1_risk_score": round(float(row.get("d1_risk_score", 0.0) or 0.0), 4),
            "pre_vlm_risk": pre_vlm_risk,
            "max_flag": max_flag,
            "old_fused": round(float(row.get("fused_risk_score", 0.0) or 0.0), 4),
            "new_fused": new_fused,
            "new_status": "needs_review",
            "new_priority": new_priority,
        })
        backup_rows.append(dict(row))

    written_backup: Optional[str] = None
    updated_count = 0
    if apply and candidates:
        if backup_path is None:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = settings.DATA_DIR / "backups" / f"d1_triage_recalibrate_{stamp}.json"
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        with open(backup_path, "w", encoding="utf-8") as fh:
            json.dump(backup_rows, fh, ensure_ascii=False, indent=2, default=str)
        written_backup = str(backup_path)

        for cand in candidates:
            safe_id = cand["id"].replace("'", "''")
            triage_tbl.update(
                where=f"id = '{safe_id}'",
                values={
                    "vlm_status": "needs_review",
                    "vlm_confirmed": False,
                    "fused_risk_score": cand["new_fused"],
                    "caption_priority": cand["new_priority"],
                },
            )
            updated_count += 1

    return {
        "mode": "apply" if apply else "dry-run",
        "threshold": float(settings.D1_NEEDS_REVIEW_THRESHOLD),
        "total_rows_scanned": len(triage_rows),
        "upgradable_count": len(candidates),
        "updated_count": updated_count,
        "backup_path": written_backup,
        "candidates": candidates,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Recalibrate refuted d1_triage_v2 rows meeting needs_review threshold.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Inspect upgradable rows without writing (default).")
    group.add_argument("--apply", action="store_true", help="Backup matching rows and apply single-commit updates.")
    args = parser.parse_args(argv)

    triage_tbl = db_manager.get_table("d1_triage_v2")
    videos_tbl = db_manager.get_table("videos")
    summary = recalibrate_d1_triage_table(triage_tbl, videos_tbl, apply=bool(args.apply))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
