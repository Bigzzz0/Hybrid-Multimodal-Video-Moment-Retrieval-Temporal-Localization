"""Versioned storage helpers for production CapRL Q6 caption artifacts."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.core.logger import logger
from app.db.connection import db_manager
from app.inference.vlm_registry import VLMVariant, get_variant


def _now() -> str:
    return datetime.now().isoformat()


class VLMArtifactStore:
    @staticmethod
    def _add(table: Any, row: Dict[str, Any]) -> None:
        """Write only columns supported by an older additive table schema."""
        try:
            names = set(table.schema.names)
            row = {key: value for key, value in row.items() if key in names}
        except Exception:
            pass
        table.add([row])

    @staticmethod
    def metadata_id(video_id: str, backend: str) -> str:
        variant = get_variant(backend)
        return f"{video_id}:{variant.backend}:{variant.revision}:{settings.VLM_ARTIFACT_VERSION}"

    @staticmethod
    def _rows(table_name: str, where: Optional[str] = None, limit: int = 10000) -> List[Dict[str, Any]]:
        try:
            table = db_manager.get_table(table_name)
            search = table.search()
            if where:
                search = search.where(where)
            return search.limit(limit).to_list()
        except Exception:
            try:
                rows = db_manager.get_table(table_name).to_arrow().to_pylist()
                if where and " = '" in where:
                    key, value = where.split(" = '", 1)
                    rows = [row for row in rows if str(row.get(key)) == value.rstrip("'")]
                return rows[:limit]
            except Exception:
                return []

    @classmethod
    def metadata(cls, video_id: str, backend: str) -> Optional[Dict[str, Any]]:
        key = cls.metadata_id(video_id, backend)
        rows = cls._rows("vlm_artifact_metadata_v1", f"id = '{key}'", 1)
        return rows[0] if rows else None

    @classmethod
    def is_ready(cls, video_id: str, backend: str) -> bool:
        row = cls.metadata(video_id, backend)
        return bool(row and row.get("status") == "ready")

    @classmethod
    def set_metadata(
        cls,
        video_id: str,
        variant: VLMVariant,
        expected_count: int,
        completed_count: int,
        status: str,
        error_message: str = "",
        started_at: str = "",
        completed_at: str = "",
        fallback_count: int = 0,
        active_artifact_version: Optional[str] = None,
        pending_artifact_version: Optional[str] = None,
        build_status: Optional[str] = None,
    ) -> None:
        table = db_manager.get_table("vlm_artifact_metadata_v1")
        key = cls.metadata_id(video_id, variant.backend)
        try:
            table.delete(f"id = '{key}'")
        except Exception:
            pass
        active_version = active_artifact_version
        if active_version is None:
            active_version = settings.VLM_ARTIFACT_VERSION if status == "ready" else ""
        cls._add(table, {
            "id": key,
            "video_id": video_id,
            "vlm_backend": variant.backend,
            "model_id": variant.model_id,
            "model_revision": variant.revision,
            "expected_count": int(expected_count),
            "completed_count": int(completed_count),
            "status": status,
            "error_message": error_message,
            "started_at": started_at or _now(),
            "completed_at": completed_at,
            "active_artifact_version": active_version,
            "pending_artifact_version": pending_artifact_version or "",
            "build_status": build_status or status,
            "fallback_count": int(fallback_count),
        })

    @classmethod
    def save_caption(cls, video_id: str, variant: VLMVariant, source_kind: str, source_id: str, t_start: float, t_end: float, timestamps: List[float], response: Any, prompt_version: str, artifact_version: Optional[str] = None) -> str:
        version = artifact_version or settings.VLM_ARTIFACT_VERSION
        key = ":".join([video_id, variant.backend, source_kind, source_id, version])
        table = db_manager.get_table("vlm_caption_artifacts_v1")
        try:
            table.delete(f"id = '{key}'")
        except Exception:
            pass
        structured = {
            "summary": getattr(response, "summary", ""),
            "objects": list(getattr(response, "objects", []) or []),
            "attributes": list(getattr(response, "attributes", []) or []),
            "actions": list(getattr(response, "actions", []) or []),
            "relations": list(getattr(response, "relations", []) or []),
            "temporal_events": list(getattr(response, "temporal_events", []) or []),
            "uncertainty": list(getattr(response, "uncertainty", []) or []),
            "confirmed_anomaly": getattr(response, "confirmed_anomaly", None),
            "action_tags": list(getattr(response, "action_tags", []) or []),
            "confirmation_reason": str(getattr(response, "confirmation_reason", "") or ""),
        }
        now = _now()
        cls._add(table, {
            "id": key, "video_id": video_id, "source_kind": source_kind, "source_id": source_id,
            "t_start": float(t_start), "t_end": float(t_end),
            "sampled_timestamps": [float(x) for x in timestamps],
            "caption_text": str(getattr(response, "text", "") or getattr(response, "summary", "")),
            "structured_json": json.dumps(structured, ensure_ascii=False),
            "vlm_backend": variant.backend, "model_id": variant.model_id, "model_revision": variant.revision,
            "quantization": variant.quantization, "input_mode": variant.input_mode,
            "artifact_version": version, "prompt_version": prompt_version,
            "status": "ready", "load_ms": float(getattr(response, "load_ms", 0.0) or 0.0),
            "inference_ms": float(getattr(response, "inference_ms", 0.0) or 0.0),
            "json_valid": bool(getattr(response, "json_valid", False)),
            "fallback_used": bool(settings.CAPTION_FALLBACK_BACKEND) and variant.backend == settings.CAPTION_FALLBACK_BACKEND,
            "created_at": now, "last_accessed_at": now,
        })
        return key

    @classmethod
    def _select_ready_captions(
        cls,
        video_id: str,
        rows: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]],
        variant: VLMVariant,
        fallback_backend: str,
        fallback_model_id: str,
        require_ready: bool,
        artifact_version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        active_version = ""
        if metadata:
            active_version = str(metadata.get("active_artifact_version") or "")
            if not active_version and metadata.get("status") == "ready":
                # Compatibility with the first additive schema revision.
                active_version = settings.VLM_ARTIFACT_VERSION
        if require_ready and not active_version:
            return []
        selected_version = artifact_version or active_version
        if not require_ready and not selected_version and metadata:
            selected_version = str(metadata.get("pending_artifact_version") or "")
        if not selected_version:
            selected_version = settings.VLM_ARTIFACT_VERSION

        allowed = {variant.backend, "d1_triage_v1"}
        if fallback_backend and fallback_backend != variant.backend:
            allowed.add(fallback_backend)

        output = []
        for row in rows:
            row_backend = str(row.get("vlm_backend", ""))
            if row_backend not in allowed or row.get("artifact_version") != selected_version or row.get("status") != "ready":
                continue
            if row_backend == variant.backend and row.get("model_revision") != variant.revision and row.get("model_id") != settings.D1_MODEL_ID:
                continue
            if fallback_backend and row_backend == fallback_backend and fallback_model_id and row.get("model_id") != fallback_model_id:
                continue
            output.append({
                "id": str(row.get("source_id", row.get("id", ""))),
                "video_id": video_id,
                "caption": str(row.get("caption_text", "")),
                "caption_status": "generated",
                "source_kind": row.get("source_kind", "scene"),
                "t_start": float(row.get("t_start", 0.0) or 0.0),
                "t_end": float(row.get("t_end", 0.0) or 0.0),
                "vlm_backend": row_backend,
                "structured_json": str(row.get("structured_json", "") or ""),
            })
        return output

    @staticmethod
    def _fallback_backend_info() -> tuple[str, str]:
        fallback_backend = str(settings.CAPTION_FALLBACK_BACKEND or "").strip()
        fallback_model_id = ""
        if fallback_backend:
            try:
                fallback_model_id = get_variant(fallback_backend).model_id
            except ValueError:
                fallback_model_id = settings.QWEN_VL_MODEL_ID
        return fallback_backend, fallback_model_id

    @classmethod
    def caption_rows(cls, video_id: str, backend: str, require_ready: bool = True, artifact_version: Optional[str] = None) -> List[Dict[str, Any]]:
        variant = get_variant(backend)
        metadata = cls.metadata(video_id, variant.backend)
        fallback_backend, fallback_model_id = cls._fallback_backend_info()
        rows = cls._rows("vlm_caption_artifacts_v1", f"video_id = '{video_id}'", 200000)
        return cls._select_ready_captions(
            video_id=video_id,
            rows=rows,
            metadata=metadata,
            variant=variant,
            fallback_backend=fallback_backend,
            fallback_model_id=fallback_model_id,
            require_ready=require_ready,
            artifact_version=artifact_version,
        )

    @classmethod
    def caption_rows_bulk(
        cls,
        video_ids: List[str],
        backend: str,
        require_ready: bool = False,
    ) -> Dict[tuple[str, str], str]:
        """Batch-load caption summaries keyed by (video_id, scene_id) using version/fallback parity."""
        wanted = {str(v) for v in (video_ids or []) if v}
        if not wanted:
            return {}
        if len(wanted) == 1:
            vid = next(iter(wanted))
            return {
                (vid, str(r.get("id", ""))): str(r.get("caption", "") or "")
                for r in cls.caption_rows(vid, backend, require_ready=require_ready)
            }

        variant = get_variant(backend)
        fallback_backend, fallback_model_id = cls._fallback_backend_info()
        meta_rows = cls._rows("vlm_artifact_metadata_v1", None, 10000)
        meta_by_key = {
            str(m.get("id", "")): m
            for m in meta_rows
            if str(m.get("video_id", "")) in wanted
        }

        cap_cols = [
            "video_id", "source_id", "id", "caption_text", "source_kind",
            "t_start", "t_end", "vlm_backend", "artifact_version",
            "status", "model_revision", "model_id", "structured_json",
        ]
        try:
            tbl = db_manager.get_table("vlm_caption_artifacts_v1")
            q = tbl.search()
            if hasattr(q, "select"):
                q = q.select(cap_cols)
            all_cap_rows = q.limit(200000).to_list()
        except Exception:
            all_cap_rows = cls._rows("vlm_caption_artifacts_v1", None, 200000)

        rows_by_vid: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_cap_rows:
            r_vid = str(r.get("video_id", ""))
            if r_vid in wanted:
                rows_by_vid.setdefault(r_vid, []).append(r)

        captions_map: Dict[tuple[str, str], str] = {}
        for vid in wanted:
            mkey = cls.metadata_id(vid, variant.backend)
            selected = cls._select_ready_captions(
                video_id=vid,
                rows=rows_by_vid.get(vid, []),
                metadata=meta_by_key.get(mkey),
                variant=variant,
                fallback_backend=fallback_backend,
                fallback_model_id=fallback_model_id,
                require_ready=require_ready,
            )
            for item in selected:
                captions_map[(vid, str(item.get("id", "")))] = str(item.get("caption", "") or "")
        return captions_map

    @classmethod
    def reconcile_orphan_jobs(cls) -> int:
        """
        Scans metadata table for orphan 'running' or 'pending' jobs left by
        previous server crashes or restarts, and self-heals them.
        Returns the number of jobs reconciled.
        """
        try:
            all_meta = cls._rows("vlm_artifact_metadata_v1", None, 1000)
        except Exception as e:
            logger.debug(f"reconcile_orphan_jobs query notice: {e}")
            return 0

        rows = [
            r for r in all_meta
            if str(r.get("build_status") or r.get("status") or "") in {"running", "pending"}
        ]
        reconciled = 0
        for row in rows:
            row_id = str(row.get("id", "") or "")
            video_id = str(row.get("video_id", ""))
            backend = str(row.get("vlm_backend", ""))
            if not video_id or not backend:
                continue
            try:
                variant = get_variant(backend)
            except ValueError:
                continue
            expected = int(row.get("expected_count", 0) or 0)
            pending_ver = str(row.get("pending_artifact_version", "") or "")
            active_ver = str(row.get("active_artifact_version", "") or "")
            ver = pending_ver or active_ver or settings.VLM_ARTIFACT_VERSION

            cap_rows = cls.caption_rows(video_id, backend, require_ready=False, artifact_version=ver)
            actual_count = len({str(r.get("id")) for r in cap_rows if r.get("id")})

            # Remove legacy row ID if revision/version changed so it never duplicates on restart
            if row_id and row_id != cls.metadata_id(video_id, variant.backend):
                try:
                    db_manager.get_table("vlm_artifact_metadata_v1").delete(f"id = '{row_id}'")
                except Exception:
                    pass

            if expected > 0 and actual_count >= expected:
                logger.info(f"Self-healed completed orphan caption job for video {video_id} ({actual_count}/{expected}) -> ready")
                cls.set_metadata(
                    video_id=video_id,
                    variant=variant,
                    expected_count=expected,
                    completed_count=actual_count,
                    status="ready",
                    build_status="ready",
                    active_artifact_version=ver,
                    pending_artifact_version="",
                    started_at=str(row.get("started_at", "")),
                    completed_at=str(row.get("completed_at", "") or _now()),
                )
            else:
                logger.info(f"Self-healed interrupted orphan caption job for video {video_id} ({actual_count}/{expected}) -> interrupted")
                cls.set_metadata(
                    video_id=video_id,
                    variant=variant,
                    expected_count=expected,
                    completed_count=actual_count,
                    status="interrupted" if not active_ver else "ready",
                    build_status="interrupted",
                    error_message=f"Processing was interrupted at scene {actual_count}/{expected}. Click Rebuild to resume.",
                    active_artifact_version=active_ver,
                    pending_artifact_version=ver,
                    started_at=str(row.get("started_at", "")),
                )
            reconciled += 1

        return reconciled


vlm_artifact_store = VLMArtifactStore()
