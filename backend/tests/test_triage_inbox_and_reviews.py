import asyncio
import json
from fastapi import HTTPException
import pytest

from app.api.v1 import video as video_api
from app.db.schemas import TriageReviewRequest


class _FakeArrowTable:
    def __init__(self, rows, cols=None):
        self._rows = rows
        self._cols = cols

    def to_pylist(self):
        if not self._cols:
            return [dict(r) for r in self._rows]
        return [{c: r.get(c) for c in self._cols} for r in self._rows]


class _FakeLanceHandle:
    def __init__(self, rows):
        self._rows = rows

    def to_table(self, columns=None):
        return _FakeArrowTable(self._rows, cols=columns)


class _FakeMergeBuilder:
    def __init__(self, table, key_col):
        self._table = table
        self._key_col = key_col

    def when_matched_update_all(self):
        return self

    def when_not_matched_insert_all(self):
        return self

    def execute(self, records):
        for rec in records:
            kval = rec[self._key_col]
            replaced = False
            for idx, existing in enumerate(self._table.rows):
                if existing.get(self._key_col) == kval:
                    self._table.rows[idx] = dict(rec)
                    replaced = True
                    break
            if not replaced:
                self._table.rows.append(dict(rec))


class _FakeTable:
    def __init__(self, rows=None):
        self.rows = [dict(r) for r in (rows or [])]
        self._where = None
        self._select = None
        self._limit = None

    def search(self):
        clone = _FakeTable.__new__(_FakeTable)
        clone.rows = self.rows
        clone._where = None
        clone._select = None
        clone._limit = None
        return clone

    def where(self, expr):
        self._where = expr
        return self

    def select(self, cols):
        self._select = list(cols)
        return self

    def limit(self, n):
        self._limit = n
        return self

    def to_list(self):
        out = [dict(r) for r in self.rows]
        if self._where and " = '" in self._where:
            col, val = self._where.split(" = '", 1)
            val = val.rstrip("'")
            out = [r for r in out if str(r.get(col.strip())) == val]
        if self._select:
            out = [{c: r.get(c) for c in self._select} for r in out]
        if self._limit is not None:
            out = out[: int(self._limit)]
        return out

    def to_arrow(self, columns=None):
        return _FakeArrowTable(self.rows, cols=columns)

    def to_lance(self):
        return _FakeLanceHandle(self.rows)

    def merge_insert(self, on_col):
        return _FakeMergeBuilder(self, on_col)

    def delete(self, expr):
        if " = '" in expr:
            col, val = expr.split(" = '", 1)
            val = val.rstrip("'")
            self.rows = [r for r in self.rows if str(r.get(col.strip())) != val]

    def add(self, records):
        self.rows.extend(dict(r) for r in records)


def _setup_tables(monkeypatch, tmp_path=None):
    videos = [
        {"id": "cam_a", "filename": "Arson022.mp4", "filepath": str(tmp_path / "a.mp4") if tmp_path else ""},
        {"id": "cam_b", "filename": "Assault010.mp4", "filepath": str(tmp_path / "b.mp4") if tmp_path else ""},
        {"id": "cam_v1", "filename": "LegacyV1.mp4", "filepath": ""},
    ]
    v2_rows = [
        {
            "id": "cam_a:sc1",
            "video_id": "cam_a",
            "scene_id": "sc1",
            "t_start": 0.0,
            "t_end": 16.0,
            "d1_risk_score": 0.6322,
            "fused_risk_score": 0.4741,
            "person_prob": 0.9,
            "vehicle_prob": 0.0,
            "behavior_label": "loitering_pacing",
            "primary_color": "dark",
            "caption_priority": "high_risk",
            "action_tags_json": json.dumps(["loitering_pacing"]),
            "flags_json": json.dumps({"fire_smoke_or_explosion": 0.12}),
            "kinematics_json": json.dumps({}),
            "vlm_status": "needs_review",
            "vlm_confirmed": False,
            "vlm_reason": "Person stands near doorway.",
        },
        {
            "id": "cam_b:sc9",
            "video_id": "cam_b",
            "scene_id": "sc9",
            "t_start": 2.0,
            "t_end": 18.0,
            "d1_risk_score": 0.85,
            "fused_risk_score": 0.85,
            "person_prob": 0.98,
            "vehicle_prob": 0.0,
            "behavior_label": "falling_or_fighting",
            "primary_color": "white_light",
            "caption_priority": "high_risk",
            "action_tags_json": json.dumps(["fighting_or_vandalism"]),
            "flags_json": json.dumps({"physical_altercation": 0.82}),
            "kinematics_json": json.dumps({
                "events": [{"tag": "fighting_or_vandalism", "t_start": 6.0, "t_end": 10.0, "peak_timestamp": 8.0, "confidence": 0.9}]
            }),
            "vlm_status": "confirmed",
            "vlm_confirmed": True,
            "vlm_reason": "Physical strike visible.",
        },
        {
            "id": "orphan_vid:sc_orphan",
            "video_id": "orphan_vid",
            "scene_id": "sc_orphan",
            "t_start": 0.0,
            "t_end": 5.0,
            "d1_risk_score": 0.95,
            "fused_risk_score": 0.95,
            "vlm_status": "confirmed",
            "vlm_confirmed": True,
        },
    ]
    v1_rows = [
        {
            "id": "cam_v1:sc_legacy",
            "video_id": "cam_v1",
            "scene_id": "sc_legacy",
            "t_start": 1.0,
            "t_end": 9.0,
            "d1_risk_score": 0.44,
            "person_prob": 0.8,
            "vehicle_prob": 0.0,
            "behavior_label": "running_rushing",
            "primary_color": "blue",
            "caption_priority": "high_risk",
        }
    ]
    frames_rows = [
        {"video_id": "cam_a", "scene_id": "sc1", "timestamp": 2.0, "frame_path": "/tmp/a_early.jpg", "siglip2_vector": [1.0]},
        {"video_id": "cam_a", "scene_id": "sc1", "timestamp": 8.1, "frame_path": "/tmp/a_mid.jpg", "siglip2_vector": [1.0]},
        {"video_id": "cam_b", "scene_id": "sc9", "timestamp": 7.9, "frame_path": "/tmp/b_peak.jpg", "siglip2_vector": [1.0]},
        {"video_id": "cam_b", "scene_id": "sc9", "timestamp": 17.0, "frame_path": "/tmp/b_late.jpg", "siglip2_vector": [1.0]},
    ]
    tables = {
        "videos": _FakeTable(videos),
        "d1_triage_v2": _FakeTable(v2_rows),
        "d1_triage_v1": _FakeTable(v1_rows),
        "video_frames_v2": _FakeTable(frames_rows),
        "scenes_v2": _FakeTable([]),
        "triage_reviews_v1": _FakeTable([]),
        "vlm_caption_artifacts_v1": _FakeTable([]),
        "vlm_artifact_metadata_v1": _FakeTable([]),
    }

    from app.retrieval import vlm_artifacts as va_mod
    monkeypatch.setattr(video_api.db_manager, "get_table", lambda name: tables.get(name) or _FakeTable([]))
    monkeypatch.setattr(va_mod.db_manager, "get_table", lambda name: tables.get(name) or _FakeTable([]))
    monkeypatch.setattr(
        va_mod.vlm_artifact_store,
        "caption_rows_bulk",
        lambda vids, backend, require_ready=False: {
            ("cam_a", "sc1"): json.dumps({"summary": "Man adjusts ladder near tree."}),
            ("cam_b", "sc9"): "Inmate confronts another person.",
        },
    )
    return tables


def test_cross_video_triage_inbox_and_filtering(monkeypatch):
    _setup_tables(monkeypatch)

    res = asyncio.run(video_api.get_all_triage_alerts())
    assert res["scope"] == "all"
    assert res["videos_count"] == 3
    assert res["triaged_videos_count"] == 3
    assert res["total_scenes_triaged"] == 3
    assert res["truncated"] is False
    # Sorted descending by fused_risk_score; orphan_vid excluded
    assert [(a["video_id"], a["scene_id"]) for a in res["alerts"]] == [
        ("cam_b", "sc9"),
        ("cam_a", "sc1"),
        ("cam_v1", "sc_legacy"),
    ]
    # Cross-video thumbnails picked near focus mid without exposing siglip2_vector
    assert "a_mid.jpg" in res["alerts"][1]["thumbnail_url"]
    assert "b_peak.jpg" in res["alerts"][0]["thumbnail_url"]
    assert res["alerts"][1]["video_filename"] == "Arson022.mp4"
    assert res["alerts"][1]["caption_summary"] == "Man adjusts ladder near tree."

    # Filtering + limit truncation preserves pre-filter summary counts
    limited = asyncio.run(video_api.get_all_triage_alerts(only_high_risk=True, limit=1))
    assert limited["truncated"] is True
    assert len(limited["alerts"]) == 1
    assert limited["total_scenes_triaged"] == 3
    assert limited["high_risk_count"] == 3

    conf = asyncio.run(video_api.get_all_triage_alerts(confirmed_only=True))
    assert [a["scene_id"] for a in conf["alerts"]] == ["sc9"]


def test_triage_review_persistence_validation_and_cascade_delete(monkeypatch, tmp_path):
    tables = _setup_tables(monkeypatch, tmp_path=tmp_path)

    # Save initial confirmed review
    created = asyncio.run(
        video_api.save_triage_alert_review(
            "cam_a",
            "sc1",
            TriageReviewRequest(status="confirmed", note="แจ้ง รปภ. ตรวจสอบแล้ว"),
        )
    )
    assert created["status"] == "ok"
    assert created["review"]["status"] == "confirmed"
    assert created["review"]["note"] == "แจ้ง รปภ. ตรวจสอบแล้ว"
    assert created["review"]["updated_at"].endswith("Z")

    # Upsert (update same key idempotently)
    updated = asyncio.run(
        video_api.save_triage_alert_review(
            "cam_a",
            "sc1",
            TriageReviewRequest(status="dismissed", note="False alarm checked"),
        )
    )
    assert len(tables["triage_reviews_v1"].rows) == 1
    assert updated["review"]["status"] == "dismissed"

    # Both single-video and cross-video GET responses embed the persisted review
    single = asyncio.run(video_api.get_video_triage_alerts("cam_a"))
    assert single["scope"] == "video"
    assert single["alerts"][0]["review"]["status"] == "dismissed"
    inbox = asyncio.run(video_api.get_all_triage_alerts())
    by_id = {(a["video_id"], a["scene_id"]): a for a in inbox["alerts"]}
    assert by_id[("cam_a", "sc1")]["review"]["note"] == "False alarm checked"
    assert by_id[("cam_b", "sc9")]["review"] is None

    # Validation guards
    with pytest.raises(HTTPException) as bad_vid:
        asyncio.run(
            video_api.save_triage_alert_review(
                "cam:bad",
                "sc1",
                TriageReviewRequest(status="confirmed", note=""),
            )
        )
    assert bad_vid.value.status_code == 400

    with pytest.raises(HTTPException) as missing_scene:
        asyncio.run(
            video_api.save_triage_alert_review(
                "cam_a",
                "missing_scene",
                TriageReviewRequest(status="confirmed", note=""),
            )
        )
    assert missing_scene.value.status_code == 404

    # Cascade delete cleans triage_reviews_v1 for deleted video
    monkeypatch.setattr(video_api, "invalidate_video_localization", lambda vid: None)
    monkeypatch.setattr(video_api.db_manager, "get_index_metadata_table", lambda: _FakeTable([]))
    asyncio.run(video_api.delete_video("cam_a"))
    assert len(tables["triage_reviews_v1"].rows) == 0
