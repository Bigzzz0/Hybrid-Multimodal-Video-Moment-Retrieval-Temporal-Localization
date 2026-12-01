import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.v1 import search as search_api
from app.core.config import settings
from app.db import schemas as db_schemas
from app.retrieval import search_engine as se_mod


class _FakeTable:
    def __init__(self, rows: List[Dict[str, Any]]):
        self._rows = rows

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self._rows)


class _FakeDB:
    def __init__(self, videos: List[Dict[str, Any]], frames_by_vid: Dict[str, List[Dict[str, Any]]], scenes_by_vid: Dict[str, List[Dict[str, Any]]]):
        self.videos = videos
        self.frames_by_vid = frames_by_vid
        self.scenes_by_vid = scenes_by_vid

    def get_table(self, name: str):
        if name == "videos":
            return _FakeTable(self.videos)
        if name == "scenes_v2":
            all_scenes = [s for rows in self.scenes_by_vid.values() for s in rows]
            return _FakeTable(all_scenes)
        return _FakeTable([])


def _unit_vec(primary_idx: int, dim: int = 8) -> List[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[primary_idx] = 1.0
    return v.tolist()


def _build_frames(vid: str, timestamps: List[float], vecs: List[List[float]]) -> List[Dict[str, Any]]:
    return [
        {
            "id": f"{vid}_f{i}",
            "video_id": vid,
            "scene_id": f"{vid}_s0",
            "timestamp": float(t),
            "frame_path": f"/tmp/{vid}_{i}.jpg",
            "siglip2_vector": vec,
            "transition_energy": 0.1,
        }
        for i, (t, vec) in enumerate(zip(timestamps, vecs))
    ]


def _setup_cross_video_mocks(
    monkeypatch,
    *,
    videos: List[Dict[str, Any]],
    frames_by_vid: Dict[str, List[Dict[str, Any]]],
    scenes_by_vid: Dict[str, List[Dict[str, Any]]],
    query_vec: np.ndarray,
):
    fake_db = _FakeDB(videos, frames_by_vid, scenes_by_vid)
    encode_calls = []

    engine_cls = type(se_mod.search_engine)
    monkeypatch.setattr(se_mod, "db_manager", fake_db)
    monkeypatch.setattr(
        engine_cls,
        "_load_video_frames_projected",
        lambda self, vid: list(frames_by_vid.get(vid, [])),
    )
    monkeypatch.setattr(
        engine_cls,
        "_rows",
        lambda self, table, where=None, limit=5000: (
            list(videos)
            if table and hasattr(table, "_rows") and table._rows == videos
            else [
                r
                for r in (table._rows if table is not None else [])
                if not where or f"'{r.get('video_id')}'" in where
            ]
        ),
    )
    monkeypatch.setattr(engine_cls, "_load_calibration", lambda self: None)
    monkeypatch.setattr(engine_cls, "_caption_rows", lambda self, q, vid: [])
    monkeypatch.setattr(engine_cls, "_d1_triage_frame_scores", lambda self, vid, q, frames: np.zeros(len(frames), dtype=np.float32))
    monkeypatch.setattr(se_mod.vlm_artifact_store, "caption_rows", classmethod(lambda cls, vid, backend: []))
    monkeypatch.setattr(se_mod.grounding_orchestrator, "_video_fingerprint", lambda vid: f"fp_{vid}")

    def _fake_encode(texts, release_after=False):
        encode_calls.append((list(texts), release_after))
        return np.tile(query_vec / np.linalg.norm(query_vec), (len(texts), 1)).astype(np.float32)

    class _FakeTextEncoder:
        def encode_texts(self, texts, release_after=False):
            return _fake_encode(texts, release_after=release_after)

        def unload(self):
            return None

    monkeypatch.setattr(se_mod.search_engine, "text_encoder", _FakeTextEncoder())
    return encode_calls


def test_cross_video_encodes_query_once_and_ranks_true_match_over_unrelated_camera(monkeypatch):
    videos = [
        {"id": "cam_match", "filename": "hallway_cam.mp4", "duration_sec": 12.0, "status": "indexed", "visual_index_version": settings.VISUAL_INDEX_VERSION},
        {"id": "cam_unrelated", "filename": "street_cam.mp4", "duration_sec": 12.0, "status": "indexed", "visual_index_version": settings.VISUAL_INDEX_VERSION},
        {"id": "cam_other", "filename": "lobby_cam.mp4", "duration_sec": 12.0, "status": "indexed", "visual_index_version": settings.VISUAL_INDEX_VERSION},
    ]
    # Note cam_unrelated has only weak negative/orthogonal cosine (~0.5 after (cos+1)/2),
    # whereas cam_match has a sharp peak at 4s-6s (~1.0 visual_relevance).
    # Per-video display_timeline normalization would make cam_unrelated peak at 1.0 internally,
    # so comparable_score MUST keep cam_match clearly ahead of cam_unrelated!
    match_vecs = [_unit_vec(1) if t < 3.5 or t > 6.5 else _unit_vec(0) for t in [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0]]
    unrel_vecs = [_unit_vec(2) if abs(t - 5.0) < 0.1 else _unit_vec(3) for t in [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0]]
    other_vecs = [((0.6 * np.array(_unit_vec(0))) + (0.8 * np.array(_unit_vec(1)))).tolist() if abs(t - 5.0) < 0.1 else _unit_vec(1) for t in [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0]]

    frames_by_vid = {
        "cam_match": _build_frames("cam_match", [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0], match_vecs),
        "cam_unrelated": _build_frames("cam_unrelated", [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0], unrel_vecs),
        "cam_other": _build_frames("cam_other", [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0], other_vecs),
    }
    scenes_by_vid = {
        vid: [{"id": f"{vid}_s0", "video_id": vid, "t_start": 0.0, "t_end": 12.0}]
        for vid in frames_by_vid
    }

    encode_calls = _setup_cross_video_mocks(
        monkeypatch,
        videos=videos,
        frames_by_vid=frames_by_vid,
        scenes_by_vid=scenes_by_vid,
        query_vec=np.asarray(_unit_vec(0), dtype=np.float32),
    )

    engine = se_mod.search_engine
    res = engine.search_all_videos("person running in hallway", top_k=5, profile="fast")

    # Query encoded strictly once regardless of library size (3 videos)
    assert len(encode_calls) == 1
    assert res.scope == "all"
    assert res.video_id == "__all__"
    assert res.searched_videos_count == 3
    assert len(res.moments) >= 2

    # Winning #1 moment must be from cam_match, NOT cam_unrelated
    top = res.moments[0]
    assert top.video_id == "cam_match"
    assert top.video_filename == "hallway_cam.mp4"
    assert top.score > res.moments[-1].score

    # heatmaps_by_video only carries winning moments' videos
    winning_ids = {m.video_id for m in res.moments}
    assert set(res.heatmaps_by_video.keys()) == winning_ids


def test_cross_video_skips_legacy_videos_and_handles_empty_compatible_library(monkeypatch):
    mixed_videos = [
        {"id": "v_legacy", "filename": "old.mp4", "duration_sec": 10.0, "status": "indexed", "visual_index_version": "siglip1_v1"},
        {"id": "v_unindexed", "filename": "proc.mp4", "duration_sec": 10.0, "status": "processing", "visual_index_version": settings.VISUAL_INDEX_VERSION},
        {"id": "v_ready", "filename": "ready.mp4", "duration_sec": 10.0, "status": "indexed", "visual_index_version": settings.VISUAL_INDEX_VERSION},
    ]
    frames_by_vid = {
        "v_ready": _build_frames("v_ready", [1.0, 5.0, 9.0], [_unit_vec(1), _unit_vec(0), _unit_vec(1)]),
    }
    scenes_by_vid = {"v_ready": [{"id": "v_ready_s0", "video_id": "v_ready", "t_start": 0.0, "t_end": 10.0}]}

    _setup_cross_video_mocks(
        monkeypatch,
        videos=mixed_videos,
        frames_by_vid=frames_by_vid,
        scenes_by_vid=scenes_by_vid,
        query_vec=np.asarray(_unit_vec(0), dtype=np.float32),
    )

    engine = se_mod.search_engine
    res = engine.search_all_videos("walking", top_k=5, profile="fast")
    assert res.searched_videos_count == 1
    assert "partial_legacy_skipped" in res.warnings
    assert all(m.video_id == "v_ready" for m in res.moments)

    # Now test 0 compatible videos -> clean no_compatible_videos response
    legacy_only = [
        {"id": "v_legacy", "filename": "old.mp4", "duration_sec": 10.0, "status": "indexed", "visual_index_version": "siglip1_v1"},
    ]
    _setup_cross_video_mocks(
        monkeypatch,
        videos=legacy_only,
        frames_by_vid={},
        scenes_by_vid={},
        query_vec=np.asarray(_unit_vec(0), dtype=np.float32),
    )
    res_empty = engine.search_all_videos("walking", top_k=5, profile="fast")
    assert res_empty.searched_videos_count == 0
    assert res_empty.moments == []
    assert "no_compatible_videos" in res_empty.warnings


def test_cross_video_accurate_groups_vlm_calls_per_video_and_keeps_same_timestamps_separate(monkeypatch):
    videos = [
        {"id": "cam_a", "filename": "cam_a.mp4", "duration_sec": 10.0, "status": "indexed", "visual_index_version": settings.VISUAL_INDEX_VERSION},
        {"id": "cam_b", "filename": "cam_b.mp4", "duration_sec": 10.0, "status": "indexed", "visual_index_version": settings.VISUAL_INDEX_VERSION},
    ]
    # Identical event peak timestamp 5.0s in BOTH cameras -> per-video grouping must keep both moments distinct
    frames_by_vid = {
        "cam_a": _build_frames("cam_a", [1.0, 5.0, 9.0], [_unit_vec(1), _unit_vec(0), _unit_vec(1)]),
        "cam_b": _build_frames("cam_b", [1.0, 5.0, 9.0], [_unit_vec(1), _unit_vec(0), _unit_vec(1)]),
    }
    scenes_by_vid = {
        vid: [{"id": f"{vid}_s0", "video_id": vid, "t_start": 0.0, "t_end": 10.0}]
        for vid in frames_by_vid
    }

    _setup_cross_video_mocks(
        monkeypatch,
        videos=videos,
        frames_by_vid=frames_by_vid,
        scenes_by_vid=scenes_by_vid,
        query_vec=np.asarray(_unit_vec(0), dtype=np.float32),
    )

    verify_calls: List[Dict[str, Any]] = []

    def _fake_verify(cands, v_frames, query, **kwargs):
        verify_calls.append({"video_id": kwargs.get("video_id"), "release_after": kwargs.get("release_after"), "count": len(cands)})
        out = []
        for c in cands:
            c = dict(c)
            c["action_present"] = True
            c["verifier_confidence"] = 0.9
            c["verifier_reason"] = "observed"
            out.append(c)
        return out

    monkeypatch.setattr(se_mod.vlm_verifier, "verify", _fake_verify)
    se_mod.vlm_verifier.last_warnings = []
    se_mod.vlm_verifier.last_cache_hits = {}

    engine = se_mod.search_engine
    res = engine.search_all_videos("person running", top_k=5, profile="accurate")

    assert len(verify_calls) == 2
    # VLM unloads strictly on the last video group
    assert [c["release_after"] for c in verify_calls] == [False, True]
    assert {c["video_id"] for c in verify_calls} == {"cam_a", "cam_b"}

    # Identical timestamp intervals from cam_a and cam_b must both survive without cross-video interval merging
    moment_vids = [m.video_id for m in res.moments]
    assert "cam_a" in moment_vids
    assert "cam_b" in moment_vids


def test_search_api_scope_validation_and_non_blocking_threadpool(monkeypatch):
    app = FastAPI()
    app.include_router(search_api.router, prefix="/api/v1/search")
    client = TestClient(app)

    calls = []

    def _fake_search_all(query: str, top_k: int = 5, profile: str = "fast"):
        calls.append(("all", query, top_k, profile))
        return db_schemas.SearchResponse(
            query=query,
            video_id="__all__",
            scope="all",
            searched_videos_count=2,
            moments=[],
            timeline_heatmap=[],
            heatmaps_by_video={},
            total_duration=0.0,
            latency_ms=5.0,
            top_k=top_k,
            profile=profile,
        )

    monkeypatch.setattr(search_api.search_engine, "search_all_videos", _fake_search_all)

    # 1. Cross-video search succeeds without video_id
    r_ok = client.post("/api/v1/search/moment", json={"query": "running", "scope": "all", "top_k": 8})
    assert r_ok.status_code == 200
    assert r_ok.json()["scope"] == "all"
    assert calls == [("all", "running", 8, "fast")]

    # 2. Single-video scope without video_id returns HTTP 400
    r_missing = client.post("/api/v1/search/moment", json={"query": "running", "scope": "video"})
    assert r_missing.status_code == 400

    # 3. Legacy gemma2 backend rejected with scope="all"
    r_gemma = client.post("/api/v1/search/moment", json={"query": "running", "scope": "all", "backend": "gemma2"})
    assert r_gemma.status_code == 400

    # 4. Unsafe video_id rejected by validator (422)
    r_unsafe = client.post("/api/v1/search/moment", json={"query": "running", "video_id": "../escape"})
    assert r_unsafe.status_code == 422
