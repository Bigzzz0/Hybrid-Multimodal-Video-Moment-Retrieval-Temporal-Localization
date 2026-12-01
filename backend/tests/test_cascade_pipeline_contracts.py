import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.inference.client import InferenceWorkerClient
from app.inference.contracts import (
    CaptionRequest,
    CaptionResponse,
    D1SceneTriageItem,
    D1TriageRequest,
    VerifyRequest,
    VerifyResponse,
    YoloTrackChunkRequest,
)
from app.inference.vlm_registry import get_variant
from app.pipeline.ingestion_manager import ProgressiveIngestionManager
from inference_worker.d1_service import D1TriageService
from inference_worker.main import _vlm_worker_name
from inference_worker.model_manager import ModelManager
from inference_worker.vlm_service import VariantVLMService
from inference_worker.yolo_service import YoloTrackingService


def test_blank_vlm_backend_resolves_in_worker_client(monkeypatch):
    client = InferenceWorkerClient()
    captured = []

    def fake_post(path, payload, model, timeout_sec=None):
        captured.append((path, payload, timeout_sec))
        if model is CaptionResponse:
            return CaptionResponse(status="generated", vlm_backend=payload["vlm_backend"])
        return VerifyResponse(vlm_backend=payload["vlm_backend"])

    monkeypatch.setattr(client, "_post", fake_post)
    monkeypatch.setattr(settings, "CAPTION_PRIMARY_BACKEND", "qwen3_vl_8b_q4km")
    monkeypatch.setattr(settings, "VLM_VERIFIER_BACKEND", "qwen3_vl_8b_q4km")

    cap_req = CaptionRequest(frame_paths=["a.jpg"])
    assert cap_req.vlm_backend == ""
    client.caption(cap_req)
    assert captured[-1][1]["vlm_backend"] == "qwen3_vl_8b_q4km"
    assert captured[-1][2] == settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC

    ver_req = VerifyRequest(query="person walking")
    assert ver_req.vlm_backend == ""
    client.verify(ver_req)
    assert captured[-1][1]["vlm_backend"] == "qwen3_vl_8b_q4km"
    assert _vlm_worker_name("qwen3_vl_8b_q4km") == "qwen8b"


def test_declarative_model_manager_eviction_matrix(monkeypatch):
    manager = ModelManager()

    class FakeService:
        def load(self):
            return None

        def unload(self):
            return None

    monkeypatch.setattr(manager, "_free_vram_mb", lambda: 0.0)
    monkeypatch.setattr(manager, "_used_vram_mb", lambda: 0.0)

    # Phase 1: siglip + yolo can coexist
    manager.get("siglip", FakeService)
    manager.get("yolo", FakeService)
    assert "siglip" in manager.services and "yolo" in manager.services

    # Stage 2: d1 evicts siglip while keeping lightweight yolo
    manager.get("d1", FakeService)
    assert "siglip" not in manager.services
    assert "d1" in manager.services
    assert "yolo" in manager.services

    # Stage 3: qwen8b evicts d1 and yolo for 12 GB headroom
    manager.get("qwen8b", FakeService)
    assert "d1" not in manager.services
    assert "yolo" not in manager.services
    assert "qwen8b" in manager.services

    # Back to search: siglip evicts heavy qwen8b
    manager.get("siglip", FakeService)
    assert "qwen8b" not in manager.services
    assert "siglip" in manager.services


def test_llama_server_uses_variant_port_ctx_and_hf_cache(monkeypatch, tmp_path):
    fake_exe = tmp_path / "llama.exe"
    fake_exe.write_text("exe", encoding="utf-8")
    fake_gguf = tmp_path / "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
    fake_mmproj = tmp_path / "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
    fake_gguf.write_text("gguf", encoding="utf-8")
    fake_mmproj.write_text("mmproj", encoding="utf-8")

    monkeypatch.setattr(settings, "LLAMA_CPP_PATH", str(fake_exe))
    monkeypatch.setattr(settings, "VLM_GGUF_DIR", "")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "VLM_LLAMA_CTX_SIZE", 6144)

    import huggingface_hub
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename, **kw: str(fake_gguf if "mmproj" not in filename else fake_mmproj),
    )

    spawned = {}

    class FakeProc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=5):
            return 0

    def fake_popen(cmd, cwd=None, stdout=None, stderr=None):
        spawned["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, timeout=2.0: SimpleNamespace(status_code=200))

    svc = VariantVLMService("qwen3_vl_8b_q4km")
    assert get_variant("qwen3_vl_8b_q4km").runtime == "llama_cpp"
    svc.load()
    try:
        cmd_str = " ".join(spawned["cmd"])
        assert "--port 18102" in cmd_str
        assert "--ctx-size 6144" in cmd_str
        assert "--parallel 1" in cmd_str
    finally:
        svc.unload()


def test_yolo_tracking_service_emits_track_events_and_heartbeats(monkeypatch, tmp_path):
    class FakeCap:
        def __init__(self, path):
            self.idx = 0

        def isOpened(self):
            return True

        def get(self, prop):
            # FPS=10, FRAME_COUNT=100 (10s video)
            return 10.0 if prop == 5 else 100.0

        def set(self, prop, val):
            self.idx = int(val)

        def read(self):
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            return None

    class FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeBoxes:
        def __init__(self, cls_arr, id_arr):
            self.cls = FakeTensor(cls_arr)
            self.id = FakeTensor(id_arr)

        def __len__(self):
            return len(self.cls.arr)

    class FakeYolo:
        def track(self, bgr, persist=True, tracker="bytetrack.yaml", classes=None, conf=0.25, verbose=False):
            # Trigger person detection only at ~1.0s (frame 10)
            if not hasattr(self, "calls"):
                self.calls = 0
            self.calls += 1
            if self.calls == 2:
                return [SimpleNamespace(boxes=FakeBoxes([0], [42]))]
            return [SimpleNamespace(boxes=None)]

    monkeypatch.setattr("inference_worker.yolo_service.cv2.VideoCapture", FakeCap)
    svc = YoloTrackingService(model=FakeYolo())
    resp = svc.track_chunk(
        YoloTrackChunkRequest(
            video_path=str(tmp_path / "dummy.mp4"),
            t_start=0.0,
            t_end=9.0,
            stride_sec=1.0,
            heartbeat_sec=4.0,
        )
    )
    assert resp.tracks_detected == 1
    reasons = [s.reason for s in resp.samples]
    assert "track_event" in reasons
    assert "heartbeat" in reasons
    timestamps = [s.timestamp_sec for s in resp.samples]
    assert all((b - a) <= 4.0 + 1e-6 for a, b in zip(timestamps[:-1], timestamps[1:]))


def test_d1_triage_service_uses_separate_images_and_normalizes_score(tmp_path):
    seen_sizes = []
    frame_paths = []
    for i in range(5):
        p = tmp_path / f"f{i}.jpg"
        Image.new("RGB", (896, 504), color=(i * 40, 20, 20)).save(p)
        frame_paths.append(str(p))

    class FakeD1Model:
        def system_one(self, context, questions, images):
            seen_sizes.append((len(images), [im.size for im in images]))
            return {
                "answers": {
                    "person_present": {"noul": 0.91},
                    "vehicle_present": {"noul": 0.05},
                    "risk_score": {"score": 2.4},
                    "behavior": {"choice": "loitering_suspicious"},
                    "primary_color": {"choice": "dark"},
                }
            }

    svc = D1TriageService(model=FakeD1Model())
    resp = svc.triage_scenes(
        D1TriageRequest(
            scenes=[D1SceneTriageItem(scene_id="s1", t_start=0.0, t_end=10.0, frame_paths=frame_paths)]
        )
    )
    assert len(resp.results) == 1
    r = resp.results[0]
    assert seen_sizes[0][0] == 4
    assert all(w == 448 for w, _h in seen_sizes[0][1])
    assert r.d1_risk_score == pytest.approx(2.4 / 4.0)
    assert r.caption_priority == "high_risk"
    assert r.behavior_label == "loitering_suspicious"
    assert r.primary_color == "dark"


def test_d1_triage_micro_batch_uses_system_one_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "D1_TRIAGE_BATCH_SIZE", 4)
    p = tmp_path / "f.jpg"
    Image.new("RGB", (320, 240), color=(10, 20, 30)).save(p)
    batch_calls = []

    class BatchD1Model:
        def system_one_batch(self, requests):
            batch_calls.append(len(requests))
            return [
                {
                    "answers": {
                        "person_present": {"noul": 0.8},
                        "vehicle_present": {"noul": 0.1},
                        "risk_score": {"score": 0.4 + 0.8 * i},
                        "behavior": {"choice": "walking_transit"},
                        "primary_color": {"choice": "blue"},
                    }
                }
                for i, _ in enumerate(requests)
            ]

    svc = D1TriageService(model=BatchD1Model())
    resp = svc.triage_scenes(
        D1TriageRequest(
            scenes=[
                D1SceneTriageItem(scene_id="s1", frame_paths=[str(p)]),
                D1SceneTriageItem(scene_id="s2", frame_paths=[str(p)]),
                D1SceneTriageItem(scene_id="s3", frame_paths=[str(p)]),
            ]
        )
    )
    assert batch_calls == [3]
    assert len(resp.results) == 3
    assert resp.results[2].d1_risk_score == pytest.approx(2.0 / 4.0)


def test_thai_query_variants_prioritize_clean_english_with_stable_weight():
    from app.retrieval.query_expander import VisualQueryDecomposer

    decomposer = VisualQueryDecomposer()
    expanded = decomposer.expand_query("คนปั่นจักรยาน")
    assert "cyclist riding bicycle" in expanded["english_visual_str"]
    variants = decomposer.get_query_variants("คนปั่นจักรยาน")
    assert variants[0][0] == expanded["english_visual_str"]
    assert variants[0][1] == pytest.approx(0.60)
    assert sum(w for _, w in variants) == pytest.approx(1.0)


def test_search_engine_d1_triage_boost_and_alerts_endpoint(monkeypatch):
    import app.api.v1.video as video_api
    import app.retrieval.search_engine as se_mod
    import asyncio

    fake_triage_rows = [
        {
            "video_id": "v1",
            "scene_id": "sc_high",
            "t_start": 10.0,
            "t_end": 20.0,
            "d1_risk_score": 0.72,
            "person_prob": 0.94,
            "vehicle_prob": 0.02,
            "behavior_label": "loitering_suspicious",
            "primary_color": "dark",
            "caption_priority": "high_risk",
        },
        {
            "video_id": "v1",
            "scene_id": "sc_low",
            "t_start": 0.0,
            "t_end": 10.0,
            "d1_risk_score": 0.12,
            "person_prob": 0.80,
            "vehicle_prob": 0.05,
            "behavior_label": "walking_transit",
            "primary_color": "white_light",
            "caption_priority": "routine",
        },
    ]

    class FakeTable:
        def __init__(self, rows):
            self.rows = rows

        def search(self):
            return self

        def where(self, expr):
            return self

        def limit(self, n):
            return self

        def to_list(self):
            return list(self.rows)

    monkeypatch.setattr(
        se_mod.db_manager,
        "get_table",
        lambda name: FakeTable(fake_triage_rows if name == "d1_triage_v1" else [{"id": "v1"}]),
    )
    scores = se_mod.HybridMomentSearchEngine._d1_triage_scores_by_scene("v1", "คนน่าสงสัยเสื้อดำ")
    assert scores["sc_high"] > scores.get("sc_low", 0.0)
    assert se_mod.HybridMomentSearchEngine._d1_triage_scores_by_scene("v1", "empty corridor") == {}

    monkeypatch.setattr(
        video_api.db_manager,
        "get_table",
        lambda name: FakeTable(fake_triage_rows if name == "d1_triage_v1" else [{"id": "v1"}]),
    )
    import app.retrieval.vlm_artifacts as va_mod
    monkeypatch.setattr(
        va_mod.vlm_artifact_store,
        "caption_rows",
        lambda vid, backend, require_ready=False: [{"id": "sc_high", "caption": "Suspicious loitering"}],
    )
    res = asyncio.run(video_api.get_video_triage_alerts("v1", only_high_risk=True))
    assert res["total_scenes_triaged"] == 2
    assert res["high_risk_count"] == 1
    assert len(res["alerts"]) == 1
    assert res["alerts"][0]["scene_id"] == "sc_high"
    assert res["alerts"][0]["caption_summary"] == "Suspicious loitering"


def test_ingestion_yolo_chunks_and_selective_caption_readiness(monkeypatch):
    mgr = ProgressiveIngestionManager()
    chunk_calls = []

    class FakeClient:
        enabled = True

        def yolo_track_chunk(self, req):
            chunk_calls.append((req.t_start, req.t_end))
            return SimpleNamespace(
                samples=[
                    SimpleNamespace(timestamp_sec=req.t_start + 1.0, reason="track_event"),
                    SimpleNamespace(timestamp_sec=min(req.t_end, req.t_start + 5.0), reason="heartbeat"),
                ]
            )

    import app.inference.client as client_mod
    monkeypatch.setattr(client_mod, "inference_client", FakeClient())
    monkeypatch.setattr(settings, "YOLO_CHUNK_SEC", 30.0)

    scenes, anchors = mgr._detect_scenes_with_yolo_chunks("vid1", "dummy.mp4", duration=75.0)
    assert len(chunk_calls) == 3
    assert scenes[0][0] == 0.0 and scenes[-1][1] == 75.0
    assert len(anchors) >= 6


def test_video_delete_cleans_d1_triage_table(monkeypatch):
    import app.api.v1.video as video_api
    import asyncio

    deleted_tables = []

    class FakeTable:
        def __init__(self, name):
            self.name = name

        def search(self):
            return self

        def where(self, expr):
            return self

        def limit(self, n):
            return self

        def to_list(self):
            return [{"id": "v1", "filename": "x.mp4", "filepath": ""}]

        def delete(self, expr):
            deleted_tables.append(self.name)

    monkeypatch.setattr(
        video_api.db_manager,
        "get_table",
        lambda name: FakeTable(name),
    )
    monkeypatch.setattr(
        video_api.db_manager,
        "get_index_metadata_table",
        lambda: FakeTable("index_metadata"),
    )
    res = asyncio.run(video_api.delete_video("v1"))
    assert res["status"] == "success"
    assert "d1_triage_v1" in deleted_tables
