import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.inference.vlm_registry import get_variant
from app.inference.contracts import CaptionRequest, VerifyRequest
from inference_worker.lfm_service import LFM3VLService
from inference_worker.model_manager import model_manager


def test_lfm3_variant_registration():
    variant = get_variant("lfm3_vl_2b")
    assert variant.backend == "lfm3_vl_2b"
    assert variant.runtime == "transformers_lfm"
    assert "LFM3" in variant.label
    assert variant.enabled is True


def test_lfm3_service_markdown_stripping_and_json_parsing():
    fenced_json = """```json
    {
        "event_present": true,
        "start_frame_index": 2,
        "end_frame_index": 5,
        "confidence": 0.95,
        "reason": "person entered doorway"
    }
    ```"""
    data = LFM3VLService._extract_json(fenced_json)
    assert data.get("event_present") is True
    assert data.get("confidence") == 0.95
    assert data.get("start_frame_index") == 2
    assert data.get("end_frame_index") == 5


def test_lfm3_service_partial_recovery():
    truncated = 'Analysis indicates: {"event_present": true, "start_frame_index": 1, "end_frame_index": 4, "confidence": 0.82, "reason": "action visible'
    recovered = LFM3VLService._extract_partial_verify(truncated)
    assert recovered.get("event_present") is True
    assert recovered.get("start_frame_index") == 1
    assert recovered.get("confidence") == 0.82
    assert "action visible" in recovered.get("reason", "")


def test_lfm3_service_caption_and_verify_contracts(tmp_path, monkeypatch):
    from PIL import Image

    f1 = tmp_path / "dummy1.jpg"
    f2 = tmp_path / "dummy2.jpg"
    Image.new("RGB", (64, 64), "red").save(f1)
    Image.new("RGB", (64, 64), "blue").save(f2)

    service = LFM3VLService("lfm3_vl_2b")
    monkeypatch.setattr(service, "load", lambda: None)
    service.load()

    # Test Caption Contract
    cap_req = CaptionRequest(frame_paths=[str(f1), str(f2)], prompt="Analyze scene")
    cap_res = service.caption(cap_req)
    assert cap_res.status == "generated"
    assert isinstance(cap_res.summary, str)
    assert isinstance(cap_res.objects, list)

    # Test Verify Contract
    ver_req = VerifyRequest(
        frame_paths=[str(f1), str(f2)],
        query="student standing up",
        timestamps=[10.0, 11.0],
    )
    ver_res = service.verify(ver_req)
    assert isinstance(ver_res.event_present, bool)
    assert 0.0 <= ver_res.confidence <= 1.0
    assert ver_res.start_frame_index <= ver_res.end_frame_index


def test_model_manager_mutual_eviction(monkeypatch):
    from inference_worker.model_manager import ModelManager

    mgr = ModelManager()
    mgr.states["q6"] = "ready"
    mgr.services["q6"] = object()
    monkeypatch.setattr(mgr, "_free_vram_mb", lambda: 0.0)
    monkeypatch.setattr(mgr, "_used_vram_mb", lambda: 0.0)

    dummy_lfm = LFM3VLService("lfm3_vl_2b")
    monkeypatch.setattr(dummy_lfm, "load", lambda: None)
    monkeypatch.setattr(dummy_lfm, "unload", lambda: None)

    service = mgr.get("lfm3", lambda: dummy_lfm)
    assert service is dummy_lfm
    assert mgr.states["lfm3"] == "ready"
    assert mgr.states["q6"] == "unloaded"

