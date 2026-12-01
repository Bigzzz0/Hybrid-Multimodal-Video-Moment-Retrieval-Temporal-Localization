import asyncio
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.inference.contracts import (
    CaptionRequest,
    CaptionResponse,
    D1SceneTriageItem,
    D1SceneTriageResult,
    D1TriageRequest,
    D1TriageResponse,
)
from app.pipeline.ingestion_manager import ProgressiveIngestionManager
from app.retrieval.query_expander import VisualQueryDecomposer
from app.retrieval.search_engine import HybridMomentSearchEngine
from inference_worker.d1_service import D1TriageService
from inference_worker.kinematics import (
    KinematicsConfig,
    TrackObservation,
    analyze_chunk_kinematics,
)
from inference_worker.vlm_service import VariantVLMService


# ---------------------------------------------------------------------------
# 1. Positive Physics Trajectories (4 FPS ByteTrack Kinematics)
# ---------------------------------------------------------------------------

def test_kinematics_detects_loitering_pacing():
    obs = []
    # Person pacing back and forth for 12s (4 FPS -> 49 steps)
    for k in range(49):
        t = k * 0.25
        # Sinusoidal back-and-forth displacement over 120px with h=100px
        cx = 200.0 + 120.0 * math.sin(2.0 * math.pi * t / 4.0)
        obs.append(TrackObservation(t_sec=t, cx=cx, cy=250.0, w=45.0, h=100.0, cls_id=0, track_id=1))

    events, summary = analyze_chunk_kinematics(obs)
    tags = [ev.tag for ev in events]
    assert "loitering_pacing" in tags
    ev = [e for e in events if e.tag == "loitering_pacing"][0]
    assert ev.metrics["dwell_sec"] >= 11.5
    assert ev.metrics["pacing_ratio"] >= 2.2
    assert summary["max_dwell_sec"] >= 11.5


def test_kinematics_detects_running_rushing():
    obs = []
    # Person running at ~1.8 body-heights/sec (h=100 -> 180 px/s -> 45 px per 0.25s)
    for k in range(12):
        t = k * 0.25
        obs.append(TrackObservation(t_sec=t, cx=100.0 + 45.0 * k, cy=240.0, w=45.0, h=100.0, cls_id=0, track_id=2))

    events, summary = analyze_chunk_kinematics(obs)
    tags = [ev.tag for ev in events]
    assert "running_rushing" in tags
    ev = [e for e in events if e.tag == "running_rushing"][0]
    assert ev.metrics["peak_speed_bh_sec"] >= 1.7
    assert summary["max_norm_speed"] >= 1.7


def test_kinematics_detects_floor_anchored_bending_picking_up():
    obs = []
    y_floor = 350.0
    # 0.0..2.0s: standing upright (h=120, w=48 -> aspect=2.5, y_bottom=350)
    for k in range(9):
        t = k * 0.25
        h = 120.0
        obs.append(TrackObservation(t_sec=t, cx=300.0, cy=y_floor - h / 2.0, w=48.0, h=h, cls_id=0, track_id=3))
    # 2.25..3.5s: crouching / bending down (h=72 -> rel_h=0.60, w=56 -> aspect=1.28, y_bottom anchored at 352)
    for k in range(9, 15):
        t = k * 0.25
        h = 72.0
        obs.append(TrackObservation(t_sec=t, cx=302.0, cy=(y_floor + 2.0) - h / 2.0, w=56.0, h=h, cls_id=0, track_id=3))
    # 3.75..5.0s: standing back up (h=118 -> recovered >= 0.85)
    for k in range(15, 21):
        t = k * 0.25
        h = 118.0
        obs.append(TrackObservation(t_sec=t, cx=303.0, cy=y_floor - h / 2.0, w=48.0, h=h, cls_id=0, track_id=3))

    events, _ = analyze_chunk_kinematics(obs)
    tags = [ev.tag for ev in events]
    assert "bending_picking_up" in tags
    assert "falling_collapsed" not in tags
    ev = [e for e in events if e.tag == "bending_picking_up"][0]
    assert ev.metrics["min_rel_height"] <= 0.65
    assert ev.metrics["recovered"] == 1.0
    assert 2.0 <= ev.peak_timestamp <= 3.75


def test_kinematics_detects_falling_collapsed():
    obs = []
    # 0.0..1.5s: upright (h=120, w=50 -> aspect=2.4)
    for k in range(7):
        t = k * 0.25
        obs.append(TrackObservation(t_sec=t, cx=250.0, cy=240.0, w=50.0, h=120.0, cls_id=0, track_id=4))
    # 1.75..5.5s: collapsed horizontally on floor (h=48, w=96 -> aspect=0.50, hold=3.75s)
    for k in range(7, 23):
        t = k * 0.25
        obs.append(TrackObservation(t_sec=t, cx=260.0, cy=290.0, w=96.0, h=48.0, cls_id=0, track_id=4))

    events, _ = analyze_chunk_kinematics(obs)
    tags = [ev.tag for ev in events]
    assert "falling_collapsed" in tags
    assert "bending_picking_up" not in tags
    ev = [e for e in events if e.tag == "falling_collapsed"][0]
    assert ev.metrics["hold_sec"] >= 3.0


def test_kinematics_detects_accompanied_then_abandoned_bag_drop():
    obs = []
    # 0..3s: person (id=10) carries/stands right next to backpack (id=20, cls=24)
    for k in range(13):
        t = k * 0.25
        obs.append(TrackObservation(t_sec=t, cx=200.0, cy=250.0, w=45.0, h=100.0, cls_id=0, track_id=10))
        obs.append(TrackObservation(t_sec=t, cx=215.0, cy=285.0, w=30.0, h=35.0, cls_id=24, conf=0.75, track_id=20))
    # 3.25..12.0s: person walks away at normal 0.8 bh/s (20 px per 0.25s); bag stays stationary >5s unattended
    for k in range(13, 49):
        t = k * 0.25
        px = 200.0 + 20.0 * (k - 12)
        obs.append(TrackObservation(t_sec=t, cx=px, cy=250.0, w=45.0, h=100.0, cls_id=0, track_id=10))
        obs.append(TrackObservation(t_sec=t, cx=215.0, cy=285.0, w=30.0, h=35.0, cls_id=24, conf=0.75, track_id=20))

    events, summary = analyze_chunk_kinematics(obs, chunk_t_start=0.0)
    tags = [ev.tag for ev in events]
    assert "unattended_bag_drop" in tags
    assert summary["unattended_bag_sec"] >= 5.0


def test_kinematics_stitches_tracklets_across_brief_occlusion():
    obs = []
    # Track 101 paces at normal walking speed (amp=75, T=5s -> v_max ~ 0.94 bh/s),
    # occluded for 1.0s (k=23..25), resumes as Track 102 from 6.5..13.5s
    for k in range(23):
        t = k * 0.25
        cx = 200.0 + 75.0 * math.sin(2.0 * math.pi * t / 5.0)
        obs.append(TrackObservation(t_sec=t, cx=cx, cy=250.0, w=45.0, h=100.0, cls_id=0, track_id=101))
    for k in range(26, 55):
        t = k * 0.25
        cx = 200.0 + 75.0 * math.sin(2.0 * math.pi * t / 5.0)
        obs.append(TrackObservation(t_sec=t, cx=cx, cy=250.0, w=45.0, h=100.0, cls_id=0, track_id=102))

    events, summary = analyze_chunk_kinematics(obs)
    tags = [ev.tag for ev in events]
    assert "loitering_pacing" in tags
    assert summary["tracked_persons"] == 1.0


# ---------------------------------------------------------------------------
# 2. Adversarial False-Positive Tests (MUST emit 0 anomaly tags)
# ---------------------------------------------------------------------------

def test_adversarial_perspective_3x_height_walk_has_zero_false_positives():
    """Person walking smoothly away from hallway camera shrinking 3x (h=180 -> 60)."""
    obs = []
    # 8 seconds at 4 FPS = 33 frames. Normal walking down corridor:
    # h shrinks linearly from 180 -> 60 while y_bottom moves upward toward vanishing point.
    for k in range(33):
        t = k * 0.25
        frac = k / 32.0
        h = 180.0 - 120.0 * frac
        w = h / 2.3  # constant upright aspect ratio ~2.3
        y_bottom = 420.0 - 200.0 * frac  # floor edge moves away with perspective
        cy = y_bottom - 0.5 * h
        cx = 320.0 + 15.0 * frac
        obs.append(TrackObservation(t_sec=t, cx=cx, cy=cy, w=w, h=h, cls_id=0, track_id=50))

    events, _ = analyze_chunk_kinematics(obs)
    assert events == [], f"Expected 0 false-positive events on perspective walk, got: {events}"


def test_adversarial_two_students_standing_chatting_15s_no_loitering():
    """Two students standing close together (within 1.0 body-height) talking for 15s."""
    obs = []
    for k in range(61):
        t = k * 0.25
        obs.append(TrackObservation(t_sec=t, cx=200.0, cy=260.0, w=44.0, h=100.0, cls_id=0, track_id=61))
        obs.append(TrackObservation(t_sec=t, cx=275.0, cy=260.0, w=44.0, h=100.0, cls_id=0, track_id=62))

    events, _ = analyze_chunk_kinematics(obs)
    assert events == [], f"Expected 0 loitering events for chatting pair, got: {events}"


def test_adversarial_static_bag_from_t0_no_abandoned_alert():
    """Static bag present since t=0 with no owner ever near it."""
    obs = []
    for k in range(41):
        t = k * 0.25
        obs.append(TrackObservation(t_sec=t, cx=400.0, cy=310.0, w=32.0, h=36.0, cls_id=24, conf=0.85, track_id=70))

    events, _ = analyze_chunk_kinematics(obs, chunk_t_start=0.0)
    assert events == [], f"Expected 0 unattended_bag_drop for static t=0 bag, got: {events}"


# ---------------------------------------------------------------------------
# 3. 2-Tier d1-3B Service: Neutral Telemetry, Gated Floor, CUDA OOM Fallback
# ---------------------------------------------------------------------------

def test_d1_two_tier_neutral_telemetry_gated_floor_and_oom_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "D1_TRIAGE_BATCH_SIZE", 2)
    monkeypatch.setattr(settings, "D1_RISK_THRESHOLD", 0.38)
    p = tmp_path / "f.jpg"
    Image.new("RGB", (320, 240), color=(30, 40, 50)).save(p)

    seen_contexts = []
    single_calls = []

    class OomBatchD1Model:
        def system_one_batch(self, requests):
            raise RuntimeError("CUDA out of memory while running micro-batch")

        def system_one(self, context, questions, images):
            seen_contexts.append(context)
            single_calls.append(context["scene_id"])
            if context["scene_id"] == "sc_bend":
                return {
                    "answers": {
                        "person_present": {"noul": 0.92},
                        "vehicle_present": {"noul": 0.01},
                        "risk_score": {"score": 1.1},  # 0.275 -> corroborated (>= 0.25)
                        "behavior": {"choice": "bending_picking_up"},
                        "peering_or_tampering": {"noul": 0.12},
                        "object_drop_or_theft": {"noul": 0.68},
                        "evasive_behavior": {"noul": 0.08},
                        "primary_color": {"choice": "dark"},
                    }
                }
            return {
                "answers": {
                    "person_present": {"noul": 0.85},
                    "vehicle_present": {"noul": 0.02},
                    "risk_score": {"score": 0.4},  # 0.10 -> uncorroborated
                    "behavior": {"choice": "routine_activity"},
                    "peering_or_tampering": {"noul": 0.05},
                    "object_drop_or_theft": {"noul": 0.04},
                    "evasive_behavior": {"noul": 0.03},
                    "primary_color": {"choice": "blue"},
                }
            }

    svc = D1TriageService(model=OomBatchD1Model())
    resp = svc.triage_scenes(
        D1TriageRequest(
            scenes=[
                D1SceneTriageItem(
                    scene_id="sc_bend",
                    t_start=0.0,
                    t_end=10.0,
                    frame_paths=[str(p)],
                    kinematic_telemetry={"max_norm_speed": 0.45, "min_rel_height": 0.61, "label": "should_be_stripped"},
                    kinematic_events=[{"tag": "bending_picking_up", "confidence": 0.72, "t_start": 2.0, "t_end": 4.0}],
                ),
                D1SceneTriageItem(
                    scene_id="sc_routine",
                    t_start=10.0,
                    t_end=20.0,
                    frame_paths=[str(p)],
                    kinematic_events=[{"tag": "loitering_pacing", "confidence": 0.65}],  # below 0.80 & uncorroborated
                ),
            ]
        )
    )
    # OOM fallback ran both scenes sequentially
    assert single_calls == ["sc_bend", "sc_routine"]
    # Non-numeric strings are stripped from telemetry context (no prompt anchoring bias)
    assert "label" not in seen_contexts[0]["telemetry"]
    assert seen_contexts[0]["telemetry"]["min_rel_height"] == pytest.approx(0.61)

    r_bend, r_routine = resp.results
    assert r_bend.caption_priority == "high_risk"
    assert r_bend.fused_risk_score >= 0.51  # max(0.275, 0.75*0.68=0.51, floor=0.42)
    assert "bending_picking_up" in r_bend.action_tags
    assert "object_drop_or_theft" in r_bend.action_tags

    # Uncorroborated low-conf kinematic event must NOT artificially force high_risk
    assert r_routine.fused_risk_score < 0.38
    assert r_routine.caption_priority == "routine"


# ---------------------------------------------------------------------------
# 4. VLM Confirmation Contract & Post-VLM Refutation Downweight
# ---------------------------------------------------------------------------

def test_vlm_service_parses_confirmation_fields_and_repair_fallback(monkeypatch, tmp_path):
    p = tmp_path / "f.jpg"
    Image.new("RGB", (320, 240), color=(20, 20, 20)).save(p)

    svc = VariantVLMService("qwen3_vl_8b_q4km")
    monkeypatch.setattr(svc, "load", lambda: None)

    raw_json = json.dumps({
        "summary": "Person bends down to pick up a dropped backpack in hallway.",
        "objects": ["person", "backpack"],
        "attributes": ["dark jacket"],
        "actions": ["bending down", "picking up backpack"],
        "relations": ["person near backpack"],
        "temporal_events": ["bends at 3s", "stands up at 5s"],
        "uncertainty": [],
        "confirmed_anomaly": False,
        "action_tags": ["bending_picking_up"],
        "confirmation_reason": "Student simply picked up their own dropped backpack.",
    })
    monkeypatch.setattr(svc, "_generate_frames", lambda paths, prompt, max_new_tokens, frame_labels=None: raw_json)

    resp = svc.caption(
        CaptionRequest(
            scene_id="s1",
            frame_paths=[str(p)],
            timestamps=[1.0],
            expect_confirmation=True,
            suspected_tags=["bending_picking_up"],
        )
    )
    assert resp.json_valid is True
    assert resp.confirmed_anomaly is False
    assert resp.action_tags == ["bending_picking_up"]
    assert "dropped backpack" in resp.confirmation_reason

    # Verify partial recovery on truncated JSON preserves confirmed_anomaly
    partial = svc._extract_partial_caption(
        '{"summary": "Person peering into classroom doorway", "confirmed_anomaly": true, "confirmation_reason": "Peering into locked room"'
    )
    assert partial["confirmed_anomaly"] is True
    assert "locked room" in partial["confirmation_reason"]

    # Verify repair prompt retains confirmation keys when first output is non-JSON prose
    calls = {"n": 0, "prompts": []}

    def repair_gen(paths, prompt, max_new_tokens, frame_labels=None):
        calls["n"] += 1
        calls["prompts"].append(prompt)
        if calls["n"] == 1:
            return "The person is peering into a locked classroom door."
        return json.dumps({
            "summary": "Person peering into classroom doorway.",
            "objects": ["person", "door"],
            "attributes": [],
            "actions": ["peering"],
            "relations": [],
            "temporal_events": [],
            "uncertainty": [],
            "confirmed_anomaly": True,
            "action_tags": ["peering_or_tampering"],
            "confirmation_reason": "Repeatedly peering through locked classroom window.",
        })

    monkeypatch.setattr(svc, "_generate_frames", repair_gen)
    repaired = svc.caption(
        CaptionRequest(
            scene_id="s2",
            frame_paths=[str(p)],
            timestamps=[2.0],
            expect_confirmation=True,
            suspected_tags=["peering_or_tampering"],
        )
    )
    assert repaired.json_valid is True
    assert repaired.json_repaired is True
    assert repaired.confirmed_anomaly is True
    assert "confirmed_anomaly" in calls["prompts"][1]
    assert "peering_or_tampering" in repaired.action_tags


def test_post_vlm_refutation_downweights_fused_risk_in_d1_triage_v2(monkeypatch, tmp_path):
    from app.inference import client as client_mod
    from app.pipeline import ingestion_manager as im_mod
    from app.retrieval import vlm_artifacts as va_mod

    p = tmp_path / "f1.jpg"
    Image.new("RGB", (320, 240), color=(15, 25, 35)).save(p)

    persisted_batches = []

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

        def delete(self, expr):
            return None

        def add(self, rows):
            persisted_batches.append(list(rows))

        def update(self, where=None, values=None):
            return None

    scenes = [{"id": "sc1", "video_id": "v1", "t_start": 0.0, "t_end": 12.0}]
    frames = [{"id": "fr1", "video_id": "v1", "scene_id": "sc1", "timestamp": 4.0, "frame_path": str(p)}]
    tables = {
        "scenes_v2": FakeTable(scenes),
        "video_frames_v2": FakeTable(frames),
        "d1_triage_v2": FakeTable([]),
        "d1_triage_v1": FakeTable([]),
        "videos": FakeTable([{"id": "v1"}]),
    }
    monkeypatch.setattr(im_mod.db_manager, "get_table", lambda name: tables[name])
    monkeypatch.setattr(settings, "KEYFRAMES_DIR", tmp_path)
    monkeypatch.setattr(settings, "INFERENCE_WORKER_ENABLED", True)
    monkeypatch.setattr(settings, "ENABLE_D1_TRIAGE", True)
    monkeypatch.setattr(settings, "D1_SELECTIVE_CAPTION_ONLY", True)
    monkeypatch.setattr(settings, "D1_RISK_THRESHOLD", 0.38)
    monkeypatch.setattr(client_mod.inference_client, "health", lambda: {"status": "healthy"})
    monkeypatch.setattr(client_mod.inference_client, "d1_unload", lambda: None)
    monkeypatch.setattr(client_mod.inference_client, "vlm_unload", lambda backend: None)
    monkeypatch.setattr(
        client_mod.inference_client,
        "d1_triage_scenes",
        lambda req: D1TriageResponse(
            results=[
                D1SceneTriageResult(
                    scene_id="sc1",
                    d1_risk_score=0.68,
                    fused_risk_score=0.68,
                    person_prob=0.95,
                    behavior_label="loitering_pacing",
                    action_tags=["loitering_pacing"],
                    caption_priority="high_risk",
                )
            ]
        ),
    )

    seen_cap_reqs = []

    def fake_vlm_caption(req, timeout_sec=240.0):
        seen_cap_reqs.append(req)
        return CaptionResponse(
            summary="Two students casually waiting for class outside classroom.",
            json_valid=True,
            status="generated",
            vlm_backend=req.vlm_backend,
            confirmed_anomaly=False,
            action_tags=[],
            confirmation_reason="Students chatting peacefully while waiting for lecture.",
        )

    monkeypatch.setattr(client_mod.inference_client, "vlm_caption", fake_vlm_caption)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "caption_rows", lambda *a, **kw: [])
    monkeypatch.setattr(va_mod.vlm_artifact_store, "set_metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "save_caption", lambda *a, **kw: None)

    mgr = ProgressiveIngestionManager()
    mgr.process_video_primary_captions("v1")

    assert len(seen_cap_reqs) == 1
    assert seen_cap_reqs[0].expect_confirmation is True
    assert seen_cap_reqs[0].suspected_tags == ["loitering_pacing"]
    # Final atomic flush should reflect refuted status and downweighted fused_risk_score <= 0.20
    final_rows = persisted_batches[-1]
    assert len(final_rows) == 1
    assert final_rows[0]["vlm_status"] == "refuted"
    assert final_rows[0]["vlm_confirmed"] is False
    assert final_rows[0]["fused_risk_score"] <= 0.20


# ---------------------------------------------------------------------------
# 5. Span-Masked Thai/EN Retrieval, Interval Localization & /triage-alerts API
# ---------------------------------------------------------------------------

def test_span_masked_intents_prevent_thai_substring_collisions():
    # "รถยนต์วิ่งผ่าน" MUST NOT trigger running_rushing ("วิ่ง")
    car_intents = HybridMomentSearchEngine._extract_triage_intents("รถยนต์วิ่งผ่านหน้าตึก")
    assert car_intents["wants_vehicle"] is True
    assert "running_rushing" not in car_intents["wanted_tags"]

    # "คนเดินวน" MUST trigger loitering_pacing + risk, NOT routine walking ("เดิน")
    loiter_intents = HybridMomentSearchEngine._extract_triage_intents("คนเดินวนน่าสงสัย")
    assert "loitering_pacing" in loiter_intents["wanted_tags"]
    assert loiter_intents["wants_risk"] is True
    assert loiter_intents["wants_walk"] is False

    # "empty corridor" MUST trigger nothing
    empty_intents = HybridMomentSearchEngine._extract_triage_intents("empty corridor")
    assert not any([
        empty_intents["wants_risk"],
        empty_intents["wants_walk"],
        empty_intents["wants_vehicle"],
        bool(empty_intents["wanted_tags"]),
        bool(empty_intents["wanted_colors"]),
    ])

    # Query expander covers hallway phrases and preserves car peering for แอบส่อง
    exp = VisualQueryDecomposer()
    bend_exp = exp.expand_query("คนก้มเก็บของ")
    assert "bending down" in bend_exp["english_visual_str"]
    peer_terms = " ".join(exp.concept_dict["แอบส่อง"]["visual"])
    assert "looking into car" in peer_terms
    assert "doorway" in peer_terms


def test_interval_localized_triage_frame_scores_and_alerts_filtering(monkeypatch):
    import app.api.v1.video as video_api
    import app.retrieval.search_engine as se_mod

    v2_rows = [
        {
            "video_id": "v1",
            "scene_id": "sc_confirmed",
            "t_start": 0.0,
            "t_end": 30.0,
            "d1_risk_score": 0.70,
            "fused_risk_score": 0.85,
            "person_prob": 0.95,
            "vehicle_prob": 0.01,
            "behavior_label": "bending_picking_up",
            "primary_color": "dark",
            "caption_priority": "high_risk",
            "action_tags_json": json.dumps(["bending_picking_up"]),
            "flags_json": json.dumps({"object_drop_or_theft": 0.72}),
            "kinematics_json": json.dumps({
                "events": [{"tag": "bending_picking_up", "t_start": 10.0, "t_end": 13.0, "peak_timestamp": 11.5, "confidence": 0.85}]
            }),
            "vlm_status": "confirmed",
            "vlm_confirmed": True,
            "vlm_reason": "Person crouched and picked up item near locker.",
        },
        {
            "video_id": "v1",
            "scene_id": "sc_refuted",
            "t_start": 30.0,
            "t_end": 60.0,
            "d1_risk_score": 0.55,
            "fused_risk_score": 0.18,
            "person_prob": 0.90,
            "vehicle_prob": 0.01,
            "behavior_label": "loitering_pacing",
            "primary_color": "blue",
            "caption_priority": "routine",
            "action_tags_json": json.dumps(["loitering_pacing"]),
            "flags_json": json.dumps({}),
            "kinematics_json": json.dumps({}),
            "vlm_status": "refuted",
            "vlm_confirmed": False,
            "vlm_reason": "Routine student conversation.",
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
        lambda name: FakeTable(v2_rows if name == "d1_triage_v2" else [{"id": "v1"}]),
    )
    monkeypatch.setattr(
        video_api.db_manager,
        "get_table",
        lambda name: FakeTable(v2_rows if name == "d1_triage_v2" else [{"id": "v1"}]),
    )

    frames = [
        {"scene_id": "sc_confirmed", "timestamp": 2.0},   # outside [8.5, 14.5] -> 0.35x baseline
        {"scene_id": "sc_confirmed", "timestamp": 11.5},  # inside [8.5, 14.5] -> 1.0x peak
        {"scene_id": "sc_confirmed", "timestamp": 25.0},  # outside -> 0.35x baseline
    ]
    frame_scores = HybridMomentSearchEngine._d1_triage_frame_scores("v1", "คนก้มเก็บของ", frames)
    assert frame_scores[1] > frame_scores[0] * 2.5
    assert frame_scores[1] > frame_scores[2] * 2.5

    # Refuted scene is suppressed vs confirmed scene
    scene_scores = HybridMomentSearchEngine._d1_triage_scores_by_scene("v1", "คนน่าสงสัย")
    assert scene_scores["sc_confirmed"] > 0.90
    assert scene_scores["sc_refuted"] < 0.20

    # /triage-alerts filtering by action_tag and confirmed_only
    res_all = asyncio.run(video_api.get_video_triage_alerts("v1", action_tag="bending_picking_up", confirmed_only=True))
    assert res_all["high_risk_count"] == 1
    assert len(res_all["alerts"]) == 1
    assert res_all["alerts"][0]["scene_id"] == "sc_confirmed"
    assert res_all["alerts"][0]["vlm_status"] == "confirmed"
    assert res_all["alerts"][0]["vlm_confirmed"] is True
    assert "bending_picking_up" in res_all["alerts"][0]["action_tags"]


def test_web_ui_backend_guards_phase1_sticky_rebuild_lock_and_video_id_validation(monkeypatch):
    from fastapi import HTTPException
    from app.api.v1 import captions as captions_api
    from app.api.v1 import video as video_api
    from app.api.v1.websocket import ConnectionManager

    # 1. Sticky phase1_ready survives immediate Phase 2 progress overwrite
    mgr = ConnectionManager()
    mgr.update_progress("vid_1", 100, "Phase 1 Ready", stage="complete", phase="phase1")
    assert mgr.get_progress("vid_1")["phase1_ready"] is True
    mgr.update_progress("vid_1", 10, "Running d1 triage", stage="dense_visual_caption", phase="phase2")
    assert mgr.get_progress("vid_1")["phase1_ready"] is True

    # 2. video_id validation rejects path traversal and filter injection
    with pytest.raises(HTTPException) as exc1:
        asyncio.run(video_api.get_video_triage_alerts("../secret"))
    assert exc1.value.status_code == 400
    with pytest.raises(HTTPException) as exc2:
        asyncio.run(video_api.delete_video("v1' OR '1'='1"))
    assert exc2.value.status_code == 400

    # 3. POST /captions/rebuild is idempotent when job is already running
    monkeypatch.setattr(captions_api, "_video_exists", lambda vid: True)
    monkeypatch.setattr(captions_api.ingestion_manager, "is_caption_job_running", lambda vid: True)
    res = captions_api.rebuild_captions("vid_1", max_frames=8, force=True)
    assert res["status"] == "already_running"


def test_reconcile_orphan_jobs_and_cross_chunk_kinematic_stitching(monkeypatch, tmp_path):
    from app.retrieval.vlm_artifacts import VLMArtifactStore, vlm_artifact_store
    from app.inference.contracts import YoloTrackChunkRequest
    from inference_worker.yolo_service import YoloTrackingService

    # 1. reconcile_orphan_jobs must handle DB errors cleanly without NameError on logger,
    #    and only process rows in running/pending state (never mark ready jobs as interrupted).
    monkeypatch.setattr(VLMArtifactStore, "_rows", classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(RuntimeError("db down"))))
    assert vlm_artifact_store.reconcile_orphan_jobs() == 0

    monkeypatch.setattr(
        VLMArtifactStore,
        "_rows",
        classmethod(lambda cls, table, where=None, limit=1000: [{"id": "m1", "video_id": "v1", "vlm_backend": "qwen3_vl_8b_q4km", "status": "ready", "build_status": "ready"}]),
    )
    assert vlm_artifact_store.reconcile_orphan_jobs() == 0

    # 2. Cross-chunk continuity: bag accompanied at 57..59s (chunk 0) and left abandoned at 59..66s (crosses 60s boundary)
    class FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeBoxes:
        def __init__(self, cls_arr, id_arr, xywh_arr, conf_arr):
            self.cls = FakeTensor(cls_arr)
            self.id = FakeTensor(id_arr)
            self.xywh = FakeTensor(xywh_arr)
            self.conf = FakeTensor(conf_arr)

        def __len__(self):
            return len(self.cls.arr)

    class CrossChunkCap:
        def __init__(self, path):
            self.pos = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 4.0 if prop == 5 else 480.0  # 4 FPS, 120s

        def set(self, prop, val):
            self.pos = int(val)

        def grab(self):
            self.pos += 1
            return self.pos <= 480

        def retrieve(self):
            return True, np.zeros((360, 640, 3), dtype=np.uint8)

        def read(self):
            ok = self.pos < 480
            self.pos += 1
            return ok, np.zeros((360, 640, 3), dtype=np.uint8)

        def release(self):
            return None

    class CrossChunkYolo:
        def __init__(self):
            self.frame_t = 0.0

        def track(self, bgr, persist=True, tracker="bytetrack.yaml", classes=None, conf=0.25, verbose=False):
            t = self.frame_t
            self.frame_t += 0.25
            # t in 55..69s: person (id=1) enters with bag (id=2), drops it at t=58s, walks away 58.25..69s (~0.8 bh/s)
            if 55.0 <= t < 58.0:
                return [SimpleNamespace(boxes=FakeBoxes(
                    [0, 24],
                    [1, 2],
                    [[200.0, 250.0, 44.0, 100.0], [215.0, 285.0, 30.0, 35.0]],
                    [0.9, 0.8],
                ))]
            if 58.0 <= t <= 69.0:
                px = 200.0 + 80.0 * (t - 58.0)
                return [SimpleNamespace(boxes=FakeBoxes(
                    [0, 24],
                    [1, 2],
                    [[px, 250.0, 44.0, 100.0], [215.0, 285.0, 30.0, 35.0]],
                    [0.9, 0.8],
                ))]
            return [SimpleNamespace(boxes=None)]

    monkeypatch.setattr("inference_worker.yolo_service.cv2.VideoCapture", CrossChunkCap)
    yolo_inst = CrossChunkYolo()
    svc = YoloTrackingService(model=yolo_inst)

    # Chunk 0: 0..60s (bag abandoned only ~2s before chunk end -> not yet 5s)
    r0 = svc.track_chunk(YoloTrackChunkRequest(
        video_path=str(tmp_path / "long_hallway.mp4"),
        t_start=0.0,
        t_end=60.0,
        stride_sec=0.25,
        reset_tracker=True,
    ))
    assert "unattended_bag_drop" not in [e.tag for e in r0.kinematic_events]

    # Chunk 1: 60..72s (reset_tracker=False -> tail buffer stitches 55..60s + 60..67s -> detects bag drop!)
    yolo_inst.frame_t = 60.0
    r1 = svc.track_chunk(YoloTrackChunkRequest(
        video_path=str(tmp_path / "long_hallway.mp4"),
        t_start=60.0,
        t_end=72.0,
        stride_sec=0.25,
        reset_tracker=False,
    ))
    assert "unattended_bag_drop" in [e.tag for e in r1.kinematic_events]

    # 3. _merge_chunk_kinematic_events deduplicates adjacent overlapping intervals of same (tag, track_id)
    merged = ProgressiveIngestionManager._merge_chunk_kinematic_events([
        {"tag": "loitering_pacing", "track_id": 5, "t_start": 50.0, "t_end": 60.0, "peak_timestamp": 55.0, "confidence": 0.72, "metrics": {"dwell_sec": 10.0}},
        {"tag": "loitering_pacing", "track_id": 5, "t_start": 52.0, "t_end": 66.0, "peak_timestamp": 59.0, "confidence": 0.88, "metrics": {"dwell_sec": 14.0}},
    ])
    assert len(merged) == 1
    assert merged[0]["t_start"] == 50.0
    assert merged[0]["t_end"] == 66.0
    assert merged[0]["confidence"] == 0.88


