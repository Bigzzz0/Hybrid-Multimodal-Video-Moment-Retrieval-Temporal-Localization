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
    monkeypatch.setattr(settings, "D1_NEEDS_REVIEW_THRESHOLD", 0.50)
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
                    d1_risk_score=0.45,
                    fused_risk_score=0.45,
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


def test_anomaly_subwindow_localizer_pins_fall_timing(monkeypatch):
    from app.retrieval import anomaly_localizer as al

    al._TEXT_VEC_CACHE.clear()
    al._SCENE_LOC_CACHE.clear()

    def _fake_encode(text: str):
        if "falling" in text or "collapsed" in text:
            return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(al, "_encode_unit", _fake_encode)

    frames = [
        {"timestamp": 0.1, "siglip2_vector": [0.0, 1.0, 0.0, 0.0]},
        {"timestamp": 2.0, "siglip2_vector": [0.05, 0.99, 0.0, 0.0]},
        {"timestamp": 4.0, "siglip2_vector": [0.05, 0.99, 0.0, 0.0]},
        {"timestamp": 6.2, "siglip2_vector": [0.75, 0.65, 0.0, 0.0]},
        {"timestamp": 8.4, "siglip2_vector": [1.0, 0.0, 0.0, 0.0]},
        {"timestamp": 9.2, "siglip2_vector": [0.95, 0.1, 0.0, 0.0]},
    ]
    res = al.localize_scene_subwindow(
        video_id="v_sub",
        scene_id="s_sub",
        t_start=0.07,
        t_end=9.2,
        action_tags=["falling_collapsed"],
        vlm_reason="Man falls at end of clip.",
        scene_frames=frames,
    )
    assert res is not None
    assert 5.0 <= res["focus_t_start"] <= 6.5
    assert res["focus_t_end"] == 9.2
    assert res["peak_t"] >= 8.0
    assert len(res["timeline_points"]) >= 6
    assert res["timeline_points"][0]["score"] < 0.25
    assert res["timeline_points"][-1]["score"] > 0.80


def test_kinematics_altercation_proximity_burst_and_bag_conf_028():
    from inference_worker.kinematics import TrackObservation, analyze_chunk_kinematics

    # 1. Scuffle with repeated back-and-forth relative reversals and box overlap -> detects burst
    scuffle_obs = []
    dx_pairs = [(100.0, 120.0), (125.0, 102.0), (96.0, 124.0), (128.0, 98.0), (95.0, 122.0), (130.0, 96.0)]
    for i, (x1, x2) in enumerate(dx_pairs):
        t = i * 0.35
        scuffle_obs.append(TrackObservation(t_sec=t, cx=x1, cy=100.0, w=45.0, h=60.0, cls_id=0, conf=0.9, track_id=1))
        scuffle_obs.append(TrackObservation(t_sec=t, cx=x2, cy=100.0, w=45.0, h=60.0, cls_id=0, conf=0.9, track_id=2))
    events, _ = analyze_chunk_kinematics(scuffle_obs)
    assert any(ev.tag == "altercation_proximity_burst" for ev in events)

    # 2. Clean linear crossing without oscillatory violence -> NO false positive
    walk_obs = []
    for i in range(8):
        t = i * 0.25
        walk_obs.append(TrackObservation(t_sec=t, cx=60.0 + i * 25.0, cy=100.0, w=30.0, h=60.0, cls_id=0, conf=0.9, track_id=10))
        walk_obs.append(TrackObservation(t_sec=t, cx=235.0 - i * 25.0, cy=102.0, w=30.0, h=60.0, cls_id=0, conf=0.9, track_id=11))
    walk_events, _ = analyze_chunk_kinematics(walk_obs)
    assert not any(ev.tag == "altercation_proximity_burst" for ev in walk_events)

    # 3. Bag conf=0.31 (>=0.28) appearing at t>=3s (after chunk start) triggers unattended_bag_drop, conf=0.22 does not
    bag_obs_ok = [
        TrackObservation(t_sec=3.0 + i * 1.0, cx=200.0, cy=180.0, w=25.0, h=25.0, cls_id=24, conf=0.31, track_id=50)
        for i in range(10)
    ]
    bag_ev_ok, _ = analyze_chunk_kinematics(bag_obs_ok)
    assert any(ev.tag == "unattended_bag_drop" for ev in bag_ev_ok)

    bag_obs_low = [
        TrackObservation(t_sec=3.0 + i * 1.0, cx=200.0, cy=180.0, w=25.0, h=25.0, cls_id=24, conf=0.22, track_id=51)
        for i in range(10)
    ]
    bag_ev_low, _ = analyze_chunk_kinematics(bag_obs_low)
    assert not any(ev.tag == "unattended_bag_drop" for ev in bag_ev_low)


def test_d1_triage_v2_five_flags_escalation_and_routine_guard():
    from app.inference.contracts import D1SceneTriageItem
    from inference_worker.d1_service import D1TriageService

    svc = D1TriageService()

    # CAVIAR_LeftBag style subtle drop: object_drop_or_theft=0.469, behavior=bending_picking_up
    res_drop = svc._build_result(
        D1SceneTriageItem(scene_id="s_drop", t_start=34.0, t_end=41.5),
        {
            "answers": {
                "risk_score": {"score": 1.0},
                "person_present": {"noul": 0.9},
                "vehicle_present": {"noul": 0.05},
                "behavior": {"choice": "bending_picking_up"},
                "primary_color": {"choice": "dark"},
                "peering_or_tampering": {"noul": 0.1},
                "object_drop_or_theft": {"noul": 0.469},
                "evasive_behavior": {"noul": 0.12},
                "physical_altercation": {"noul": 0.05},
                "weapon_or_threatening": {"noul": 0.04},
            }
        },
        latency_ms=40.0,
        threshold=0.38,
    )
    assert set(res_drop.flags.keys()) == {
        "peering_or_tampering",
        "object_drop_or_theft",
        "evasive_behavior",
        "physical_altercation",
        "weapon_or_threatening",
        "fire_smoke_or_explosion",
    }
    assert res_drop.fused_risk_score >= 0.398
    assert res_drop.caption_priority == "high_risk"

    # Routine control scene stays below 0.38 threshold
    res_routine = svc._build_result(
        D1SceneTriageItem(scene_id="s_norm", t_start=0.0, t_end=6.0),
        {
            "answers": {
                "risk_score": {"score": 1.0},
                "person_present": {"noul": 0.9},
                "vehicle_present": {"noul": 0.05},
                "behavior": {"choice": "routine_activity"},
                "primary_color": {"choice": "blue"},
                "peering_or_tampering": {"noul": 0.15},
                "object_drop_or_theft": {"noul": 0.35},
                "evasive_behavior": {"noul": 0.1},
                "physical_altercation": {"noul": 0.05},
                "weapon_or_threatening": {"noul": 0.02},
            }
        },
        latency_ms=35.0,
        threshold=0.38,
    )
    assert res_routine.fused_risk_score < 0.38
    assert res_routine.caption_priority == "routine"

    # Altercation burst + flag pushes floor >= 0.55 and canonical tag fighting_or_vandalism
    res_fight = svc._build_result(
        D1SceneTriageItem(
            scene_id="s_fight",
            t_start=5.0,
            t_end=11.0,
            kinematic_events=[{"tag": "altercation_proximity_burst", "confidence": 0.78}],
        ),
        {
            "answers": {
                "risk_score": {"score": 1.2},
                "behavior": {"choice": "routine_activity"},
                "physical_altercation": {"noul": 0.62},
            }
        },
        latency_ms=38.0,
        threshold=0.38,
    )
    assert res_fight.fused_risk_score >= 0.55
    assert "fighting_or_vandalism" in res_fight.action_tags


def test_subwindow_triage_and_chronological_precontext_capped_to_8(monkeypatch, tmp_path):
    from app.inference import client as client_mod
    from app.pipeline import ingestion_manager as im_mod
    from app.retrieval import vlm_artifacts as va_mod

    frame_rows = []
    for idx in range(10):
        fp = tmp_path / f"early_{idx}.jpg"
        Image.new("RGB", (320, 240), color=(20, 20, 20)).save(fp)
        frame_rows.append(
            {
                "id": f"f_e_{idx}",
                "video_id": "v_ctx",
                "scene_id": "sc_early",
                "timestamp": idx * 1.8,
                "frame_path": str(fp),
                "transition_energy": 0.9 if idx in (6, 7) else 0.05,
            }
        )
    for idx in range(6):
        fp = tmp_path / f"late_{idx}.jpg"
        Image.new("RGB", (320, 240), color=(40, 40, 40)).save(fp)
        frame_rows.append(
            {
                "id": f"f_l_{idx}",
                "video_id": "v_ctx",
                "scene_id": "sc_late",
                "timestamp": 18.5 + idx * 1.0,
                "frame_path": str(fp),
                "transition_energy": 0.4,
            }
        )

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
            return None

        def update(self, where=None, values=None):
            return None

    # Notice sc_late is listed AFTER sc_early in DB, and will be sorted FIRST by risk;
    # chronological prev_scene_by_id must still map sc_late -> sc_early (not reversed!).
    scenes = [
        {"id": "sc_early", "video_id": "v_ctx", "t_start": 0.0, "t_end": 18.0, "kinematics_json": '{"summary": {"tracked_persons": 1.0}, "events": []}'},
        {"id": "sc_late", "video_id": "v_ctx", "t_start": 18.5, "t_end": 23.5, "kinematics_json": '{"summary": {"tracked_persons": 1.0}, "events": []}'},
    ]
    tables = {
        "scenes_v2": FakeTable(scenes),
        "video_frames_v2": FakeTable(frame_rows),
        "d1_triage_v2": FakeTable([]),
        "d1_triage_v1": FakeTable([]),
        "videos": FakeTable([{"id": "v_ctx"}]),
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

    seen_triage_ids = []

    def fake_triage(req):
        out = []
        for item in req.scenes:
            seen_triage_ids.append(item.scene_id)
            if item.scene_id == "sc_late":
                risk = 0.85
            elif item.scene_id.startswith("sc_early__win_"):
                risk = 0.25
            else:
                risk = 0.18
            out.append(
                D1SceneTriageResult(
                    scene_id=item.scene_id,
                    d1_risk_score=risk,
                    fused_risk_score=risk,
                    behavior_label="object_drop_or_theft" if item.scene_id == "sc_late" else "routine_activity",
                    action_tags=["object_drop_or_theft"] if item.scene_id == "sc_late" else [],
                    caption_priority="high_risk" if risk >= 0.38 else "routine",
                )
            )
        return D1TriageResponse(results=out)

    monkeypatch.setattr(client_mod.inference_client, "d1_triage_scenes", fake_triage)

    cap_reqs = []

    def fake_vlm_caption(req, timeout_sec=240.0):
        cap_reqs.append(req)
        return CaptionResponse(
            summary="Person walks away leaving unattended backpack.",
            json_valid=True,
            status="generated",
            vlm_backend=req.vlm_backend,
            confirmed_anomaly=True,
            action_tags=["unattended_bag_drop"],
            confirmation_reason="Backpack remains unattended after person exits.",
        )

    monkeypatch.setattr(client_mod.inference_client, "vlm_caption", fake_vlm_caption)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "caption_rows", lambda *a, **kw: [])
    monkeypatch.setattr(va_mod.vlm_artifact_store, "set_metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "save_caption", lambda *a, **kw: None)

    mgr = ProgressiveIngestionManager()
    mgr.process_video_primary_captions("v_ctx")

    # Activity-gated sub-windows capped at <= 3 for sc_early
    early_wins = [sid for sid in seen_triage_ids if sid.startswith("sc_early__win_")]
    assert 1 <= len(early_wins) <= 3

    # Qwen called only on high-risk sc_late, with <= 8 frames and chronological Before/Current labels
    assert len(cap_reqs) == 1
    req = cap_reqs[0]
    assert req.expect_confirmation is True
    assert len(req.frame_paths) <= 8
    assert len(req.frame_labels) == len(req.frame_paths)
    assert any(lbl.startswith("Before scene") for lbl in req.frame_labels[:2])
    assert any(lbl.startswith("Current scene") for lbl in req.frame_labels[2:])


def test_vlm_encode_frame_b64_downsizes_large_image(tmp_path):
    import base64
    import io
    from inference_worker.vlm_service import VariantVLMService

    p = tmp_path / "big.png"
    Image.new("RGB", (1920, 1080), color=(90, 110, 130)).save(p)
    mime, b64 = VariantVLMService._encode_frame_b64(str(p), max_side=672)
    assert mime == "image/jpeg"
    with Image.open(io.BytesIO(base64.b64decode(b64))) as out_img:
        assert max(out_img.width, out_img.height) == 672
        assert out_img.width == 672


def test_d1_triage_v3_sixth_flag_fire_smoke_or_explosion():
    from app.inference.contracts import D1SceneTriageItem
    from inference_worker.d1_service import D1TriageService

    svc = D1TriageService()
    res = svc._build_result(
        D1SceneTriageItem(scene_id="s_fire", t_start=0.0, t_end=10.0),
        {
            "answers": {
                "risk_score": {"score": 2.4},
                "person_present": {"noul": 0.2},
                "vehicle_present": {"noul": 0.4},
                "behavior": {"choice": "vehicle_driving"},
                "primary_color": {"choice": "red_orange"},
                "fire_smoke_or_explosion": {"noul": 0.72},
            }
        },
        latency_ms=30.0,
        threshold=0.38,
    )
    assert "fire_smoke_or_explosion" in res.flags
    assert res.flags["fire_smoke_or_explosion"] == 0.72
    assert "fire_or_explosion" in res.action_tags
    assert res.fused_risk_score >= 0.60


def test_v3_pass2_raw_dense_confirmation_and_needs_review_and_resume(monkeypatch, tmp_path):
    import cv2
    import numpy as np
    from app.inference import client as client_mod
    from app.pipeline import ingestion_manager as im_mod
    from app.retrieval import vlm_artifacts as va_mod

    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120))
    for i in range(24):
        frame = np.full((120, 160, 3), i * 8, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    kf = tmp_path / "kf0.jpg"
    Image.new("RGB", (160, 120), color=(30, 30, 30)).save(kf)

    persisted_triage = []
    saved_captions = []

    class FakeTable:
        def __init__(self, rows):
            self.rows = list(rows)

        def search(self):
            return self

        def where(self, expr):
            return self

        def limit(self, n):
            return self

        def to_list(self):
            return list(self.rows)

        def delete(self, expr):
            self.rows = []

        def add(self, rows):
            self.rows.extend(list(rows))
            persisted_triage.append(list(rows))

        def update(self, where=None, values=None):
            return None

    # --- Case A: Pass-1 refutes (d1=0.62), Pass-2 raw dense frames confirm ---
    scenes_a = [{"id": "sc_a", "video_id": "va", "t_start": 0.0, "t_end": 5.5, "kinematics_json": '{"summary": {"tracked_actors": 2.0}, "events": []}'}]
    frames_a = [{"id": "fa0", "video_id": "va", "scene_id": "sc_a", "timestamp": 1.0, "frame_path": str(kf), "transition_energy": 0.6}]
    tables = {
        "scenes_v2": FakeTable(scenes_a),
        "video_frames_v2": FakeTable(frames_a),
        "d1_triage_v2": FakeTable([]),
        "d1_triage_v1": FakeTable([]),
        "videos": FakeTable([{"id": "va", "filepath": str(vid_path)}]),
    }
    monkeypatch.setattr(im_mod.db_manager, "get_table", lambda name: tables[name])
    monkeypatch.setattr(settings, "KEYFRAMES_DIR", tmp_path)
    monkeypatch.setattr(settings, "INFERENCE_WORKER_ENABLED", True)
    monkeypatch.setattr(settings, "ENABLE_D1_TRIAGE", True)
    monkeypatch.setattr(settings, "D1_SELECTIVE_CAPTION_ONLY", True)
    monkeypatch.setattr(settings, "D1_RISK_THRESHOLD", 0.38)
    monkeypatch.setattr(settings, "D1_NEEDS_REVIEW_THRESHOLD", 0.50)
    monkeypatch.setattr(client_mod.inference_client, "health", lambda: {"status": "healthy"})
    monkeypatch.setattr(client_mod.inference_client, "d1_unload", lambda: None)
    monkeypatch.setattr(client_mod.inference_client, "vlm_unload", lambda backend: None)
    monkeypatch.setattr(
        client_mod.inference_client,
        "d1_triage_scenes",
        lambda req: D1TriageResponse(
            results=[
                D1SceneTriageResult(
                    scene_id=req.scenes[0].scene_id,
                    d1_risk_score=0.62,
                    fused_risk_score=0.62,
                    behavior_label="falling_or_fighting",
                    action_tags=["fighting_or_vandalism"],
                    flags={"physical_altercation": 0.58},
                    caption_priority="high_risk",
                )
            ]
        ),
    )

    cap_calls = []

    def fake_cap_a(req, timeout_sec=240.0):
        cap_calls.append(req)
        if len(cap_calls) == 1:
            return CaptionResponse(
                summary="People near wall.",
                json_valid=True,
                status="generated",
                vlm_backend=req.vlm_backend,
                confirmed_anomaly=False,
                confirmation_reason="Initial sparse view routine.",
            )
        return CaptionResponse(
            summary="Person strikes another person forcefully.",
            json_valid=True,
            status="generated",
            vlm_backend=req.vlm_backend,
            confirmed_anomaly=True,
            action_tags=["physical_altercation"],
            confirmation_reason="Clear physical assault seen across dense frames.",
        )

    monkeypatch.setattr(client_mod.inference_client, "vlm_caption", fake_cap_a)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "caption_rows", lambda *a, **kw: [])
    monkeypatch.setattr(va_mod.vlm_artifact_store, "set_metadata", lambda *a, **kw: None)
    monkeypatch.setattr(
        va_mod.vlm_artifact_store,
        "save_caption",
        lambda vid, var, sk, sid, ts, te, tss, resp, pv, artifact_version=None: saved_captions.append((sid, resp)),
    )

    mgr = ProgressiveIngestionManager()
    mgr.process_video_primary_captions("va")
    assert len(cap_calls) == 2
    assert any(lbl.startswith("Dense frame") for lbl in cap_calls[1].frame_labels)
    assert persisted_triage[-1][0]["vlm_status"] == "confirmed"
    assert persisted_triage[-1][0]["fused_risk_score"] >= 0.75

    # --- Case B: Both Pass-1 & Pass-2 refute, but high d1=0.84 -> needs_review [0.45, 0.68] & clean save_caption tags ---
    persisted_triage.clear()
    saved_captions.clear()
    cap_calls.clear()
    monkeypatch.setattr(
        client_mod.inference_client,
        "d1_triage_scenes",
        lambda req: D1TriageResponse(
            results=[
                D1SceneTriageResult(
                    scene_id=req.scenes[0].scene_id,
                    d1_risk_score=0.84,
                    fused_risk_score=0.84,
                    behavior_label="falling_or_fighting",
                    action_tags=["fighting_or_vandalism"],
                    flags={"physical_altercation": 0.78, "weapon_or_threatening": 0.75},
                    caption_priority="high_risk",
                )
            ]
        ),
    )
    def fake_cap_refute(req, timeout_sec=240.0):
        cap_calls.append(req)
        return CaptionResponse(
            summary="Man holds yellow pole near beds.",
            json_valid=True,
            status="generated",
            vlm_backend=req.vlm_backend,
            confirmed_anomaly=False,
            action_tags=["fighting_or_vandalism"],
            confirmation_reason="No physical blow seen clearly.",
        )

    monkeypatch.setattr(client_mod.inference_client, "vlm_caption", fake_cap_refute)
    mgr.process_video_primary_captions("va")
    row_b = persisted_triage[-1][0]
    assert row_b["vlm_status"] == "needs_review"
    assert row_b["vlm_confirmed"] is False
    assert 0.45 <= row_b["fused_risk_score"] <= 0.68
    assert saved_captions[-1][1].action_tags == []

    # --- Case B2: [0.50, 0.70) calibration (d1=0.55 / fire_smoke=0.53) keeps needs_review & strips rejected VLM tags ---
    persisted_triage.clear()
    saved_captions.clear()
    cap_calls.clear()
    monkeypatch.setattr(
        client_mod.inference_client,
        "d1_triage_scenes",
        lambda req: D1TriageResponse(
            results=[
                D1SceneTriageResult(
                    scene_id=req.scenes[0].scene_id,
                    d1_risk_score=0.55,
                    fused_risk_score=0.55,
                    behavior_label="routine_activity",
                    action_tags=[],
                    flags={"fire_smoke_or_explosion": 0.53},
                    caption_priority="high_risk",
                )
            ]
        ),
    )
    mgr.process_video_primary_captions("va")
    assert len(cap_calls) == 2
    row_b2 = persisted_triage[-1][0]
    assert row_b2["vlm_status"] == "needs_review"
    assert row_b2["vlm_confirmed"] is False
    assert 0.45 <= row_b2["fused_risk_score"] <= 0.68
    assert json.loads(row_b2["action_tags_json"]) == []
    assert saved_captions[-1][1].action_tags == []

    # --- Case B3: Flag-only threshold trigger (d1=0.44, max_flag=0.52 >= 0.50) -> needs_review ---
    persisted_triage.clear()
    saved_captions.clear()
    cap_calls.clear()
    monkeypatch.setattr(
        client_mod.inference_client,
        "d1_triage_scenes",
        lambda req: D1TriageResponse(
            results=[
                D1SceneTriageResult(
                    scene_id=req.scenes[0].scene_id,
                    d1_risk_score=0.44,
                    fused_risk_score=0.442,
                    behavior_label="routine_activity",
                    action_tags=[],
                    flags={"fire_smoke_or_explosion": 0.52},
                    caption_priority="high_risk",
                )
            ]
        ),
    )
    mgr.process_video_primary_captions("va")
    assert len(cap_calls) == 2
    row_b3 = persisted_triage[-1][0]
    assert row_b3["vlm_status"] == "needs_review"
    assert 0.45 <= row_b3["fused_risk_score"] <= 0.68

    # --- Case C: Resume preserves prior confirmed status on skipped existing_ids ---
    persisted_triage.clear()
    tables["scenes_v2"] = FakeTable([
        {"id": "sc_done", "video_id": "va", "t_start": 0.0, "t_end": 4.0},
        {"id": "sc_new", "video_id": "va", "t_start": 4.0, "t_end": 8.0},
    ])
    tables["video_frames_v2"] = FakeTable([
        {"id": "fd", "video_id": "va", "scene_id": "sc_done", "timestamp": 1.0, "frame_path": str(kf)},
        {"id": "fn", "video_id": "va", "scene_id": "sc_new", "timestamp": 5.0, "frame_path": str(kf)},
    ])
    tables["d1_triage_v2"] = FakeTable([
        {
            "id": "va:sc_done",
            "video_id": "va",
            "scene_id": "sc_done",
            "vlm_status": "confirmed",
            "vlm_confirmed": True,
            "vlm_reason": "Prior confirmed event.",
            "fused_risk_score": 0.88,
            "action_tags_json": '["falling_collapsed"]',
        }
    ])
    monkeypatch.setattr(
        va_mod.vlm_artifact_store,
        "metadata",
        lambda *a, **kw: {"status": "running", "build_status": "running", "pending_artifact_version": "v_res"},
    )
    monkeypatch.setattr(
        va_mod.vlm_artifact_store,
        "caption_rows",
        lambda *a, **kw: [{"id": "sc_done"}],
    )
    monkeypatch.setattr(
        client_mod.inference_client,
        "vlm_caption",
        lambda req, timeout_sec=240.0: CaptionResponse(
            summary="Assailant strike confirmed.",
            json_valid=True,
            status="generated",
            vlm_backend=req.vlm_backend,
            confirmed_anomaly=True,
            action_tags=["fighting_or_vandalism"],
            confirmation_reason="Confirmed.",
        ),
    )
    mgr.process_video_primary_captions("va", force=False)
    by_sid = {r["scene_id"]: r for r in persisted_triage[-1]}
    assert by_sid["sc_done"]["vlm_status"] == "confirmed"
    assert by_sid["sc_done"]["fused_risk_score"] == 0.88


def test_v3_fire_search_intent_and_localizer():
    from app.retrieval import anomaly_localizer as al
    from app.retrieval.search_engine import HybridMomentSearchEngine

    assert "fire_or_explosion" in al._ACTION_POSITIVE_PROMPTS
    assert "fire_smoke_or_explosion" in al._ACTION_POSITIVE_PROMPTS
    intents_th = HybridMomentSearchEngine._extract_triage_intents("ไฟไหม้หรือระเบิดในโกดัง")
    assert "fire_or_explosion" in intents_th["wanted_tags"]
    intents_en = HybridMomentSearchEngine._extract_triage_intents("arson smoke explosion")
    assert "fire_or_explosion" in intents_en["wanted_tags"]


def test_recalibrate_triage_verdicts_script(tmp_path, monkeypatch):
    from scripts.recalibrate_triage_verdicts import recalibrate_d1_triage_table
    from app.core.config import settings

    monkeypatch.setattr(settings, "D1_RISK_THRESHOLD", 0.38)
    monkeypatch.setattr(settings, "D1_NEEDS_REVIEW_THRESHOLD", 0.50)

    class _MockArrow:
        def __init__(self, rows):
            self._rows = rows

        def to_pylist(self):
            return [dict(r) for r in self._rows]

    class _MockTable:
        def __init__(self, rows):
            self.rows = rows

        def to_arrow(self):
            return _MockArrow(self.rows)

        def update(self, where=None, values=None):
            row_id = str(where).split("id = '", 1)[1].rsplit("'", 1)[0]
            for r in self.rows:
                if r["id"] == row_id:
                    r.update(values or {})

    triage_tbl = _MockTable([
        {
            "id": "v_exp:s1",
            "video_id": "v_exp",
            "scene_id": "s1",
            "d1_risk_score": 0.5482,
            "fused_risk_score": 0.2,
            "behavior_label": "routine_activity",
            "flags_json": json.dumps({"fire_smoke_or_explosion": 0.5312}),
            "kinematics_json": "{}",
            "vlm_status": "refuted",
            "vlm_confirmed": False,
            "caption_priority": "routine",
        },
        {
            "id": "v_norm:s1",
            "video_id": "v_norm",
            "scene_id": "s1",
            "d1_risk_score": 0.41,
            "fused_risk_score": 0.2,
            "behavior_label": "routine_activity",
            "flags_json": json.dumps({"object_drop_or_theft": 0.35}),
            "kinematics_json": "{}",
            "vlm_status": "refuted",
            "vlm_confirmed": False,
            "caption_priority": "routine",
        },
        {
            "id": "v_conf:s1",
            "video_id": "v_conf",
            "scene_id": "s1",
            "d1_risk_score": 0.85,
            "fused_risk_score": 0.85,
            "behavior_label": "falling_or_fighting",
            "flags_json": "{}",
            "kinematics_json": "{}",
            "vlm_status": "confirmed",
            "vlm_confirmed": True,
            "caption_priority": "high_risk",
        },
    ])
    videos_tbl = _MockTable([
        {"id": "v_exp", "filename": "UCF_Explosion_Explosion028.mp4"},
        {"id": "v_norm", "filename": "Normal_345.mp4"},
        {"id": "v_conf", "filename": "UCF_Assault.mp4"},
    ])

    dry = recalibrate_d1_triage_table(triage_tbl, videos_tbl, apply=False)
    assert dry["upgradable_count"] == 1
    assert dry["updated_count"] == 0
    assert triage_tbl.rows[0]["vlm_status"] == "refuted"

    backup_file = tmp_path / "backup.json"
    applied = recalibrate_d1_triage_table(triage_tbl, videos_tbl, apply=True, backup_path=backup_file)
    assert applied["updated_count"] == 1
    assert backup_file.exists()
    assert triage_tbl.rows[0]["vlm_status"] == "needs_review"
    assert 0.45 <= triage_tbl.rows[0]["fused_risk_score"] <= 0.68
    assert triage_tbl.rows[0]["caption_priority"] == "high_risk"
    assert triage_tbl.rows[1]["vlm_status"] == "refuted"
    assert triage_tbl.rows[2]["vlm_status"] == "confirmed"

    rerun = recalibrate_d1_triage_table(triage_tbl, videos_tbl, apply=False)
    assert rerun["upgradable_count"] == 0


def test_compute_motion_roi_box_osd_isolation_math_and_guards(tmp_path):
    from PIL import ImageDraw
    from app.pipeline.keyframe_filter import compute_motion_roi_box

    # < 2 valid frames -> None
    p0 = tmp_path / "m0.jpg"
    Image.new("RGB", (320, 240), color=(30, 30, 30)).save(p0)
    assert compute_motion_roi_box([str(p0)]) is None
    assert compute_motion_roi_box([str(p0), str(tmp_path / "missing.jpg")]) is None

    # Static frames -> None
    p1 = tmp_path / "m1.jpg"
    Image.new("RGB", (320, 240), color=(30, 30, 30)).save(p1)
    assert compute_motion_roi_box([str(p0), str(p1)]) is None

    # Blinking white OSD clock in top/bottom strip only -> masked out -> None
    osd0 = tmp_path / "osd0.jpg"
    osd1 = tmp_path / "osd1.jpg"
    im_osd0 = Image.new("RGB", (320, 240), color=(25, 25, 25))
    im_osd1 = Image.new("RGB", (320, 240), color=(25, 25, 25))
    ImageDraw.Draw(im_osd1).rectangle([200, 4, 315, 22], fill=(255, 255, 255))
    ImageDraw.Draw(im_osd1).rectangle([5, 220, 120, 236], fill=(255, 255, 255))
    im_osd0.save(osd0)
    im_osd1.save(osd1)
    assert compute_motion_roi_box([str(osd0), str(osd1)]) is None

    # Localized bottom-right corner motion (+ blinking top OSD) -> tight ROI ignoring OSD
    c0 = tmp_path / "c0.jpg"
    c1 = tmp_path / "c1.jpg"
    im_c0 = Image.new("RGB", (320, 240), color=(30, 30, 30))
    im_c1 = Image.new("RGB", (320, 240), color=(30, 30, 30))
    ImageDraw.Draw(im_c1).rectangle([200, 4, 315, 22], fill=(255, 255, 255))  # ignored OSD
    ImageDraw.Draw(im_c1).rectangle([250, 120, 300, 180], fill=(230, 230, 230))  # right-edge thief
    im_c0.save(c0)
    im_c1.save(c1)
    roi = compute_motion_roi_box([str(c0), str(c1)])
    assert roi is not None
    x1, y1, x2, y2 = roi
    assert 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0
    assert x1 > 0.45 and x2 > 0.90
    assert (x2 - x1) * (y2 - y1) < 0.72

    # Wide full-frame motion across all quadrants -> area >= 0.72 guard -> None
    w0 = tmp_path / "w0.jpg"
    w1 = tmp_path / "w1.jpg"
    Image.new("RGB", (640, 480), color=(10, 10, 10)).save(w0)
    Image.new("RGB", (640, 480), color=(240, 240, 240)).save(w1)
    assert compute_motion_roi_box([str(w0), str(w1)]) is None

    # Mismatched dimensions & corrupt file skipped safely without crash
    bad = tmp_path / "corrupt.jpg"
    bad.write_text("not-an-image", encoding="utf-8")
    c_big = tmp_path / "c_big.jpg"
    im_c1.resize((640, 480)).save(c_big)
    roi_mismatch = compute_motion_roi_box([str(c0), str(bad), str(c_big)])
    assert roi_mismatch is not None


def test_d1_service_roi_crop_validation_upscale_and_prompt_parity(tmp_path):
    from app.inference.contracts import D1SceneTriageItem, D1TriageRequest
    from inference_worker.d1_service import D1TriageService, TRIAGE_QUESTIONS

    # vehicle_driving stays clean/positive; tampering/theft prompts include parked vehicles & concealment
    assert "no person crouching" not in TRIAGE_QUESTIONS["behavior"]["criteria"]["vehicle_driving"].lower()
    assert "parked" in TRIAGE_QUESTIONS["peering_or_tampering"]["instructions"].lower()
    assert "conceal" in TRIAGE_QUESTIONS["object_drop_or_theft"]["instructions"].lower()

    fp = tmp_path / "street.jpg"
    Image.new("RGB", (320, 240), color=(60, 60, 60)).save(fp)

    # Small valid ROI (16% width -> 51px wide, 60% height -> 144px tall) upscales to width=224 preserving aspect
    crops = D1TriageService._load_separate_frames([str(fp)], max_width=448, roi_box=[0.80, 0.20, 0.96, 0.80])
    assert len(crops) == 1
    assert crops[0].width == 224
    assert crops[0].height > crops[0].width  # aspect preserved (144/51 -> 632px > 224)

    # Wide short sub-pixel-thin ROI stays non-empty and never exceeds max_width
    thin = D1TriageService._load_separate_frames([str(fp)], max_width=448, roi_box=[0.10, 0.50, 0.90, 0.5001])
    assert len(thin) == 1
    assert thin[0].width <= 448 and thin[0].height >= 1

    # Invalid / NaN / out-of-range / inverted roi_box cleanly falls back to full frame
    for bad_box in ([0.9, 0.2, 0.5, 0.8], [-0.1, 0.2, 0.5, 0.8], [float("nan"), 0.0, 1.0, 1.0], [0.2, 0.8]):
        fb = D1TriageService._load_separate_frames([str(fp)], max_width=448, roi_box=bad_box)
        assert fb[0].size == (320, 240)

    # triage_scenes forwards item.roi_box to _load_separate_frames
    seen_crop_sizes = []

    class RecordingD1Model:
        def system_one(self, ctx, questions, images):
            seen_crop_sizes.append(images[0].size)
            return {"answers": {"risk_score": {"score": 2.0}, "person_present": {"noul": 0.9}}}

    svc = D1TriageService(model=RecordingD1Model())
    svc.triage_scenes(
        D1TriageRequest(
            scenes=[D1SceneTriageItem(scene_id="s1__roi", frame_paths=[str(fp)], roi_box=[0.5, 0.25, 0.9, 0.75])]
        )
    )
    assert seen_crop_sizes == [(224, 210)]


def test_run_d1_triage_stage_pass_b_gating_alignment_and_unload(monkeypatch, tmp_path):
    from PIL import ImageDraw
    from app.inference import client as client_mod
    from app.pipeline import ingestion_manager as im_mod

    def make_pair(name, draw_corner=True, t_offset=0.0):
        frames = []
        for i in range(6):
            p = tmp_path / f"{name}_{i}.jpg"
            im = Image.new("RGB", (320, 240), color=(30, 30, 30))
            if draw_corner and i in (2, 3):
                ImageDraw.Draw(im).rectangle([250, 130, 300, 190], fill=(240, 240, 240))
            im.save(p)
            frames.append({"id": f"{name}_{i}", "timestamp": round(t_offset + i * 1.8, 2), "frame_path": str(p), "transition_energy": 0.05})
        return frames

    scenes = [
        {"id": "sc_high", "t_start": 0.0, "t_end": 5.0},       # Pass A >= 0.38 -> skip Pass B
        {"id": "sc_calm", "t_start": 6.0, "t_end": 11.0},      # Pass A < 0.15 -> skip Pass B
        {"id": "sc_nopers", "t_start": 12.0, "t_end": 17.0},   # person_prob < 0.45 -> skip Pass B
        {"id": "sc_subwin", "t_start": 18.0, "t_end": 38.0},   # > 18s with subwindow winning Pass A -> Pass B aligns
    ]
    frames_by_scene = {
        "sc_high": make_pair("h", True, t_offset=0.0),
        "sc_calm": make_pair("c", True, t_offset=6.0),
        "sc_nopers": make_pair("n", True, t_offset=12.0),
        "sc_subwin": make_pair("sw", True, t_offset=18.0),
    }

    batch_calls = []
    unload_calls = []

    def fake_d1_triage(req):
        batch_calls.append([(it.scene_id, it.roi_box, req.release_after) for it in req.scenes])
        results = []
        for it in req.scenes:
            if it.scene_id == "sc_high":
                res = D1SceneTriageResult(scene_id=it.scene_id, d1_risk_score=0.65, fused_risk_score=0.65, person_prob=0.95)
            elif it.scene_id == "sc_calm":
                res = D1SceneTriageResult(scene_id=it.scene_id, d1_risk_score=0.08, fused_risk_score=0.08, person_prob=0.95)
            elif it.scene_id == "sc_nopers":
                res = D1SceneTriageResult(scene_id=it.scene_id, d1_risk_score=0.25, fused_risk_score=0.25, person_prob=0.20)
            elif it.scene_id == "sc_subwin__win_0":
                res = D1SceneTriageResult(scene_id=it.scene_id, d1_risk_score=0.27, fused_risk_score=0.27, person_prob=0.92)
            elif it.scene_id == "sc_subwin__roi":
                res = D1SceneTriageResult(
                    scene_id=it.scene_id,
                    d1_risk_score=0.45,
                    fused_risk_score=0.46,
                    person_prob=0.95,
                    flags={"peering_or_tampering": 0.54},
                    action_tags=["peering_or_tampering"],
                    caption_priority="high_risk",
                )
            else:
                res = D1SceneTriageResult(scene_id=it.scene_id, d1_risk_score=0.18, fused_risk_score=0.18, person_prob=0.90)
            results.append(res)
        return D1TriageResponse(results=results)

    monkeypatch.setattr(settings, "D1_RISK_THRESHOLD", 0.38)
    monkeypatch.setattr(client_mod.inference_client, "d1_triage_scenes", fake_d1_triage)
    monkeypatch.setattr(client_mod.inference_client, "d1_unload", lambda: unload_calls.append(1))
    monkeypatch.setattr(ProgressiveIngestionManager, "_persist_d1_triage_v2", lambda self, vid, rows: None)

    mgr = ProgressiveIngestionManager()
    out = mgr._run_d1_triage_stage(
        "vid_roi",
        scenes,
        lambda sid: ([r["frame_path"] for r in frames_by_scene[sid]], [r["timestamp"] for r in frames_by_scene[sid]]),
        kinematics_by_scene={"sc_subwin": {"summary": {"tracked_actors": 1.0}, "events": []}},
        frames_by_scene=frames_by_scene,
    )

    # Pass A must send release_after=False; Pass B runs ONLY on sc_subwin__roi with release_after=True
    assert len(batch_calls) == 2
    assert all(rel is False for _, _, rel in batch_calls[0])
    assert len(batch_calls[1]) == 1
    roi_sid, roi_box, roi_rel = batch_calls[1][0]
    assert roi_sid == "sc_subwin__roi"
    assert roi_box is not None
    assert roi_rel is True
    assert len(unload_calls) == 1

    # Winner adopted while preserving Pass A's winning sub-window in _d1_focus_windows
    assert out["sc_subwin"].fused_risk_score == pytest.approx(0.46)
    assert "sc_subwin" in mgr._d1_focus_windows["vid_roi"]

    # When 0 Pass B candidates produce a non-None ROI (static frames), d1_unload() still executes
    unload_calls.clear()
    static_frames = {"sc_subwin": make_pair("st", False)}
    mgr._run_d1_triage_stage(
        "vid_static",
        [{"id": "sc_subwin", "t_start": 0.0, "t_end": 5.0}],
        lambda sid: ([r["frame_path"] for r in static_frames[sid]], [0.0, 1.0, 2.0, 3.0]),
        frames_by_scene=static_frames,
    )
    assert len(unload_calls) == 1


def test_pass2_dense_labels_do_not_inject_before_scene_note(monkeypatch, tmp_path):
    from app.inference import client as client_mod
    from app.pipeline import ingestion_manager as im_mod
    from app.retrieval import vlm_artifacts as va_mod

    fp = tmp_path / "f0.jpg"
    Image.new("RGB", (320, 240), color=(40, 40, 40)).save(fp)
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"stub")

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
            return None

    tables = {
        "scenes_v2": FakeTable([{"id": "sc1", "video_id": "v_p2", "t_start": 0.0, "t_end": 10.0, "kinematics_json": "{}"}]),
        "video_frames_v2": FakeTable([
            {"id": "f0", "video_id": "v_p2", "scene_id": "sc1", "timestamp": 0.0, "frame_path": str(fp)},
            {"id": "f1", "video_id": "v_p2", "scene_id": "sc1", "timestamp": 5.0, "frame_path": str(fp)},
        ]),
        "d1_triage_v2": FakeTable([]),
        "d1_triage_v1": FakeTable([]),
        "videos": FakeTable([{"id": "v_p2", "filepath": str(video_file)}]),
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
        lambda req: D1TriageResponse(results=[
            D1SceneTriageResult(
                scene_id=req.scenes[0].scene_id,
                d1_risk_score=0.55,
                fused_risk_score=0.55,
                person_prob=0.95,
                flags={"peering_or_tampering": 0.55},
                action_tags=["peering_or_tampering"],
                caption_priority="high_risk",
            )
        ]),
    )
    # Mock cv2.VideoCapture so Pass-2 decodes dense frames without needing real MP4 encoding
    import cv2

    class FakeCap:
        def isOpened(self):
            return True

        def get(self, prop):
            return 30.0 if prop == cv2.CAP_PROP_FPS else 300.0

        def set(self, prop, val):
            return True

        def read(self):
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self):
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda p: FakeCap())
    monkeypatch.setattr(cv2, "imwrite", lambda p, frame, params=None: Image.new("RGB", (320, 240)).save(p) or True)

    prompts_seen = []

    def fake_vlm_caption(req, timeout_sec=240.0):
        prompts_seen.append((list(req.frame_labels), req.prompt))
        confirmed = len(prompts_seen) == 2
        return CaptionResponse(
            summary="Person crouches beside parked scooter.",
            json_valid=True,
            status="generated",
            vlm_backend=req.vlm_backend,
            confirmed_anomaly=confirmed,
            action_tags=["peering_or_tampering"] if confirmed else [],
            confirmation_reason="Confirmed" if confirmed else "Unclear",
        )

    monkeypatch.setattr(client_mod.inference_client, "vlm_caption", fake_vlm_caption)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "caption_rows", lambda *a, **kw: [])
    monkeypatch.setattr(va_mod.vlm_artifact_store, "set_metadata", lambda *a, **kw: None)
    monkeypatch.setattr(va_mod.vlm_artifact_store, "save_caption", lambda *a, **kw: None)

    ProgressiveIngestionManager().process_video_primary_captions("v_p2")
    assert len(prompts_seen) == 2
    pass2_labels, pass2_prompt = prompts_seen[1]
    assert all(lbl.startswith("Dense frame") for lbl in pass2_labels)
    assert "Frames labeled 'Before scene'" not in pass2_prompt
    assert "parked motorcycle" in pass2_prompt

