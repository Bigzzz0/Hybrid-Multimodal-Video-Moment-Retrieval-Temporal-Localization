# Design Spec: Anomaly Detection Accuracy Upgrade (`anomaly_accuracy_v2`)

**Status:** Refined After Goldfish Review (`egm-zoom-out`, `egm-design`, `egm-implementation-readiness`)  
**Date:** 2026-12-03  
**Scope:** Activity-gated `d1-3B` sub-window triage & 5 orthogonal flags, calibrated risk escalation, 672px-resized 8-frame `Qwen3-VL-8B` confirmation with safe chronological pre-context, `altercation_proximity_burst` + `bag_min_conf=0.28` kinematics, and clean 5-flag UI support.

---

## 1. Empirical Root Causes (Verified on 11 Test Clips)

1. **Short Bursts Missed by Sparse Whole-Scene Sampling (`UCF_Assault020`, `CAVIAR_Fight_RunAway1`, `UCF_Shoplifting017`):**
   - `_run_d1_triage_stage` takes `paths[:4]` over up to 30s scenes (`5–7s` gaps). When `triggerRebuild(8, true)` runs, `choose_frames` returns 8 frames and `_run_d1_triage_stage` slices `[:4]`, silently dropping the second half (`50%..100%`) of the scene.
   - `compute_pixel_motion` (`ingestion_manager.py:364-367`) runs across adjacent scenes continuously, spiking `transition_energy = 1.0` on hard scene cuts.
2. **Bag Drop Misses (`CAVIAR_LeftBag`):**
   - Scene `34.1–41.7s` scored `bending_picking_up` + `object_drop_or_theft=0.469`, but `0.75 * 0.469 = 0.352 < 0.38`, skipping Qwen3-VL confirmation.
   - Scenes `51.1–58.1s` had `object_drop_or_theft=0.818`, but Qwen3-VL received only 4 isolated frames inside that trailing scene without earlier owner-departure context, causing false refutation.
   - `bag_min_conf=0.40` (duplicated in `kinematics.py:35` and `yolo_service.py:169`) missed `~20px` bags in `384x288` CCTV.
3. **Missing Altercation & Weapon Detection (`7/11` clips had `kin=[]`):**
   - `kinematics.py` lacks an altercation detector, `d1-3B` merges falling+fighting, and VLM/d1 prompts hardcode `"university hallway"`.
4. **Qwen `ctx_size=6144` & `llama-server` 60s Timeout Hazard:**
   - `vlm_service.py:348-353` sends raw unresized 720p/1080p JPEGs (`900–2,025` tokens/frame) with a hardcoded `timeout=60.0` (`line 361`), risking `ctx_size=6144` overflow if raised to 8 frames without resizing.

---

## 2. Architecture & Exact Changes (With Goldfish Fixes Applied)

### A. Stage 1 Kinematics & Unified Bag Confidence (`kinematics.py`, `yolo_service.py`)
1. Set `KinematicsConfig.bag_min_conf = 0.28` (transition-gated by `appeared_after_start or was_accompanied` + `5s` unattended dwell).
2. In `yolo_service.py:169`, replace hardcoded `0.40` with `self.kinematics_cfg.bag_min_conf` so `track_event` keyframes capture low-conf bags consistently.
3. Add **`altercation_proximity_burst`** in `kinematics.py:analyze_tracks`:
   - Pair person tracks `(tid_a, tid_b)` (`tid_a < tid_b`), matching observations within `abs(t_a - t_b) <= 0.15s`.
   - Frame qualifies as close conflict candidate when `h_scale = max(16.0, 0.5 * (a.h + b.h))`, `dist_bh = hypot(a.cx - b.cx, a.cy - b.cy) / h_scale <= 1.05`, tracking `box_iou(a, b)` and `dist_bh` series.
   - Group close segments (gap `<= 0.5s`) requiring **all 3 conditions**:
     1. `len(segment) >= 5` AND `duration >= 1.25s`
     2. `max(box_iou) >= 0.08`
     3. Dynamic oscillation / conflict: `dist_reversals >= 2` (sign changes in `delta(dist_bh)` ignoring `< 0.04` jitter) AND `peak_rel_speed_bh_sec >= 1.0` — **excluding monotonic constant-velocity walk-bys and static side-by-side chatting**.
   - Emit `YoloKinematicEvent(tag="fighting_or_vandalism", track_id=tid_a, confidence=round(min(0.95, 0.65 + 0.06 * dist_reversals + 0.15 * max_iou), 3), metrics={"max_iou": ..., "reversals": ..., "peak_rel_speed": ...})`.
4. Leave `YOLO_MODEL_PATH` defaulting cleanly to `yolo26n.pt` (configurable via env var `YOLO_MODEL_PATH`, no speculative download).

### B. Stage 3 `d1-3B` 5-Flag Triage, Calibrated Escalation & Activity-Gated Sub-Windows
1. **`d1_service.py` Question Set & Prompt Alignment:**
   - Generalize `risk_score` instruction ("surveillance sequence") and batch context (`"camera": "cctv_surveillance"`).
   - Add 2 `noul` flags into `TRIAGE_QUESTIONS` and `ORTHOGONAL_FLAG_KEYS`:
     - `physical_altercation`: `"Is anyone hitting, pushing, grabbing, wrestling, knocking someone down, or violently damaging property?"`
     - `weapon_or_threatening`: `"Is anyone holding a weapon, knife, firearm, stick, or menacingly pointing at or cornering another person?"`
   - `ORTHOGONAL_FLAG_KEYS = ("peering_or_tampering", "object_drop_or_theft", "evasive_behavior", "physical_altercation", "weapon_or_threatening")`.
2. **Calibrated Escalation & Corroborated Floor (`_build_result` & `_compute_gated_kinematic_floor`):**
   - `fighting_or_vandalism` in `_compute_gated_kinematic_floor`: requires `corroborated` (`d1_risk >= 0.25` or `flags.get("physical_altercation", 0) >= 0.35` or `max_flag >= 0.40`) or ultra-high `conf >= 0.88` -> `floor = max(floor, 0.55)`.
   - Raise flag weight from `0.75 * max_flag` to `0.85 * max_flag` (catches `0.469 * 0.85 = 0.399 >= 0.38` on `CAVIAR_LeftBag` without letting weak noise pass).
   - Add `non_routine_floor = max(threshold, 0.40)` **only** when `behavior not in ROUTINE_BEHAVIORS` **and** (`norm_risk >= 0.28` or `max_flag >= 0.42`).
   - `fused_risk = round(float(min(1.0, max(norm_risk, 0.85 * max_flag, kin_floor, non_routine_floor))), 4)`.
3. **Intra-Scene `transition_energy` Fix & Activity-Gated Sub-Windows (`ingestion_manager.py`):**
   - Reset `compute_pixel_motion` (`0.0`) whenever `all_sampled_meta[idx]["scene_id"] != all_sampled_meta[idx - 1]["scene_id"]` so scene cuts never trigger false motion peaks.
   - Update `_run_d1_triage_stage(..., frames_by_scene: Optional[Dict[str, list[dict]]] = None)` (backward compatible):
     - Always extract `target_count=4` evenly spaced frames per scene directly from `frames_by_scene[sid]` (or `choose_frames_fn(sid)` fallback), fixing the `paths[:4]` half-scene truncation bug.
     - **Activity Gate:** Only expand a scene into overlapping sub-windows (max `3` windows across `[t_start, t_end]`, stride = `(dur - 6.0) / 2.0`, picking `4` motion/uniform frames inside each window) when `duration > 7.0`, `len(scene_frames) >= 6`, AND `(len(scene_kin_events) > 0 or scene_telemetry.get("tracked_actors", 0) > 0 or max_intra_motion >= 0.15)`.
     - Filter `kinematic_events` per sub-window (`ev["t_end"] >= w_start and ev["t_start"] <= w_end`).
     - Send HTTP worker batches of `batch_size = 6` (`timeout_sec = 240.0` via `d1_triage_scenes`) to prevent 120s timeouts on long CCTV files.
     - Track `sub_to_parent` mapping; select the highest `fused_risk_score` sub-window as winner for (`d1_risk_score`, `fused_risk_score`, `behavior_label`, `flags`, `person_prob`, `vehicle_prob`, `primary_color`), union `action_tags` only from sub-windows with `fused_risk_score >= threshold`, and keep `focus_window_by_scene[sid] = [w_start, w_end]` **strictly in-memory** for Stage 4 frame selection (zero `kinematics_json` or `video.py` changes).

### C. Stage 4 `Qwen3-VL-8B` Resize, Timeout, 8-Frame Framing & Cross-Scene Context (`vlm_service.py`, `ingestion_manager.py`)
1. **Image Downscaling & Timeout Guard (`vlm_service.py`):**
   - In `_generate_frames()` (`llama_cpp` branch), load & downscale frames exceeding `672px` max edge (`Image.thumbnail((672, 672))`, JPEG quality `85` in `BytesIO`) before base64 encoding (~350 tokens/frame -> 8 frames = ~3,000 tokens `< ctx_size 6144`).
   - Replace hardcoded `timeout=60.0` with `settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC` (`120.0`).
   - Pass explicit `frame_labels = [f"Frame {i} (t={ts:.2f}s):" ...]` when `caption()` has matching `timestamps` and `expect_confirmation=True`.
2. **Dynamic Frame Budget & Priority 2 Selection (`ingestion_manager.py`):**
   - Keep `effective_frame_limit = 4` (`CAPTION_MAX_FRAMES_PER_SCENE`) on routine calls; pass `confirm_limit = 8` explicitly only when `is_high_risk_triage=True` (caps total frames `<= 8` even after prepending prior-scene frames).
   - Enhance `choose_frames(scene_id, target_count=...)` Priority 2 (when `kin_events` empty):
     1. Seed slots with `focus_window_by_scene.get(sid)` boundary/mid frames (when present) and scene start/mid/end.
     2. Fill remaining slots by sorting intra-scene frames on `transition_energy` descending with `>= 0.8s` spacing.
     3. Backfill uniformly if `transition_energy` is absent/zero.
3. **Chronological Pre-Context for Bag Drop / Theft:**
   - Capture `chrono_scenes = sorted(scenes, key=t_start)` *before* descending-risk sorting (`line 1111`), mapping each `sid` to up to 2 immediately prior scenes within `25.0s` (`t_end >= curr.t_start - 25.0`).
   - When `is_high_risk_triage` and (`triage.flags.get("object_drop_or_theft", 0) >= 0.42` or `"unattended_bag_drop"` in `suspected_tags`): pick at most `2` prior keyframes strictly `< curr.t_start` (preferring prior peak/tail frames), reserve remaining slots (`<= 8 - len(pre)`) for current-scene frames, and ensure strictly ascending `timestamps`.
4. **Generalized Surveillance Confirmation Prompt (`ingestion_manager.py` & `vlm_service.py`):**
   - Broaden confirmation prompt beyond `"university hallway"` to general *"CCTV/surveillance anomaly or suspicious behavior"* including `physical_altercation` and `weapon_or_threatening`, instructing Qwen to judge `confirmed_anomaly` across the sequence while grounding `summary` strictly on current-scene actions.

### D. Retrieval Intents, Localizer Prompts & `/events` 5-Flag UI
1. Add `"physical_altercation"` and `"weapon_or_threatening"` prompts/keywords to `anomaly_localizer.py` and `search_engine.py`, and `"fighting_or_vandalism": 5` to `kin_severity` in `ingestion_manager.py:982`.
2. Add bilingual TH/EN metadata for `physical_altercation` and `weapon_or_threatening` in `frontend/src/lib/hallwayLabels.ts` (`HALLWAY_ACTION_LABELS`, `FILTERABLE_ANOMALY_TAGS`, `ORTHOGONAL_FLAG_KEYS`).
3. In `frontend/src/components/anomaly/AnomalyEvidenceCard.tsx`, render the 3 baseline orthogonal flags always (default `0`), plus `physical_altercation` / `weapon_or_threatening` whenever present on `alert.flags` (skipping redundant header debug pills and missing legacy `0%` bars).
