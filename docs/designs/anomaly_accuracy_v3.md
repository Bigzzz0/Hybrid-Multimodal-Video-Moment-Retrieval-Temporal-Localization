# Design Spec: Anomaly Accuracy v3 (`anomaly_accuracy_v3`)

## 1. Problem & Empirical Motivation
In our 16-clip unseen held-out benchmark ([`scratch/eval_v2_results.json`](../../scratch/eval_v2_results.json): 14 anomalies across 13 distinct categories + 2 normal controls):
- **Stage 3 (`d1-3B` 5-flag + sub-windows + kinematics)** achieved **85.7% Recall (12/14)**, **100.0% Precision**, **0.0% FPR (0/2)**.
- **Stage 4 (`Qwen3-VL-8B` confirmation)** dropped Recall to **42.9% (6/14)** while keeping **100.0% Precision** and **0.0% FPR**:
  1. **Sparse 4-frame / SSIM starvation & Pass-1 dilution:** 1-scene clips (`UCF_Assault010`, `UCF_Robbery048`, `UCF_Arson022`, `UCF_Shoplifting049`, `CAVIAR_Fight_Chase`) often have only 4–7 SSIM-filtered keyframes, or share the 8-frame budget with `Before scene` frames. Sparse frames miss 1–2s events (concealment, weapon swing, ignition).
  2. **Hard VLM veto crushes strong Stage 3 signals (`min(triage_risk, 0.20)`):** Even when `d1 >= 0.70` or `max_flag >= 0.65` (`Assault010 = 0.840`, `Robbery048 = 0.771`), `confirmed_anomaly=false` resets `fused_risk_score <= 0.20` and hides it as `"refuted"`.
  3. **Generic verification prompt:** One generic prompt fails to focus Qwen on category-specific threat, theft/concealment, or fire/smoke cues.
  4. **Hazard blind spot (`UCF_Explosion028` at `0.250`):** `d1-3B` has no `fire_smoke_or_explosion` flag and `risk_score` criteria do not mention fire/smoke/explosion.

> [!NOTE]
> **Goldfish YAGNI & Safety Simplifications Applied:**
> - **Dropped** CPU Stage-1 `fire_smoke_flash` heuristic (avoiding `p5–p95` `transition_energy` trap, `kinematics.json` write-order hazard, and headlight/auto-exposure false positives).
> - **Dropped** Stage-3b SigLIP2 borderline contrast boost (`0.22–0.38` overlaps both normal controls `UCF_Normal_Videos_345` `0.3209` and `881` `0.2293`, and would thrash `SigLIP2 <-> Qwen8B` VRAM right before Qwen loads).
> - **Replaced** naive `choose_frames` Pass-2 (which would repeat the exact same deterministic frames at `temperature=0` when `/events` passes `max_frames=8`) with **raw-video dense Pass-2 sampling (`cv2`)**, bounded to at most 4 disagreed scenes/video.

## 2. Goals & Guardrails
- **Target:** Raise Stage 4 actionable recall (`confirmed` + `needs_review`) from **42.9% -> >= 75%** on the 16-clip benchmark while maintaining **0.0% FPR** on all normal controls (`normal_scene_3_*`, `UCF_Normal_Videos_*`).
- **Preserve Phase A Retrieval:** Keep `scratch/autoresearch_cascade/verify_production_engine.py` at **92.86% R@1@IoU=0.5**, zero LanceDB schema changes, and keep legacy Gemma2 `NormalityPanel.tsx` untouched.
- **Bounded Context & Timeouts:** Keep total Qwen frames `<= 8` at `<= 672px` JPEG (`VLM_LLAMA_CTX_SIZE=6144`), and avoid `3x` retry loops on `httpx.TimeoutException`.

---

## 3. Architecture & Changes

### A. Stage 3 `d1-3B` 6th Flag & Telemetry Key Fix (`d1_service.py`, `ingestion_manager.py`)
1. **`backend/inference_worker/d1_service.py`:**
   - Add `"fire_smoke_or_explosion"` as 6th `noul` flag in `ORTHOGONAL_FLAG_KEYS` and `TRIAGE_QUESTIONS`:
     ```python
     "fire_smoke_or_explosion": {
         "type": "noul",
         "instructions": "Is there visible fire, flames, dense smoke, an explosion flash, sparks, or burning property or vehicles?",
     }
     ```
   - Update `risk_score` criteria level `4` to mention `"fire, smoke, explosion, arson"`.
   - Map `"fire_smoke_or_explosion"` in `canonical_map` to `"fire_or_explosion"`.
2. **`backend/app/pipeline/ingestion_manager.py`:**
   - Fix `_run_d1_triage_stage` telemetry lookup to read `telemetry.get("tracked_actors", 0.0)` (matching `_summarize_scene_kinematics` key `"tracked_actors"` instead of non-existent `"tracked_persons"`/`"tracked_vehicles"`).

### B. Stage 4 Adaptive Pass-1, Targeted Checklists & Raw-Video Dense Pass-2 (`ingestion_manager.py`, `vlm_service.py`)
1. **Adaptive Pass-1 Frame Budget & Prompt Parity (`ingestion_manager.py:caption_with_backend` & loop):**
   - If `is_high_risk_triage` and (`triage_risk >= 0.50` or `max_triage_flag >= 0.55`): use `limit = max(effective_frame_limit, 6)` when choosing scene frames, and skip prepending `Before scene` pre-frames on single-scene or long scenes (`len(scenes) == 1` or `duration >= 6.0s`) so the full token budget stays focused on the current scene.
   - Add independent `if` targeted guidance blocks in `caption_with_backend` (balanced, distinguishing real threats/theft/fire from routine mopping, shopping, or carrying):
     - Violence/Threat (`physical_altercation`, `weapon_or_threatening`, `fighting_or_vandalism`, `altercation_proximity_burst`, `falling_or_fighting`)
     - Theft/Bag Drop/Tampering (`object_drop_or_theft`, `unattended_bag_drop`, `peering_or_tampering`)
     - Fire/Smoke/Explosion (`fire_or_explosion`, `fire_smoke_or_explosion`)
   - Add `"fire_or_explosion"` to the allowed `action_tags` list in `caption_with_backend` and `vlm_service.py:503`, map `{"fire", "flames", "smoke", "explosion", "arson", "fire_smoke_or_explosion"} -> "fire_or_explosion"` in `vlm_canonical`, and strip `ROUTINE_BEHAVIORS` from `merged_tags`.
2. **Raw-Video Dense Pass-2 on High-Risk Disagreement (`ingestion_manager.py`):**
   - Bounded by `MAX_PASS2_SCENES_PER_VIDEO = 4` (triggered ONLY when `is_high_risk_triage == True`, Pass-1 `confirmed_anomaly is False`, `triage_risk >= 0.50 or max_triage_flag >= 0.55`, AND raw `video_path` exists on disk).
   - Sample up to **8 uniform dense frames directly from the raw video via `cv2.VideoCapture`** over `[w_start, w_end]` (using expanded `[max(t0, peak_t - 3.5), min(t1, peak_t + 3.5)]`, or full `[t0, t1]` if `duration <= 25.0s`) written to a temporary directory under `KEYFRAMES_DIR` and deleted cleanly in `finally:`.
   - Call `caption_with_backend` ONCE (`max_frames=8`, `max_new_tokens=384` clamp, `frame_labels=[f"Dense frame ({ts:.1f}s):" ...]`) inside `try/except`.
   - On Pass-2 `confirmed_anomaly is True`, adopt Pass-2 `response` and `timestamps` **before** calling `vlm_artifact_store.save_caption`. On Pass-2 failure/invalid JSON, preserve Pass-1 `response`.
3. **Timeout Cascade Guard (`backend/inference_worker/vlm_service.py`):**
   - Do **not** retry `httpx.TimeoutException` 3× inside `_generate_frames`; only retry transient connection errors or HTTP 5xx responses, preventing `360s > 240s` cascading client timeouts.

### C. `"needs_review"` Disagreement Calibration, Resume Safety & Localizer/Search Parity
1. **Soft Disagreement Verdict (`ingestion_manager.py`):**
   - If final `confirmed is False` (after Pass-1 / optional Pass-2):
     - Let `max_triage_flag = max((getattr(triage, "flags", None) or {}).values(), default=0.0)`.
     - If `triage_risk >= 0.70` or `max_triage_flag >= 0.65`:
       - Set `"vlm_status": "needs_review"`, `"vlm_confirmed": False`, `"fused_risk_score": round(max(0.45, min(0.68, triage_risk * 0.75)), 4)`, and keep canonical non-routine `merged_tags`.
     - Else: set `"vlm_status": "refuted"`, `"fused_risk_score": min(triage_risk, 0.20)`.
   - **Resume Safety (`force=False`):** Before `_persist_d1_triage_v2` replaces rows for `video_id`, hydrate prior `vlm_triage_updates` from existing `d1_triage_v2` rows for skipped `existing_ids` so interrupted resumes never wipe confirmed/refuted verdicts back to `unverified`.
   - Avoid persisting `d1`-only `suspected_tags` into `vlm_caption_artifacts_v1` `structured_json` when `confirmed_anomaly is False` (keeps Phase A lexical/object index clean).
2. **Search & Localizer (`search_engine.py`, `anomaly_localizer.py`):**
   - Do NOT add a duplicate `0.75x` penalty in `search_engine.py` (`fused_risk_score` is already scaled for `needs_review`).
   - Add Thai/English fire/smoke/explosion/arson phrases (`ไฟไหม้`, `ควัน`, `ระเบิด`, `วางเพลิง`, `fire`, `explosion`, `arson`, `smoke`, `flames`) to `search_engine._extract_triage_intents` mapped to `"fire_or_explosion"`, `"fire_smoke_or_explosion"`.
   - Add `"fire_or_explosion"` and `"fire_smoke_or_explosion"` to `_ACTION_POSITIVE_PROMPTS` in `anomaly_localizer.py`.

### D. Frontend `"needs_review"` & 6th Flag Support
- **`frontend/src/lib/types.ts`:** Update `TriageAlertItem["vlm_status"]` union with `"needs_review"`.
- **`frontend/src/lib/hallwayLabels.ts`:**
  - Add `"fire_or_explosion"` and `"fire_smoke_or_explosion"` to `HALLWAY_ACTION_LABELS` + `"fire_or_explosion"` to `FILTERABLE_ANOMALY_TAGS` + `"fire_smoke_or_explosion"` to `ORTHOGONAL_FLAG_KEYS` (still shown only when present in `alert.flags`).
  - Add `needsReviewVlm` to `TriageSummary` and `computeTriageSummary`.
- **`frontend/src/components/anomaly/AnomalyAlertsSidebar.tsx` & `AnomalyEvidenceCard.tsx`:**
  - Add explicit amber badge for `alert.vlm_status === "needs_review"` (`"รอตรวจสอบ (d1 สูง / VLM ปฏิเสธ)"` / `"Needs Review (d1 High)"`).
  - In `AnomalyEvidenceCard.tsx`, when `vlm_status === "needs_review"`, label Qwen's refutation reason clearly as `"VLM ปฏิเสธ แต่ d1-3B ตรวจพบสัญญาณเสี่ยงสูง:"` so operators verify the alert rather than discarding it immediately.
- **`frontend/src/app/events/page.tsx`:**
  - Surface `+X รอตรวจสอบ` (`summary.needsReviewVlm`) cleanly inside the existing VLM Confirmed KPI card (keeping the 4-card strip layout unchanged) and ensure `onlyHighRisk` keeps `needs_review` visible (only `refuted` is hidden by default).
