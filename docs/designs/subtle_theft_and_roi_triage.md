# Design Spec: Subtle Theft & Motion-ROI Triage Calibration (`subtle_theft_and_roi_triage`)

## 1. Problem & Empirical Motivation

Across the project's held-out evaluation clips, Stage-3 pre-triage (`LiquidAI/d1-3B` + YOLO kinematics) reaches **92.9% Recall (13/14)** and **0.0% FPR (0/2)** on the 16-clip benchmark (`scratch/eval_v3_results.json`), missing **only `UCF_Stealing_Stealing036_x264_clip0.mp4`** (`d1 = 0.2663`, `fused = 0.2663`), and also under-scoring an extended theft clip already indexed in LanceDB (`UCF_Stealing095.mp4` at `d1 = 0.2023`) and subtle shoplifting (`UCF_Shoplifting017.mp4` at `d1 = 0.3248`).

Inspecting keyframes and YOLO detections in LanceDB reveals two Stage-3 root causes:
1. **Wide-FOV Spatial Dilution on `d1-3B` (`448px` Resize):**
   In `UCF_Stealing_Stealing036_x264_clip0.mp4` (`11.0s`, `320×240`), a thief wearing a backpack crouches beside a parked scooter on the far right (`4.00s–5.60s`, `< 2%` of frame area) while an accomplice waits on a motorcycle in center frame before riding away (`8.00s–11.00s`). At full-frame view, `d1-3B` predicts `behavior="vehicle_driving"`, `risk_score=0.2561`, and `peering_or_tampering=0.0293`. YOLO loses the crouched person track under backpack occlusion (`kinematics.json` `events=[]`).
2. **Question Framing Blind Spots in `TRIAGE_QUESTIONS` (`backend/inference_worker/d1_service.py`):**
   `risk_score` criterion `3`, `peering_or_tampering`, and `object_drop_or_theft` omit crouched parked-vehicle/motorcycle tampering and stealthy merchandise pocketing/concealment inside clothing or bags.

### Ablation & Normal-Control Validation (Goldfish-Verified Protocol)
Tested **separately** as `Baseline` vs. `Q2-only (Pass A)` vs. `Q2 + Motion-ROI (Pass B)` across missed clips, normal controls, and `Ghibli` top scenes:

| Clip | Baseline (`d1`) | `Q2` Only (`Pass A`) | `Q2 + Motion-ROI` (`Pass B`) | Result / Guard |
|---|---:|---:|---:|---|
| `UCF_Stealing_Stealing036_x264_clip0.mp4` (Anomaly) | `0.2663` | `0.2735` (miss) | **`0.4570`** (`[0.27,0.08,0.98,0.83]`) | Proves Motion-ROI required; **Caught** |
| `UCF_Stealing095.mp4` (Anomaly) | `0.2023` | **`0.4779`** | — (`roi=None`, already `>= 0.38`) | **Caught** from `Q2` alone |
| `UCF_Shoplifting017.mp4` (`8.7–15.2s`, Anomaly) | `0.3248` | `0.3721` | **`0.3867`** | **Caught** (`>= 0.38`) |
| `UCF_Normal_Videos_345_x264.mp4` (Normal) | `0.3209` | `0.3209` | `0.2286` | **0% FP** (`< 0.38`) |
| `UCF_Normal_Videos_881_x264.mp4` (Normal) | `0.2298` | `0.2242` | `0.2397` | **0% FP** (`< 0.38`) |
| `normal_scene_3_scenario_2/3/4.mp4` (Normal) | `0.045–0.218` | `0.079–0.175` | `0.169–0.195` | **0% FP** (`< 0.38`) |
| `Ghibli ... 810.3–831.0s` (top 5 vlog scenes) | `0.05–0.325` | `0.226–0.461` | `0.166` (1 qualifying `< 0.38`) | Top `0.461` stays `< 0.50` `D1_NEEDS_REVIEW_THRESHOLD`; Pass-1 VLM refutes |

> [!NOTE]
> **Goldfish Architectural Fixes Applied:**
> 1. **`Q2` ablation proved Motion-ROI is required:** `Q2` alone kept `Stealing036` at `0.2735`, while `Pass B Motion-ROI` raised it to `0.4570`.
> 2. **Keep `vehicle_driving` choice positive/clean (`egm-zoom-out`, `egm-design`):** Do not add negative exclusions onto `"vehicle_driving"`.
> 3. **Drop Pass-2 `4+4` ROI interleaving & `self._d1_roi_boxes` (`egm-zoom-out`, `egm-design`, `egm-implementation-readiness`):** Halving Pass-2 full frames from `8` to `4` widens temporal gaps to `3.67s` (risking skipping `Stealing036`'s `1.6s` crouch) and corrupts monotonic `sampled_timestamps` in `vlm_caption_artifacts_v1`. Keep Pass-2 at `8` dense full frames with expanded `_build_targeted_guidance` and fix the latent `Before scene` `frame_labels` bug at `ingestion_manager.py:1327`.
> 4. **Zero-waste Pass A/B lifecycle & aligned sub-window frames:** Reuse `_run_d1_triage_stage`'s existing outer `try/finally: d1_unload()`, drop the broken per-video-normalized `max_intra_motion >= 0.15` AND-gate, align Pass B frames with any winning Pass A sub-window (`focus_windows[sid]`), and filter `None` crops *before* setting `release_after=True` on Pass B.
> 5. **Scale-invariant ROI math:** Put `compute_motion_roi_box()` in `backend/app/pipeline/keyframe_filter.py` at fixed `max_side=320`, zero-mask OSD clock strips (`0.0x`), use normalized active fraction `>= 0.001` (min `20`), and fix `1.3x` margin expansion (`half = max(0.225, 0.65 * span)`).

---

## 2. Goals & Non-Goals

- **Goals:**
  1. Raise 16-clip Stage-3 escalation recall from **92.9% (13/14) → 100.0% (14/14)** while maintaining **0.0% FPR** across all normal controls (`UCF_Normal_Videos_345/881`, `normal_scene_3_scenario_2/3/4`).
  2. Catch extended subtle theft clips (`UCF_Stealing095.mp4`, `UCF_Shoplifting017.mp4`) without extra temp-file I/O, new LanceDB schemas, or UI changes.
  3. Keep Stage-4 targeted verification aware of parked-vehicle tampering and subtle merchandise concealment while fixing the `Before scene` prompt-note guard in `caption_with_backend`.
- **Non-Goals (YAGNI):**
  - No LanceDB schema changes, no new settings flags, no HTTP endpoint/UI changes, and no Pass-2 `4+4` ROI frame interleaving.

---

## 3. Architecture & Changes

```mermaid
flowchart LR
    S1["Pass A: d1-3B Full Scene + Sub-windows (release_after=False)"] --> G{"fused < D1_RISK_THRESHOLD\nAND person_prob >= 0.45\nAND len(cand_rows) >= 3\nAND (fused >= 0.15 OR max_flag >= 0.15)"}
    G -->|No (Calm or >= threshold)| K1["Keep Pass A Winner; finally d1_unload()"]
    G -->|Yes (Top <= 12 by fused)| ROI["keyframe_filter.compute_motion_roi_box(aligned_paths)"]
    ROI -->|"Pre-filter non-None, area < 0.72"| S2["Pass B: d1-3B In-Memory ROI Batch (release_after=True on last)"]
    S2 --> MAX["If Pass B fused > Pass A fused: adopt Pass B (preserving focus_window); finally d1_unload()"]
    MAX --> ST4["Stage 4: Pass-1 Full Frames -> Pass-2 (8 Dense Full Frames + Concealment Guidance)"]
```

### A. Inference Contract & Service (`backend/app/inference/contracts.py`, `backend/inference_worker/d1_service.py`)
1. **`backend/app/inference/contracts.py` (`D1SceneTriageItem`):**
   - Add `roi_box: Optional[List[float]] = None` (normalized `[x1, y1, x2, y2]` in `[0.0, 1.0]`).
2. **`backend/inference_worker/d1_service.py`:**
   - Import `Sequence` from `typing`.
   - **Refine `TRIAGE_QUESTIONS`** (keeping `behavior["criteria"]["vehicle_driving"]` untouched):
     - `risk_score["criteria"][3]`: `"3: Suspicious door/locker/shelf or parked-vehicle tampering, crouching beside a parked bike/car to remove items, unattended bag drop, pocketing or concealing shop merchandise inside clothes/bags, or evasive hiding"`
     - `peering_or_tampering["instructions"]`: `"Is anyone peering into doors/windows, prying locks, or crouching closely beside and tampering with shelves, lockers, equipment, or parked vehicles/motorcycles?"`
     - `object_drop_or_theft["instructions"]`: `"Is anyone leaving an unattended bag behind, stealthily pocketing/concealing merchandise inside clothing or bags, reaching behind a counter, or detaching items/bags from a parked vehicle/bike?"`
   - **Update `D1TriageService._load_separate_frames(frame_paths: List[str], max_width: int = 448, roi_box: Optional[Sequence[float]] = None)`:**
     - Validate `roi_box` (4 finite numbers, `0.0 <= x1 < x2 <= 1.0`, `0.0 <= y1 < y2 <= 1.0`; ignore invalid boxes and fall back to full frame).
     - For valid `roi_box`, clamp integer crop box safely inside image bounds: `left = max(0, min(w - 1, int(round(x1 * w))))`, `right = max(left + 1, min(w, int(round(x2 * w))))` (same for `top`/`bottom`), then `rgb = rgb.crop((left, top, right, bottom))`.
     - Preserve aspect ratio cleanly: upscale narrow low-res crops when `rgb.width < 224` using `scale = min(max_width / rgb.width, 224.0 / rgb.width)` with `Image.Resampling.BICUBIC`; downscale when `rgb.width > max_width` with `Image.Resampling.BILINEAR`.
   - **Caller Wiring (`triage_scenes`, line 306):**
     - Pass `roi_box=getattr(scene, "roi_box", None)` to `self._load_separate_frames(...)`.

### B. Motion-ROI Helper (`backend/app/pipeline/keyframe_filter.py`)
Add module-level `compute_motion_roi_box(frame_paths: Sequence[str], analysis_max_side: int = 320) -> Optional[list[float]]`:
1. Select up to 4 chronologically spread readable existing paths (return `None` if `< 2` valid files; catch `OSError`/decode errors cleanly).
2. Convert to RGB and resize all frames to the first frame's downscaled grid (`max(w, h) <= analysis_max_side`, min `32×32`, using `BILINEAR`) so memory and thresholds are resolution-independent and dimension-safe.
3. Convert to `float32` (`0..255`), compute mean absolute channel difference averaged across consecutive pairs (`motion = mean_pairs(mean_rgb(|A_i - A_{i-1}|))`).
4. Zero out OSD timestamp strips (`0.0` for `y < int(0.12 * h)` and `y >= int(0.90 * h)`) so blinking corner clocks never pull the ROI.
5. Compute threshold `thr = max(6.0, float(np.percentile(motion, 88)))`, locate `ys, xs = np.where(motion >= thr)`. Require active pixel count `>= max(20, int(0.001 * h * w))` (else `None`).
6. Normalize bounds via `5th–95th` percentiles:
   - `nx1, nx2 = np.percentile(xs, 5) / w, np.percentile(xs, 95) / w`
   - `ny1, ny2 = np.percentile(ys, 5) / h, np.percentile(ys, 95) / h`
   - Expand symmetrically by `1.3x` with minimum `0.45` span:
     `half_w = max(0.225, 0.65 * max(0.01, nx2 - nx1))`
     `half_h = max(0.225, 0.65 * max(0.01, ny2 - ny1))`
   - Center & clamp to `[0.0, 1.0]`: `x1 = max(0.0, cx - half_w)`, `x2 = min(1.0, cx + half_w)` (same for `y1`, `y2`).
7. Return `None` if `x2 <= x1` or `y2 <= y1` or `((x2 - x1) * (y2 - y1)) >= 0.72`; otherwise return `[round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]`.

### C. Gated Two-Pass Stage-3 & Prompt Fixes (`backend/app/pipeline/ingestion_manager.py`)
1. **Unified Outer `try/finally` + Gated Pass B inside `_run_d1_triage_stage`:**
   - Retain `scene_rows_by_id`, `telemetry_by_id`, `kin_events_by_id`, and `subwindow_rows_by_id` during request assembly.
   - Keep **one** outer `try: ... finally: inference_client.d1_unload()` wrapping Pass A + Pass B, sending `release_after=False` on all Pass A batches.
   - Compute interim Pass A winners (`by_scene`, `focus_windows`) before Pass B.
   - Select Pass B candidates where:
     - `best_res.fused_risk_score < threshold`
     - `best_res.person_prob >= 0.45`
     - `(best_res.fused_risk_score >= 0.15 or max((best_res.flags or {}).values(), default=0.0) >= 0.15)`
     - Source frame list: for concise scenes (`duration <= 18.0s`), use full `scene_rows_by_id[sid]` so arrival, crouch, and getaway stay in one chronological ROI; for long scenes (`duration > 18.0s`) where a Pass A `__win_*` sub-window won, use that winning sub-window (`subwindow_rows_by_id[win_id]`), requiring `len >= 3` frames and preserving `focus_windows[sid]`.
   - Sort qualifying scenes by `best_res.fused_risk_score` descending and cap at `MAX_ROI_SCENES_PER_VIDEO = 12`.
   - Compute `roi_box = compute_motion_roi_box(...)` **before** constructing `pass_b_items` (dropping `None` early so the final non-empty Pass B batch always sets `release_after=True`).
   - Run Pass B batches (`batch_size = 6`) under `scene_id=f"{sid}__roi"`; if `roi_res.fused_risk_score > by_scene[sid].fused_risk_score`, set `by_scene[sid] = roi_res.model_copy(update={"scene_id": sid})` while preserving `focus_windows[sid]` if Pass A had selected a sub-window.
2. **Stage-4 Prompt Parity (`_build_targeted_guidance` & `pre_note` at `L1241`, `L1327`):**
   - Extend `{"object_drop_or_theft", "unattended_bag_drop", "peering_or_tampering"}` guidance to include crouching/tampering beside parked motorcycles, scooters, or cars, handing off removed items, and concealing merchandise inside clothing or bags.
   - Guard `pre_note` (`L1327–1331`) strictly with `any(str(lbl).startswith("Before scene") for lbl in (frame_labels or []))` so Pass-2 `Dense frame (...)` labels never emit misleading `"Before scene"` instructions.

---

## 4. Verification Plan

1. **Unit & Contract Tests (`backend/tests/test_hallway_action_accuracy.py`, `test_inference_contracts.py`):**
   - `D1TriageService`: `triage_scenes()` forwarding `roi_box`; `BICUBIC` aspect-preserving upscale + `max_width=448` cap; invalid/degenerate `roi_box` fallback and clamped `left < right` bounds.
   - `compute_motion_roi_box()`: localized corner motion returns tight `[x1, y1, x2, y2]` via `1.3x` margin formula; top/bottom `0.0` OSD blinking clock only returns `None`; static / wide (`area >= 0.72`) / `< 2` frames / unreadable file / mismatched dimensions handled cleanly.
   - `_run_d1_triage_stage`: calm (`< 0.15`), low-person (`< 0.45`), and high-risk (`>= 0.38`) scenes skipped; `12`-scene cap enforced; sub-window alignment preserved; Pass A uses `release_after=False` and `finally: d1_unload()` always executes even when 0 Pass B items survive; Pass B only overwrites when strictly `>`.
   - `caption_with_backend`: Pass-2 `Dense frame` labels do not trigger `"Frames labeled 'Before scene'..."`.
   - Full `pytest` suite (`--basetemp=scratch/_pytest_tmp`).
2. **Live Benchmark Verification:**
   - Re-triage/re-ingest missed clips (`UCF_Stealing_Stealing036_x264_clip0.mp4`, `UCF_Stealing095.mp4`, `UCF_Shoplifting017.mp4`) and normal controls (`UCF_Normal_Videos_345`, `UCF_Normal_Videos_881`, `normal_scene_3_scenario_2/3/4`) against `:8011` and `:8000` to confirm **100% Stage-3 Recall (14/14)**, `0.0% FPR`, and record exact Stage-4 verdicts on `Stealing036`, `Stealing095`, and `Shoplifting017` in `walkthrough.md`.
