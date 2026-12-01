# Technical Design Specification: Hybrid Multi-Stage CCTV Cascade (`YOLO26n + ByteTrack`, `LiquidAI/d1-3B`, and `Qwen3-VL-8B Q4_K_M`)

- **Feature Name:** Hybrid Track-Aware Triage & Reasoning Cascade for CCTV Retrieval and Surveillance
- **Status:** Refined Post-Goldfish Review (Ready for User Approval)
- **Empirical Basis:** `scratch/autoresearch_cascade/` (Steps 1–4 benchmarked on NVIDIA RTX 5070 12GB)
- **Specification Path:** `docs/designs/hybrid_cascade_cctv_pipeline.md`

---

## 1. Context, Verified Findings & Goals

### 1.1 Empirical Evidence (RTX 5070 12GB)
1. **`YOLO26n + ByteTrack` vs `PySceneDetect`:**
   - `PySceneDetect` recorded **0 raw cuts** across 3,000 frames of stationary `CCTV.mp4` (`636x360`).
   - `YOLO26n + ByteTrack` (`~75–107 MB` VRAM, `21.7 fps`) captured **153 person hits / 11 tracks** on `CCTV.mp4` (vs `YOLO11n` 103 hits / 9 tracks), detected tiny distant persons (`493 px²`), tracked dwell duration (`23.52s`), and reduced active street frames to **`32.4%`**.
2. **`SigLIP2 Base (768d)` + Tuned Localization (Already Shipped):**
   - `TEMPORAL_GAUSSIAN_SIGMA=0.35`, `BOUNDARY_Z_THRESHOLD=0.30`, `BOUNDARY_MIN_PEAK_DROP=0.008`, and single-modality visual preservation are already merged in `config.py`, `boundary_extractor.py`, and `search_engine.py`, lifting `R@1@IoU=0.5` from `28.57%` → **`82.14%`** (`mIoU = 0.6671`, `14.26 ms` p50).
   - Keeping `SigLIP2 Base (768d)` preserves full `video_frames_v2` compatibility (`780 MB` VRAM).
3. **`LiquidAI/d1-3B` Decision Gate:**
   - Runs 3 structured questions (`person_present`, `risk_score`, `behavior`) in **1 forward pass (`output_tokens = 0`)** in **`140–150 ms`** using **4 separate images**.
   - **A/B Proof:** `4 separate images` outperformed `2×2 Grid` on distant CCTV (`person_p = 0.818` vs `0.500`) and avoided false suspicious classifications (`0.66` vs Grid `1.37`). **2×2 Grid is explicitly rejected.**
   - **Runtime Note:** `bfloat16` Transformers consumes `~6.10 GB` VRAM and requires a Windows CUDA fallback (`_fused = lambda q: False`) because `aten._flash_attention_forward` is missing on Windows PyTorch wheels.
4. **`Qwen3-VL-8B-Instruct (Q4_K_M GGUF + mmproj-Q8_0)`:**
   - Achieved `4.91s` load, **`2.84s`** warm caption latency, **`100%` valid JSON**, **`100%` verify accuracy** (`1.20s`/clip), using `8.91 GB` total GPU VRAM (`+6.55 GB` delta), decisively outperforming `Cosmos-Reason1-7B` (`33.3%` valid JSON, `83.3%` verify accuracy).

### 1.2 Scope & Non-Goals (YAGNI Guardrails)
- **In Scope:**
  1. Fix existing silent backend-dispatch bug (`contracts.py`, `client.py`, `vlm_verifier.py`, `dense_captioner.py`, `vlm_artifacts.py`) so configured VLM backends (`qwen3_vl_8b_q4km`) actually run end-to-end.
  2. Register `qwen3_vl_8b_q4km` in `vlm_registry.py`, fix port collisions & `--ctx-size` in `vlm_service.py::_load_llama_server()`, and generalize `ModelManager` pre-load VRAM eviction.
  3. Add chunked `YOLO26n + ByteTrack` + Heartbeat (`<= 4.0s`) stream gating in `yolo_service.py` + `ingestion_manager.py`.
  4. Add offline Stage 2 `LiquidAI/d1-3B` triage (`d1_service.py` + additive LanceDB table `d1_triage_v1`) to score risk/behavior and prioritize `Qwen3-VL-8B` captioning on escalated scenes without breaking `VLMArtifactStore` atomic activation.
- **Explicitly Cut (Post-Goldfish YAGNI):**
  - ❌ **`ENABLE_D1_SEARCH_RERANK` / `/v1/d1/verify` removed:** Interactive `d1-3B` (6.1 GB) reranking causes 3-model cold-load thrashing (`SigLIP -> d1 -> Qwen8B`) for `+0.006` mIoU while tuned `SigLIP2` already achieves `82.14%` R@1@0.5 in `14 ms`.
  - ❌ **`yolo_tracks_v1` LanceDB table removed:** No search endpoint queries raw track rows yet; `YOLOTrackService` returns active segments + `max_dwell_sec` directly to `ingestion_manager.py` in-memory to build `scenes_v2` and feed Stage 2 escalation.
  - ❌ **Unbuilt `"deferred_night"` daemon / cron scheduler removed:** Stage 3 captions all escalated scenes immediately (and either writes compact low-risk markers or runs remaining low-risk scenes synchronously/on-demand via `process_video_primary_captions`).

---

## 2. Architecture, Scheduler Safety & 12 GB VRAM Budget

### 2.1 End-to-End Ingestion Cascade
```text
[Uploaded / Registered Video]
       │
       ▼  Stage 1: Chunked YOLO26n + ByteTrack + SigLIP2 (<= 60s chunks, ~0.9 GB total)
┌────────────────────────────────────────────────────────────────────────────┐
│ 1a. AdaptiveSceneDetector checks raw cuts (`last_raw_cuts_count`)          │
│ 1b. If ENABLE_YOLO_TRACK_INGESTION (stationary CCTV / <=1 raw cut):        │
│     Chunked `/v1/yolo/track-filter` (`<=60s` chunks w/ session ByteTrack)  │
│     -> active track segments + `max_dwell_sec` + `HEARTBEAT_INTERVAL<=4s`  │
│     -> constructs `scenes_v2` (<= 30s spans) & decodes directly (no SSIM)  │
│ 1c. Batched `/v1/siglip/embed-images` (64 frames/RPC) -> `video_frames_v2` │
└──────┬─────────────────────────────────────────────────────────────────────┘
       │ Phase 1 Ready (Fast Search immediately active: 82.14% R@1@0.5)
       ▼  Stage 2: Amortized Single-Session `d1-3B` Triage (~6.1 GB solo)
┌────────────────────────────────────────────────────────────────────────────┐
│ Loads `d1` once (evicts `siglip`, keeps/evicts `yolo` per VRAM budget)     │
│ Samples up to 4 existing scene keyframes (width <= 448px, 4 separate imgs) │
│ Single forward pass: `person_present` (noul), `risk_score` (0..4),         │
│ `behavior` (empty | walking_transit | vehicle_driving | loitering_susp)    │
│ Idempotent delete-by-`video_id` + insert -> `d1_triage_v1`                 │
│ Explicitly calls `/v1/d1/unload` upon completion                           │
└──────┬─────────────────────────────────────────────────────────────────────┘
       │ Scene order: `escalated=True` first (`risk_score >= thresh` OR `dwell >= 15s`)
       ▼  Stage 3: Deep Reasoning VLM (`Qwen3-VL-8B Q4_K_M`, ~6.6 GB delta / 8.9 GB peak)
┌────────────────────────────────────────────────────────────────────────────┐
│ `/v1/vlm/caption` -> structured JSON -> `vlm_caption_artifacts_v1`         │
│ Optional `D1_SELECTIVE_CAPTION_ONLY=true`: writes lightweight              │
│ low-risk baseline JSON (`"Normal low-risk scene screened by d1-3B"`)       │
│ for non-escalated scenes so `complete == len(scenes)` promotes cleanly,    │
│ with on-demand upgrade via `POST /{video_id}/captions/rebuild`.            │
└────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Declarative VRAM Management & Pre-Load Checks (`ModelManager`)
Target card budget: `MODEL_VRAM_BUDGET_MB = 11800`.

Replace partial `if/elif` chains in `ModelManager.get()` with a declarative policy table:
- `ESTIMATED_VRAM_MB`:
  - `"yolo": 200`, `"siglip": 900`, `"d1": 6500`, `"q6": 5000`, `"lfm3": 4200`, `"sam": 5000`, `"qwen8b": 7200`
- `CONFLICT_MATRIX`:
  - `"yolo"` -> conflicts with `{}` (evicted only via LRU if `_free_vram_mb() < needed`)
  - `"siglip"` -> conflicts with `{"q6", "qwen8b", "sam", "lfm3", "d1"}`
  - `"d1"` -> conflicts with `{"q6", "qwen8b", "sam", "lfm3", "siglip"}`
  - `"qwen8b"` -> conflicts with `{"d1", "q6", "lfm3", "sam", "siglip"}`
  - `"q6"` / `"lfm3"` / `"sam"` -> conflict with `{"d1", "qwen8b"}` + existing mutual exclusions
- **Pre-load Guard:** Before `factory().load()`, evict all slots in `CONFLICT_MATRIX[name]`, and while `_free_vram_mb() < ESTIMATED_VRAM_MB[name] + VLM_MIN_FREE_VRAM_MB`, evict LRU active models.
- **Slot Keying Fix (`inference_worker/main.py`):** `_vlm_worker_name(backend)` maps `"lfm3_vl_2b"` → `"lfm3"`, `"qwen3_vl_8b_q4km"` → `"qwen8b"`, and `"caprl_qwen3vl_4b_*"` → `"q6"`. Add `"yolo"`, `"d1"`, `"qwen8b"` to `ModelManager.states`.

### 2.3 Preventing `InferenceScheduler` Starvation & Timeouts
1. **Chunked YOLO Scanning:** `POST /v1/yolo/track-filter` processes a bounded time range `[t_start, t_end]` (`<= 60.0s` per RPC, maintaining persistent `ByteTrack` state in worker by `session_id`, closed via `finalize=True` on last chunk). Each RPC completes in `~3–6s` (well under `35s`), allowing `interactive_search` (`priority=0`) to preempt between chunks.
2. **Batched SigLIP Embedding:** `ingestion_manager.py` sends `EmbedImagesRequest` in batches of `64` frames/RPC.
3. **Interactive Yield During Captioning:** Before each scene in `process_video_primary_captions`, pause briefly (`0.5s`) if telemetry shows recent interactive search pressure so Fast Search isn't starved by continuous `llama-server` reloads.

---

## 3. Exact Contracts, Code Fixes & Schemas

### 3.1 Existing Bug Fixes Required First
1. **`contracts.py`, `client.py`, `vlm_verifier.py`, `dense_captioner.py`:**
   - Change `CaptionRequest.vlm_backend` (`contracts.py:31`) and `VerifyRequest.vlm_backend` (`contracts.py:72`) default from `"caprl_qwen3vl_4b_q6"` to `""`.
   - Pass `vlm_backend=settings.VLM_VERIFIER_BACKEND` explicitly in `vlm_verifier.py:367` and `vlm_backend=settings.CAPTION_PRIMARY_BACKEND` in `dense_captioner.py:56`.
   - Update `vlm_verifier.py::_cache_key` to include `verification_mode` and normalized `semantic_requirements`.
   - Fix `vlm_artifacts.py:175` (`settings.QWEN_VL_MODEL_ID` -> `get_variant(fallback_backend).model_id`) and `system.py:101-109` telemetry labels to use `get_variant(...)`.
2. **`vlm_service.py::_load_llama_server()` Hardening:**
   - Register `"qwen3_vl_8b_q4km"` in `vlm_registry.py` (`Qwen/Qwen3-VL-8B-Instruct-GGUF`, `Qwen3VL-8B-Instruct-Q4_K_M.gguf`, `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`).
   - Support locating GGUF + mmproj from `settings.VLM_GGUF_DIR` OR already-cached HuggingFace hub path (`hf_hub_download(..., local_files_only=True)`). **Do NOT download multi-GB GGUF files on the hot inference path**; instead support pre-downloading via `backend/preload_models.py` and fail fast with `"model_not_downloaded"` if absent.
   - Replace hardcoded `("caprl_qwen3vl_4b_q4", "caprl_qwen3vl_4b_q6").index(...)` with ephemeral free-port binding (`socket` on `127.0.0.1:0`) to avoid orphaned `llama.exe` port conflicts.
   - Pass `--ctx-size 8192 --parallel 1 --n-gpu-layers 99` explicitly, and capture/log server `stderr` tail on crash instead of `DEVNULL`.
   - Ensure `client.vlm_verify` timeout >= `60s` and `vlm_caption` timeout >= `120–240s`.

### 3.2 New Configuration (`backend/app/core/config.py`)
```python
ENABLE_YOLO_TRACK_INGESTION: bool = os.environ.get("ENABLE_YOLO_TRACK_INGESTION", "false").lower() in {"1", "true", "yes"}
YOLO_MODEL_NAME: str = os.environ.get("YOLO_MODEL_NAME", "yolo26n.pt")
YOLO_SAMPLE_FPS: float = float(os.environ.get("YOLO_SAMPLE_FPS", "2.0"))
YOLO_CONF_THRESHOLD: float = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.25"))
YOLO_HEARTBEAT_INTERVAL_SEC: float = float(os.environ.get("YOLO_HEARTBEAT_INTERVAL_SEC", "4.0"))

ENABLE_D1_TRIAGE: bool = os.environ.get("ENABLE_D1_TRIAGE", "false").lower() in {"1", "true", "yes"}
D1_MODEL_ID: str = os.environ.get("D1_MODEL_ID", "LiquidAI/d1-3B")
D1_MODEL_REVISION: str = os.environ.get("D1_MODEL_REVISION", "05b80faf55536582ad5ffb2da7456f6a653acf71")
D1_ESCALATION_RISK_THRESHOLD: float = float(os.environ.get("D1_ESCALATION_RISK_THRESHOLD", "1.2"))
D1_LOITER_DWELL_SEC: float = float(os.environ.get("D1_LOITER_DWELL_SEC", "15.0"))
D1_SELECTIVE_CAPTION_ONLY: bool = os.environ.get("D1_SELECTIVE_CAPTION_ONLY", "false").lower() in {"1", "true", "yes"}
VLM_LLAMA_CTX_SIZE: int = int(os.environ.get("VLM_LLAMA_CTX_SIZE", "8192"))
```

### 3.3 Exact Pydantic Contracts (`backend/app/inference/contracts.py`)
- `YOLOTrackItem`: `{track_id: int, class_name: str, t_start: float, t_end: float, dwell_sec: float, hits: int, min_area_px: float}`
- `YOLOSegment`: `{t_start: float, t_end: float, max_dwell_sec: float, classes: List[str]}`
- `YOLOTrackRequest`: `{session_id: str, video_path: str, t_start: float = 0.0, t_end: Optional[float] = None, sample_fps: float = 2.0, conf_threshold: float = 0.25, heartbeat_interval_sec: float = 4.0, gap_bridge_sec: float = 1.5, finalize: bool = False, release_after: bool = False}`
- `YOLOTrackResponse`: `{session_id: str, triggered_timestamps: List[float], tracks: List[YOLOTrackItem], segments: List[YOLOSegment], model_id: str, inference_ms: float, status: str}`
- `D1TriageRequest`: `{scene_id: str = "", frame_paths: List[str], timestamps: List[float] = [], max_width: int = 448, release_after: bool = False}`
- `D1TriageResponse`: `{person_present: float, risk_score: float, behavior: Literal["empty", "walking_transit", "vehicle_driving", "loitering_suspicious"], behavior_confidence: float, input_tokens: int, inference_ms: float, model_id: str, status: str}`
- Corresponding `InferenceWorkerClient` methods (`yolo_track_filter`, `d1_triage`, `d1_unload`) and worker endpoints (`POST /v1/yolo/track-filter`, `POST /v1/d1/triage`, `POST /v1/d1/unload`).

### 3.4 `D1DecisionService` Exact `system_one` Specification (`backend/inference_worker/d1_service.py`)
- Loads `AutoModel.from_pretrained(settings.D1_MODEL_ID, revision=settings.D1_MODEL_REVISION, trust_remote_code=True, dtype=torch.bfloat16 if cuda else torch.float32)`.
- **Windows CUDA SDPA Guard:** If `not hasattr(torch.ops.aten, "_flash_attention_forward") or sys.platform == "win32"`, patch every loaded `transformers_modules` module exposing `_fused` (`mod._fused = lambda q: False`); raise explicit `RuntimeError` if `d1` module loaded without exposing `_fused` on Windows CUDA without flash kernels.
- **Image Prep:** Sample up to 4 frames; resize each frame proportionally to `width <= max_width (448px)` preserving aspect ratio; send as **4 separate images** (`images=resized_imgs`). Zero `2×2 Grid`.
- **Exact `system_one` Questions:**
  - `"person_present"`: `type="noul"`
  - `"risk_score"`: `type="score"` with 5 ordered levels (`criteria` indices `0..4`, matching `1..5` rubric) -> returns expected `score` float in `[0.0, 4.0]`
  - `"behavior"`: `type="choice"` with exact enum keys `{"empty", "walking_transit", "vehicle_driving", "loitering_suspicious"}`

### 3.5 Ingestion Track-Gating & Stationary Detection (`scene_detector.py`, `ingestion_manager.py`)
- Expose `last_raw_cuts_count: int` on `AdaptiveSceneDetector` (recorded BEFORE 30s chunking).
- When `ENABLE_YOLO_TRACK_INGESTION=true` and `raw_cuts_count <= 1`:
  - Call chunked `/v1/yolo/track-filter` (`heartbeat_interval_sec = settings.YOLO_HEARTBEAT_INTERVAL_SEC <= 4.0s`, always anchoring `0.0` and `duration`).
  - Group contiguous activity + heartbeat intervals into scenes capped at `MAX_SCENE_LEN_SEC = 30.0`, skip redundant `SSIMKeyframeFilter` on active intervals, decode selected keyframes via `GPUVideoDecoder`, and normalize `compute_pixel_motion` by `1.0 / max(0.25, dt)`.
- If `INFERENCE_WORKER_ENABLED=false` or YOLO service fails: automatically fall back to `AdaptiveSceneDetector + SSIM` with warning `"yolo_fallback_scenedetect"`.

### 3.6 Additive LanceDB Schema (`d1_triage_v1` in `schemas.py`, `connection.py`, `video.py`, `system.py`)
- `D1_TRIAGE_SCHEMA`:
  `id` (`string`, `{video_id}:{scene_id}`), `video_id` (`string`), `scene_id` (`string`), `t_start` (`float32`), `t_end` (`float32`), `sampled_timestamps` (`list<float32>`), `person_present` (`float32`), `risk_score` (`float32`), `behavior` (`string`), `behavior_confidence` (`float32`), `escalated` (`bool_`), `escalation_reason` (`string`), `max_dwell_sec` (`float32`), `model_id` (`string`), `inference_ms` (`float32`), `created_at` (`string`).
- Register `ensure_table("d1_triage_v1", D1_TRIAGE_SCHEMA)` and create scalar index `create_scalar_index("video_id", replace=True)`.
- Enforce idempotent `delete(f"video_id = '{video_id}'")` (after UUID/safe ID validation) before batch insert, and add cleanup in `video.py::delete_video()` + table counts in `system.py::get_system_telemetry()`.
- Resolve `YOLO_MODEL_NAME` weights under `settings.DATA_DIR / "models" / settings.YOLO_MODEL_NAME` cleanly, and pin `numpy>=1.26,<2.0`, `opencv-python-headless>=4.9.0,<4.12.0`, `ultralytics>=8.4.0`, `lap>=0.5.12` in `backend/requirements.txt`.

---

## 4. Verification & Acceptance Plan
1. **Unit & Contract Tests (`backend/tests/test_hybrid_cascade.py`):**
   - `VerifyRequest` / `CaptionRequest` dispatch actually propagates `settings.VLM_VERIFIER_BACKEND="qwen3_vl_8b_q4km"` (regression test for old hardcoded bug).
   - `ModelManager` conflict eviction prevents `"qwen8b"`, `"d1"`, and `"siglip"` co-loading beyond `MODEL_VRAM_BUDGET_MB`.
   - `YOLOTrackService` chunked `session_id` ByteTrack continuity + `<= 4s` Heartbeat anchors (`0.0`, `duration`).
   - `D1DecisionService` 4-separate-image formatting + Windows `_fused` patch + exact `risk_score`/`behavior` output contract.
   - `VLMArtifactStore` promotes `active_artifact_version` cleanly under both full and selective-skip caption modes; `delete_video()` cleans `d1_triage_v1`.
2. **End-to-End Integration Check:**
   - Run full ingestion + `d1` triage + `Qwen3-VL-8B` captioning on `person-bicycle-car-detection.mp4` and a 120s slice of `CCTV.mp4`, asserting peak VRAM `< 11,800 MB`, zero `InferenceWorkerTimeout`s, and `R@1@IoU=0.5 >= 80%`.
