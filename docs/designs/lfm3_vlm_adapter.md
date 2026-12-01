# Technical Design Specification: LFM3-VL (Liquid Foundation Model 3) Integration

- **Feature Name:** LFM3-VL-2B Integration as Drop-in VLM Engine
- **Status:** Approved Post-Goldfish Review (Ready for Implementation)
- **Target Components:** 
  - `backend/app/inference/vlm_registry.py`
  - `backend/inference_worker/lfm_service.py`
  - `backend/inference_worker/main.py`
  - `backend/inference_worker/model_manager.py`
  - `backend/app/inference/client.py`
  - `backend/app/core/config.py`
  - `backend/requirements.txt`
- **Specification Path:** `docs/designs/lfm3_vlm_adapter.md`

---

## 1. Context & Motivation

Current VLM processing in this repository relies on `CapRL-Qwen3VL-4B-GGUF` (Q6_K quantization) executed via a standalone `llama-server.exe` instance.

### Bottlenecks of Existing Setup:
1. **VRAM Footprint:** Holds ~4.5 - 5.5 GB of GPU VRAM. Combined with SigLIP 2 (NaFlex 768-dim) and Windows DWM, consumer 8GB-12GB GPUs run near OOM thresholds.
2. **Latency:** Candidate window verification takes ~2.0 - 3.5 seconds per check.
3. **Discrete Image Ingestion:** Multi-frame input requires individual image token injections rather than native video frame temporal modeling.

### The Solution: LFM3-VL-2B
Adopt **Liquid Foundation Model 3 Vision-Language (`LFM3-VL-2B`)**:
- **Size:** 1.9B parameters (fits in ~1.0 - 1.4 GB VRAM).
- **Architecture:** Tri-Hybrid (13 Gated Short Convolutions + 5 Sliding-Window Attention + 6 Global Attention layers).
- **Video Input:** Native continuous frame sampling (2 FPS).
- **Speed:** ~2x to 3x faster decoding latency due to non-quadratic convolution layers.

---

## 2. Architectural Design & Goldfish Fixes

Following reviews from `egm-zoom-out`, `egm-design`, and `egm-implementation-readiness`:

### Fix 1: Resolve Hardcoded Backend Dispatch in Codebase
- In `backend/app/inference/client.py`: Remove hardcoded `"caprl_qwen3vl_4b_q6"` in `caption()`, `verify()`, and `answer()`. Respect `settings.CAPTION_PRIMARY_BACKEND` and `settings.VLM_VERIFIER_BACKEND`.
- In `backend/inference_worker/main.py`: Replace static `_vlm_worker_name` with dynamic variant lookup via `_get_vlm_factory()`. Register `/v1/vlm/answer`.

### Fix 2: VRAM Mutual Exclusion in `ModelManager`
- Register `"lfm3"` in `ModelManager.states`.
- Enforce strict mutual eviction: Loading `"lfm3"` evicts `"q6"`, and loading `"q6"` evicts `"lfm3"`.
- LFM3 (~1.2 GB) safely co-exists with SigLIP (~1.5 GB), keeping total peak VRAM $\le 3.5\text{ GB}$.

### Fix 3: Windows & PyTorch Compatibility (Triton & BitsAndBytes Exemption)
- Load model via `AutoModelForVision2Seq` with `trust_remote_code=True`.
- In `BitsAndBytesConfig`, exempt non-linear convolution layers and vision heads (`llm_int8_skip_modules`) from 4-bit GEMM quantization to prevent kernel crashes on Windows.
- Add `einops>=0.7.0` to `requirements.txt`.

### Fix 4: Robust Output Parsing & Markdown Stripping
- Strip markdown code fences (` ```json `) prior to JSON decoding.
- Full regex fallback parser for both `caption` (`summary`, `objects`, `actions`, `attributes`) and `verify` (`event_present`, `start_frame_index`, `end_frame_index`, `confidence`, `reason`).

---

## 3. Storage & VLM Registry

In `backend/app/inference/vlm_registry.py`:

```python
_VARIANTS["lfm3_vl_2b"] = VLMVariant(
    backend="lfm3_vl_2b",
    label="LFM3-VL-2B (Liquid AI)",
    model_id="LiquidAI/LFM3-VL-2B",
    revision="main",
    runtime="transformers_lfm",
    input_mode="video_frames",
    quantization="4bit_nf4",
    research_only=False,
    enabled=True,
)
```

---

## 4. Implementation Steps

1. **`backend/requirements.txt`:** Add `einops>=0.7.0`.
2. **`backend/app/core/config.py`:** Add `LFM_MODEL_ID` and `LFM_MODEL_REVISION`.
3. **`backend/app/inference/vlm_registry.py`:** Add `lfm3_vl_2b` variant.
4. **`backend/inference_worker/lfm_service.py`:** Implement `LFM3VLService` with clean lifecycle, prompt formatting, and fallback parsing.
5. **`backend/inference_worker/model_manager.py`:** Add `"lfm3"` state tracking and mutual eviction rules.
6. **`backend/inference_worker/main.py`:** Add `_get_vlm_factory` and `/v1/vlm/answer`.
7. **`backend/app/inference/client.py`:** Use configured backends dynamically.
8. **Verification:** Run retrieval unit tests to guarantee zero regressions.
