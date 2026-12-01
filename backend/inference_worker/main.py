from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict

from fastapi import Depends, FastAPI, Header, HTTPException, status

from app.core.config import settings
from app.core.logger import logger
from app.inference.contracts import (
    AnswerRequest,
    CaptionRequest,
    D1TriageRequest,
    EmbedImagesRequest,
    EmbedTextRequest,
    GroundRequest,
    VerifyRequest,
    VLMUnloadRequest,
    YoloTrackChunkRequest,
)
from inference_worker.d1_service import D1TriageService
from inference_worker.model_manager import model_manager
from inference_worker.vlm_service import VariantVLMService
from inference_worker.sam_service import SAM31Grounder
from inference_worker.scheduler import inference_scheduler
from inference_worker.siglip_service import SigLIPService
from inference_worker.yolo_service import YoloTrackingService
from app.inference.vlm_registry import get_variant


def _authorize(token: str | None = Header(default=None, alias="X-Inference-Token")) -> None:
    configured = settings.INFERENCE_WORKER_TOKEN
    if configured and token != configured:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid inference worker token")


async def _run(name: str, factory: Callable[[], Any], method: str, request: Any, priority: str = "vqa"):
    release_after = bool(getattr(request, "release_after", False))
    try:
        def operation():
            model_manager.current_model = name
            model_manager.current_task = method
            model_manager.cascade_stage = name
            try:
                service = model_manager.get(name, factory)
                model_manager.states[name] = "busy"
                inference_started = time.perf_counter()
                result = getattr(service, method)(request)
                model_manager.timings.setdefault(name, {})["inference_ms"] = round(
                    (time.perf_counter() - inference_started) * 1000, 1
                )
                return result
            finally:
                if release_after:
                    model_manager.unload(name)
                elif name in model_manager.services:
                    model_manager.states[name] = "ready"
                elif model_manager.states.get(name) == "busy":
                    model_manager.states[name] = "unloaded"
                model_manager.current_model = ""
                model_manager.current_task = ""
                model_manager.cascade_stage = "idle"
        return await inference_scheduler.submit(priority, operation)
    except torch_oom_error() as exc:
        model_manager.unload(name)
        raise HTTPException(status_code=507, detail=f"{name} CUDA OOM: {exc}") from exc
    except Exception as exc:
        if release_after:
            model_manager.unload(name)
        elif model_manager.states.get(name) == "busy":
            model_manager.states[name] = "error"
        logger.exception("%s inference failed", name)
        raise HTTPException(status_code=503, detail=f"{name} inference unavailable: {exc}") from exc


def torch_oom_error():
    try:
        import torch
        return (torch.cuda.OutOfMemoryError,)
    except Exception:
        return (RuntimeError,)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await inference_scheduler.start()
    # CapRL Q6 is deliberately lazy-loaded. Caption backfill and Accurate
    # verification share the same runtime and release it when requested.
    yield
    await inference_scheduler.stop()
    model_manager.unload_inactive()


app = FastAPI(title="Video Event Retrieval Local Inference Worker", lifespan=lifespan)


@app.get("/health")
def health(_: None = Depends(_authorize)) -> Dict[str, Any]:
    telemetry = model_manager.telemetry()
    telemetry["queue_depth"] = inference_scheduler.queue.qsize()
    return {"status": "healthy", "worker": "local", "models": telemetry}


@app.post("/v1/siglip/embed-text")
async def embed_text(request: EmbedTextRequest, _: None = Depends(_authorize)):
    return await _run("siglip", SigLIPService, "embed_text", request, priority="interactive_search")


@app.post("/v1/siglip/embed-images")
async def embed_images(request: EmbedImagesRequest, _: None = Depends(_authorize)):
    return await _run("siglip", SigLIPService, "embed_images", request, priority="ingestion")


@app.post("/v1/qwen/caption")
async def caption(request: CaptionRequest, _: None = Depends(_authorize)):
    # Compatibility endpoint: the production model is CapRL Q6.
    request.vlm_backend = "caprl_qwen3vl_4b_q6"
    return await _run("q6", lambda: VariantVLMService("caprl_qwen3vl_4b_q6"), "caption", request, priority="ingestion")


@app.post("/v1/qwen/verify")
async def verify(request: VerifyRequest, _: None = Depends(_authorize)):
    request.vlm_backend = "caprl_qwen3vl_4b_q6"
    return await _run("q6", lambda: VariantVLMService("caprl_qwen3vl_4b_q6"), "verify", request, priority="interactive_search")


@app.post("/v1/qwen/answer")
async def answer(request: AnswerRequest, _: None = Depends(_authorize)):
    # Compatibility endpoint: Video VQA also uses the single production VLM.
    request.vlm_backend = "caprl_qwen3vl_4b_q6"
    return await _run("q6", lambda: VariantVLMService("caprl_qwen3vl_4b_q6"), "answer", request, priority="vqa")


def _resolve_vlm_backend(backend: str, default_backend: str) -> str:
    return (backend or default_backend or "").strip()


def _vlm_worker_name(backend: str) -> str:
    resolved = _resolve_vlm_backend(backend, settings.CAPTION_PRIMARY_BACKEND)
    try:
        variant = get_variant(resolved)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if variant.runtime == "transformers_lfm":
        return "lfm3"
    if variant.backend == "qwen3_vl_8b_q4km":
        return "qwen8b"
    return "q6"


def _get_vlm_factory(backend: str) -> Callable[[], Any]:
    resolved = _resolve_vlm_backend(backend, settings.CAPTION_PRIMARY_BACKEND)
    variant = get_variant(resolved)
    if variant.runtime == "transformers_lfm":
        from inference_worker.lfm_service import LFM3VLService
        return lambda: LFM3VLService(resolved)
    return lambda: VariantVLMService(resolved)


@app.post("/v1/vlm/caption")
async def vlm_caption(request: CaptionRequest, _: None = Depends(_authorize)):
    request.vlm_backend = _resolve_vlm_backend(request.vlm_backend, settings.CAPTION_PRIMARY_BACKEND)
    name = _vlm_worker_name(request.vlm_backend)
    return await _run(name, _get_vlm_factory(request.vlm_backend), "caption", request, priority="ingestion")


@app.post("/v1/vlm/verify")
async def vlm_verify(request: VerifyRequest, _: None = Depends(_authorize)):
    request.vlm_backend = _resolve_vlm_backend(request.vlm_backend, settings.VLM_VERIFIER_BACKEND)
    name = _vlm_worker_name(request.vlm_backend)
    return await _run(name, _get_vlm_factory(request.vlm_backend), "verify", request, priority="interactive_search")


@app.post("/v1/vlm/answer")
async def vlm_answer(request: AnswerRequest, _: None = Depends(_authorize)):
    request.vlm_backend = _resolve_vlm_backend(request.vlm_backend, settings.VLM_VERIFIER_BACKEND)
    name = _vlm_worker_name(request.vlm_backend)
    return await _run(name, _get_vlm_factory(request.vlm_backend), "answer", request, priority="vqa")


@app.post("/v1/vlm/unload")
async def vlm_unload(request: VLMUnloadRequest, _: None = Depends(_authorize)):
    resolved = _resolve_vlm_backend(request.vlm_backend, settings.CAPTION_PRIMARY_BACKEND)
    name = _vlm_worker_name(resolved)
    model_manager.unload(name)
    return {"status": "unloaded", "backend": resolved, "model_state": model_manager.states.get(name, "unloaded")}


@app.post("/v1/yolo/track-chunk")
async def yolo_track_chunk(request: YoloTrackChunkRequest, _: None = Depends(_authorize)):
    return await _run("yolo", YoloTrackingService, "track_chunk", request, priority="ingestion")


@app.post("/v1/d1/triage-scenes")
async def d1_triage_scenes(request: D1TriageRequest, _: None = Depends(_authorize)):
    return await _run("d1", D1TriageService, "triage_scenes", request, priority="ingestion")


@app.post("/v1/d1/unload")
async def d1_unload(_: None = Depends(_authorize)):
    model_manager.unload("d1")
    return {"status": "unloaded", "backend": "d1_triage", "model_state": model_manager.states.get("d1", "unloaded")}


@app.post("/v1/sam/ground-video")
async def ground_video(request: GroundRequest, _: None = Depends(_authorize)):
    priority = "interactive_search" if request.request_source == "search" else "ingestion"
    return await _run("sam", SAM31Grounder, "ground", request, priority=priority)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("inference_worker.main:app", host="127.0.0.1", port=8011, reload=False)
