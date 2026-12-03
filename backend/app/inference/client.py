from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

from app.core.config import settings
from app.inference.contracts import (
    AnswerRequest,
    AnswerResponse,
    CaptionRequest,
    CaptionResponse,
    D1TriageRequest,
    D1TriageResponse,
    EmbedImagesRequest,
    EmbedTextRequest,
    EmbeddingResponse,
    GroundRequest,
    GroundResponse,
    VLMUnloadRequest,
    VLMUnloadResponse,
    VerifyRequest,
    VerifyResponse,
    YoloTrackChunkRequest,
    YoloTrackChunkResponse,
)
from app.inference.errors import (
    InferenceWorkerError,
    InferenceWorkerOOM,
    InferenceWorkerTimeout,
    InferenceWorkerUnavailable,
)


class InferenceWorkerClient:
    """Synchronous localhost client used by the existing sync pipeline."""

    def __init__(self) -> None:
        self.base_url = settings.INFERENCE_WORKER_URL.rstrip("/")

    @property
    def enabled(self) -> bool:
        return bool(settings.INFERENCE_WORKER_ENABLED)

    def _post(self, path: str, payload: Dict[str, Any], model: Any, timeout_sec: Optional[float] = None) -> Any:
        if not self.enabled:
            raise InferenceWorkerUnavailable("inference worker is disabled")
        headers = {}
        if settings.INFERENCE_WORKER_TOKEN:
            headers["X-Inference-Token"] = settings.INFERENCE_WORKER_TOKEN
        try:
            timeout = float(timeout_sec if timeout_sec is not None else settings.INFERENCE_REQUEST_TIMEOUT_SEC)
            with httpx.Client(timeout=max(0.1, timeout)) as client:
                response = client.post(f"{self.base_url}{path}", json=payload, headers=headers)
            if response.status_code == 503:
                raise InferenceWorkerUnavailable(response.text)
            if response.status_code == 408 or response.status_code == 504:
                raise InferenceWorkerTimeout(response.text)
            if response.status_code == 507:
                raise InferenceWorkerOOM(response.text)
            response.raise_for_status()
            return model.model_validate(response.json())
        except httpx.TimeoutException as exc:
            raise InferenceWorkerTimeout(str(exc)) from exc
        except httpx.ConnectError as exc:
            raise InferenceWorkerUnavailable(str(exc)) from exc
        except InferenceWorkerError:
            raise
        except httpx.HTTPError as exc:
            raise InferenceWorkerError(str(exc)) from exc

    def health(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"status": "disabled"}
        headers = {}
        if settings.INFERENCE_WORKER_TOKEN:
            headers["X-Inference-Token"] = settings.INFERENCE_WORKER_TOKEN
        try:
            with httpx.Client(timeout=3.0) as client:
                response = client.get(f"{self.base_url}/health", headers=headers)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            return {"status": "unavailable", "error": str(exc)}

    def caption(self, request: CaptionRequest) -> CaptionResponse:
        if not getattr(request, "vlm_backend", None):
            request.vlm_backend = settings.CAPTION_PRIMARY_BACKEND
        return self._post(
            "/v1/vlm/caption",
            request.model_dump(),
            CaptionResponse,
            timeout_sec=settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC,
        )

    def vlm_caption(self, request: CaptionRequest, timeout_sec: Optional[float] = None) -> CaptionResponse:
        if not getattr(request, "vlm_backend", None):
            request.vlm_backend = settings.CAPTION_PRIMARY_BACKEND
        effective_timeout = (
            timeout_sec if timeout_sec is not None else settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC
        )
        return self._post("/v1/vlm/caption", request.model_dump(), CaptionResponse, timeout_sec=effective_timeout)

    def embed_text(self, request: EmbedTextRequest) -> EmbeddingResponse:
        return self._post("/v1/siglip/embed-text", request.model_dump(), EmbeddingResponse)

    def embed_images(self, request: EmbedImagesRequest) -> EmbeddingResponse:
        return self._post("/v1/siglip/embed-images", request.model_dump(), EmbeddingResponse)

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        if not getattr(request, "vlm_backend", None):
            request.vlm_backend = settings.VLM_VERIFIER_BACKEND
        return self._post(
            "/v1/vlm/verify",
            request.model_dump(),
            VerifyResponse,
            timeout_sec=settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC,
        )

    def vlm_verify(self, request: VerifyRequest) -> VerifyResponse:
        if not getattr(request, "vlm_backend", None):
            request.vlm_backend = settings.VLM_VERIFIER_BACKEND
        return self._post(
            "/v1/vlm/verify",
            request.model_dump(),
            VerifyResponse,
            timeout_sec=settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC,
        )

    def vlm_unload(self, backend: str) -> VLMUnloadResponse:
        return self._post("/v1/vlm/unload", VLMUnloadRequest(vlm_backend=backend).model_dump(), VLMUnloadResponse)

    def answer(self, request: AnswerRequest) -> AnswerResponse:
        if not getattr(request, "vlm_backend", None):
            request.vlm_backend = settings.VLM_VERIFIER_BACKEND
        return self._post(
            "/v1/vlm/answer",
            request.model_dump(),
            AnswerResponse,
            timeout_sec=settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC,
        )

    def ground(self, request: GroundRequest, timeout_sec: Optional[float] = None) -> GroundResponse:
        return self._post("/v1/sam/ground-video", request.model_dump(), GroundResponse, timeout_sec=timeout_sec)

    def yolo_track_chunk(
        self, request: YoloTrackChunkRequest, timeout_sec: Optional[float] = None
    ) -> YoloTrackChunkResponse:
        effective_timeout = (
            timeout_sec if timeout_sec is not None else settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC
        )
        return self._post("/v1/yolo/track-chunk", request.model_dump(), YoloTrackChunkResponse, timeout_sec=effective_timeout)

    def d1_triage_scenes(
        self, request: D1TriageRequest, timeout_sec: Optional[float] = None
    ) -> D1TriageResponse:
        effective_timeout = (
            timeout_sec
            if timeout_sec is not None
            else max(240.0, float(settings.LLAMA_SERVER_REQUEST_TIMEOUT_SEC))
        )
        return self._post("/v1/d1/triage-scenes", request.model_dump(), D1TriageResponse, timeout_sec=effective_timeout)

    def d1_unload(self) -> VLMUnloadResponse:
        return self._post("/v1/d1/unload", {}, VLMUnloadResponse)


inference_client = InferenceWorkerClient()
