from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field


class EmbedTextRequest(BaseModel):
    texts: List[str] = Field(default_factory=list)
    release_after: bool = False


class EmbedImagesRequest(BaseModel):
    frame_paths: List[str] = Field(default_factory=list)
    batch_size: int = 16


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]] = Field(default_factory=list)
    model_id: str = ""
    status: str = "unavailable"


class CaptionRequest(BaseModel):
    scene_id: str = ""
    frame_paths: List[str] = Field(default_factory=list)
    timestamps: List[float] = Field(default_factory=list)
    prompt: str = ""
    prompt_version: str = "classroom-caption-v1"
    max_new_tokens: int = 256
    vlm_backend: str = ""
    release_after: bool = False
    video_path: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    sample_fps: float = 2.0
    max_frames: int = 4
    frame_labels: List[str] = Field(default_factory=list)
    expect_confirmation: bool = False
    suspected_tags: List[str] = Field(default_factory=list)


class CaptionResponse(BaseModel):
    text: str = ""
    summary: str = ""
    people_count: Optional[int] = None
    objects: List[str] = Field(default_factory=list)
    attributes: List[str] = Field(default_factory=list)
    actions: List[str] = Field(default_factory=list)
    relations: List[str] = Field(default_factory=list)
    temporal_events: List[str] = Field(default_factory=list)
    uncertainty: List[str] = Field(default_factory=list)
    confirmed_anomaly: Optional[bool] = None
    action_tags: List[str] = Field(default_factory=list)
    confirmation_reason: str = ""
    model_id: str = ""
    status: str = "unavailable"
    vlm_backend: str = "caprl_qwen3vl_4b_q6"
    model_revision: str = ""
    quantization: str = ""
    input_mode: str = "frames"
    artifact_version: str = ""
    load_ms: float = 0.0
    inference_ms: float = 0.0
    json_valid: bool = False
    json_repaired: bool = False


class VerifyRequest(BaseModel):
    query: str
    frame_paths: List[str] = Field(default_factory=list)
    timestamps: List[float] = Field(default_factory=list)
    caption_hint: str = ""
    max_new_tokens: int = 96
    grounding_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    semantic_requirements: List[str] = Field(default_factory=list)
    release_after: bool = False
    vlm_backend: str = ""
    reference_frames: List[Dict[str, Any]] = Field(default_factory=list)
    scene_context: str = ""
    verification_mode: Literal["legacy", "temporal-v1", "behavior-v2", "open-anomaly-v1"] = "legacy"


class VerifyResponse(BaseModel):
    event_present: bool = False
    start_frame_index: int = 0
    end_frame_index: int = 0
    confidence: float = 0.0
    reason: str = ""
    raw_text: str = ""
    model_id: str = ""
    vlm_backend: str = "caprl_qwen3vl_4b_q6"
    model_revision: str = ""
    quantization: str = ""
    input_mode: str = "frames"
    artifact_version: str = ""


class AnswerRequest(BaseModel):
    question: str
    frame_paths: List[str] = Field(default_factory=list)
    timestamps: List[float] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    max_new_tokens: int = 256
    vlm_backend: str = ""


class AnswerResponse(BaseModel):
    answer: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    model_id: str = ""
    status: str = "unavailable"


class GroundRequest(BaseModel):
    video_path: str = ""
    video_fingerprint: str = ""
    frame_paths: List[str] = Field(default_factory=list)
    timestamps: List[float] = Field(default_factory=list)
    prompts: List[str] = Field(default_factory=list)
    fps: float = 4.0
    max_frames: int = 48
    request_source: str = "search"
    release_after: bool = False


class GroundObservation(BaseModel):
    timestamp: float
    bbox_xyxy: List[float] = Field(default_factory=list)
    score: float = 0.0
    mask_rle: Dict[str, Any] = Field(default_factory=dict)
    frame_width: int = 0
    frame_height: int = 0


class GroundTrack(BaseModel):
    track_id: str
    concept: str
    t_start: float
    t_end: float
    mean_score: float = 0.0
    max_score: float = 0.0
    observations: List[GroundObservation] = Field(default_factory=list)


class GroundResponse(BaseModel):
    tracks: List[GroundTrack] = Field(default_factory=list)
    model_id: str = ""
    grounding_version: str = ""
    cache_hit: bool = False
    status: str = "unavailable"


class VLMUnloadRequest(BaseModel):
    vlm_backend: str = ""


class VLMUnloadResponse(BaseModel):
    status: str = "unavailable"
    backend: str = ""
    model_state: str = "unloaded"


class YoloTrackChunkRequest(BaseModel):
    video_path: str
    t_start: float = 0.0
    t_end: float = 60.0
    stride_sec: float = 0.25
    heartbeat_sec: float = 4.0
    conf_threshold: float = 0.25
    classes: List[int] = Field(default_factory=lambda: [0, 24, 26, 28, 1, 2, 3, 5, 7])
    reset_tracker: bool = True


class YoloKeypointSample(BaseModel):
    timestamp_sec: float
    reason: str
    person_count: int = 0
    vehicle_count: int = 0
    bag_count: int = 0
    active_track_ids: List[int] = Field(default_factory=list)


class YoloKinematicEvent(BaseModel):
    tag: str
    t_start: float
    t_end: float
    peak_timestamp: float
    confidence: float = 0.0
    track_id: int = -1
    metrics: Dict[str, float] = Field(default_factory=dict)


class YoloTrackChunkResponse(BaseModel):
    samples: List[YoloKeypointSample] = Field(default_factory=list)
    kinematic_events: List[YoloKinematicEvent] = Field(default_factory=list)
    frames_scanned: int = 0
    tracks_detected: int = 0
    status: str = "ok"


class D1SceneTriageItem(BaseModel):
    scene_id: str
    t_start: float = 0.0
    t_end: float = 0.0
    frame_paths: List[str] = Field(default_factory=list)
    kinematic_telemetry: Dict[str, Any] = Field(default_factory=dict)
    kinematic_events: List[Dict[str, Any]] = Field(default_factory=list)
    roi_box: Optional[List[float]] = None


class D1TriageRequest(BaseModel):
    scenes: List[D1SceneTriageItem] = Field(default_factory=list)
    release_after: bool = False


class D1SceneTriageResult(BaseModel):
    scene_id: str
    d1_risk_score: float = 0.0
    fused_risk_score: float = 0.0
    person_prob: float = 0.0
    vehicle_prob: float = 0.0
    behavior_label: str = "empty_corridor"
    primary_color: str = "none"
    caption_priority: str = "routine"
    action_tags: List[str] = Field(default_factory=list)
    flags: Dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0


class D1TriageResponse(BaseModel):
    results: List[D1SceneTriageResult] = Field(default_factory=list)
    model_id: str = "LiquidAI/d1-3B"
    status: str = "ok"
