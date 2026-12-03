import os
from pathlib import Path
from typing import Optional

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
env_file = BASE_DIR / ".env"

# Safe .env loader
try:
    from dotenv import load_dotenv
    load_dotenv(env_file)
except ImportError:
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:
    from pydantic import BaseModel as BaseSettings
    SettingsConfigDict = None

try:
    import torch
    _DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    _DEFAULT_DEVICE = "cpu"

class Settings(BaseSettings):
    RETRIEVAL_BACKEND: str = os.environ.get("RETRIEVAL_BACKEND", "siglip2")
    # App Settings
    PROJECT_NAME: str = "Pure-Visual Video Moment Retrieval"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = True
    
    # Base Directories
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_VIDEOS_DIR: Path = DATA_DIR / "raw_videos"
    KEYFRAMES_DIR: Path = DATA_DIR / "keyframes"
    LANCEDB_DIR: Path = DATA_DIR / "lancedb"
    
    # Authentication & API Keys
    HF_TOKEN: Optional[str] = os.environ.get("HF_TOKEN", None)
    
    # Model Configurations
    # Index v2 is deliberately tied to the NaFlex checkpoint.  Keeping the
    # contract here lets the database layer reject stale vectors early.
    SIGLIP2_MODEL_ID: str = os.environ.get("SIGLIP2_MODEL_ID", "google/siglip2-base-patch16-naflex")
    VISUAL_INDEX_VERSION: str = os.environ.get("VISUAL_INDEX_VERSION", "v2")
    SIGLIP2_EMBEDDING_DIM: int = int(
        os.environ.get(
            "SIGLIP2_EMBEDDING_DIM",
            "1152" if "so400m" in os.environ.get("SIGLIP2_MODEL_ID", "").lower() else "768",
        )
    )
    SIGLIP2_EMBEDDING_VERSION: str = "siglip2-naflex-v2"
    # Compatibility names retained for old persisted rows/API clients. The
    # production runtime is CapRL Q6; no Qwen3-VL-2B model is loaded.
    QWEN_VL_MODEL_ID: str = os.environ.get("QWEN_VL_MODEL_ID", "internlm/CapRL-Qwen3VL-4B-GGUF")
    QWEN_VL_MODEL_REVISION: str = os.environ.get("QWEN_VL_MODEL_REVISION", "922d08bb6257875336aa138616c74902f736099c")
    LFM_MODEL_ID: str = os.environ.get("LFM_MODEL_ID", "LiquidAI/LFM3-VL-2B")
    LFM_MODEL_REVISION: str = os.environ.get("LFM_MODEL_REVISION", "main")
    LFM_QUANTIZATION: str = os.environ.get("LFM_QUANTIZATION", "4bit_nf4")
    SAM_MODEL_ID: str = os.environ.get("SAM_MODEL_ID", "facebook/sam3.1")
    ENABLE_SAM_GROUNDING: bool = os.environ.get("ENABLE_SAM_GROUNDING", "false").lower() in {"1", "true", "yes"}
    CAPTION_VERSION: str = os.environ.get("CAPTION_VERSION", "qwen3vl8b-scene-caption-v1")
    CAPTION_PRIMARY_BACKEND: str = os.environ.get("CAPTION_PRIMARY_BACKEND", "qwen3_vl_8b_q4km")
    CAPTION_FALLBACK_BACKEND: str = os.environ.get("CAPTION_FALLBACK_BACKEND", "caprl_qwen3vl_4b_q6")
    VLM_VERIFIER_BACKEND: str = os.environ.get("VLM_VERIFIER_BACKEND", "qwen3_vl_8b_q4km")
    CAPTION_ARTIFACT_VERSION: str = os.environ.get("CAPTION_ARTIFACT_VERSION", "qwen3vl8b-scene-caption-v1")
    CAPTION_PROMPT_VERSION: str = os.environ.get("CAPTION_PROMPT_VERSION", "pure-visual-caption-v1")
    CAPTION_MAX_FRAMES_PER_SCENE: int = int(os.environ.get("CAPTION_MAX_FRAMES_PER_SCENE", "4"))
    CAPTION_RETRY_FRAMES: int = int(os.environ.get("CAPTION_RETRY_FRAMES", "2"))
    # CapRL Q6 can be verbose on multi-frame scenes. Keep enough headroom for
    # a complete JSON object while the prompt below constrains each field.
    CAPTION_MAX_NEW_TOKENS: int = int(os.environ.get("CAPTION_MAX_NEW_TOKENS", "384"))
    VLM_ARTIFACT_VERSION: str = os.environ.get("VLM_ARTIFACT_VERSION", os.environ.get("CAPTION_ARTIFACT_VERSION", "qwen3vl8b-scene-caption-v1"))
    VLM_CAPTION_MAX_NEW_TOKENS: int = int(os.environ.get("VLM_CAPTION_MAX_NEW_TOKENS", "256"))
    VLM_JSON_REPAIR_MAX_NEW_TOKENS: int = int(os.environ.get("VLM_JSON_REPAIR_MAX_NEW_TOKENS", "256"))
    LLAMA_CPP_PATH: str = os.environ.get("LLAMA_CPP_PATH", "")
    VLM_GGUF_DIR: str = os.environ.get("VLM_GGUF_DIR", "")
    VLM_LLAMA_CTX_SIZE: int = int(os.environ.get("VLM_LLAMA_CTX_SIZE", "6144"))
    LLAMA_SERVER_REQUEST_TIMEOUT_SEC: float = float(os.environ.get("LLAMA_SERVER_REQUEST_TIMEOUT_SEC", "120.0"))
    Q6_STARTUP_TIMEOUT_SEC: float = float(os.environ.get("Q6_STARTUP_TIMEOUT_SEC", "180"))
    VLM_VIDEO_USE_CONTAINER: bool = os.environ.get("VLM_VIDEO_USE_CONTAINER", "false").lower() in {"1", "true", "yes"}
    GROUNDING_VERSION: str = os.environ.get("GROUNDING_VERSION", "sam31-v1")

    # Hybrid Cascade CCTV Pipeline (YOLO26n+ByteTrack -> SigLIP2 -> d1-3B -> Qwen3-VL-8B)
    ENABLE_YOLO_TRACK_INGESTION: bool = os.environ.get("ENABLE_YOLO_TRACK_INGESTION", "true").lower() in {"1", "true", "yes"}
    YOLO_MODEL_PATH: str = os.environ.get("YOLO_MODEL_PATH", str(BASE_DIR / "models" / "yolo26n.pt"))
    YOLO_STRIDE_SEC: float = float(os.environ.get("YOLO_STRIDE_SEC", "0.25"))
    YOLO_CHUNK_SEC: float = float(os.environ.get("YOLO_CHUNK_SEC", "60.0"))
    YOLO_HEARTBEAT_SEC: float = float(os.environ.get("YOLO_HEARTBEAT_SEC", "4.0"))
    YOLO_CONF_THRESHOLD: float = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.25"))
    YOLO_TRACK_CLASSES: str = os.environ.get("YOLO_TRACK_CLASSES", "0,24,26,28,1,2,3,5,7")
    ENABLE_D1_TRIAGE: bool = os.environ.get("ENABLE_D1_TRIAGE", "true").lower() in {"1", "true", "yes"}
    D1_MODEL_ID: str = os.environ.get("D1_MODEL_ID", "LiquidAI/d1-3B")
    D1_RISK_THRESHOLD: float = float(os.environ.get("D1_RISK_THRESHOLD", "0.38"))
    D1_NEEDS_REVIEW_THRESHOLD: float = float(os.environ.get("D1_NEEDS_REVIEW_THRESHOLD", "0.50"))
    D1_SELECTIVE_CAPTION_ONLY: bool = os.environ.get("D1_SELECTIVE_CAPTION_ONLY", "true").lower() in {"1", "true", "yes"}
    D1_TRIAGE_BATCH_SIZE: int = int(os.environ.get("D1_TRIAGE_BATCH_SIZE", "2"))

    def yolo_track_class_ids(self) -> list[int]:
        ids = []
        for token in str(self.YOLO_TRACK_CLASSES or "").split(","):
            token = token.strip()
            if token.isdigit():
                ids.append(int(token))
        return ids or [0, 24, 26, 28, 1, 2, 3, 5, 7]

    # Optional local inference worker.  Keeping this opt-in preserves the
    # existing single-process development path while the worker environment
    # is installed separately for CUDA/SAM compatibility.
    INFERENCE_WORKER_ENABLED: bool = os.environ.get("INFERENCE_WORKER_ENABLED", "true").lower() in {"1", "true", "yes"}
    INFERENCE_WORKER_URL: str = os.environ.get("INFERENCE_WORKER_URL", "http://127.0.0.1:8011")
    INFERENCE_WORKER_TOKEN: Optional[str] = os.environ.get("INFERENCE_WORKER_TOKEN", None)
    INFERENCE_REQUEST_TIMEOUT_SEC: float = float(os.environ.get("INFERENCE_REQUEST_TIMEOUT_SEC", "35"))
    INFERENCE_WARMUP_QWEN: bool = os.environ.get("INFERENCE_WARMUP_QWEN", "false").lower() in {"1", "true", "yes"}
    MODEL_VRAM_BUDGET_MB: int = int(os.environ.get("MODEL_VRAM_BUDGET_MB", "11800"))
    SAM_COMPILE: bool = os.environ.get("SAM_COMPILE", "false").lower() in {"1", "true", "yes"}
    SAM_PRECOMPUTE_FPS: float = float(os.environ.get("SAM_PRECOMPUTE_FPS", "1"))
    SAM_SEARCH_FPS: float = float(os.environ.get("SAM_SEARCH_FPS", "4"))
    SAM_MAX_WINDOW_SEC: float = float(os.environ.get("SAM_MAX_WINDOW_SEC", "12"))
    SAM_MAX_FRAMES_PER_WINDOW: int = int(os.environ.get("SAM_MAX_FRAMES_PER_WINDOW", "48"))
    # SAM 3.1 has a materially longer cold start than the VLM on a 12 GB GPU.
    # Keep the normal Accurate budget for Qwen, but give object grounding its
    # own bounded budget and avoid spending it on several nearly identical
    # proposals during the first request.
    SAM_ACCURATE_MAX_SECONDS: float = float(os.environ.get("SAM_ACCURATE_MAX_SECONDS", "60"))
    SAM_SEARCH_TOP_K: int = int(os.environ.get("SAM_SEARCH_TOP_K", "2"))
    SAM_STRONG_SCORE_THRESHOLD: float = float(os.environ.get("SAM_STRONG_SCORE_THRESHOLD", "0.70"))
    QWEN_MAX_FRAMES_PER_CANDIDATE: int = int(os.environ.get("QWEN_MAX_FRAMES_PER_CANDIDATE", "4"))
    QWEN_VERIFY_MAX_NEW_TOKENS: int = int(os.environ.get("QWEN_VERIFY_MAX_NEW_TOKENS", "96"))
    ACCURATE_MAX_SECONDS: float = float(os.environ.get("ACCURATE_MAX_SECONDS", "60"))
    QWEN_FALLBACK_TOP_K: int = int(os.environ.get("QWEN_FALLBACK_TOP_K", "1"))
    QWEN_MIN_REMAINING_SECONDS: float = float(os.environ.get("QWEN_MIN_REMAINING_SECONDS", "12"))
    ACCURATE_VERIFY_TOP_K: int = int(os.environ.get("ACCURATE_VERIFY_TOP_K", "2"))
    ACCURATE_MIN_REMAINING_SECONDS: float = float(os.environ.get("ACCURATE_MIN_REMAINING_SECONDS", "12"))
    GROUNDING_ARTIFACTS_DIR: Path = DATA_DIR / "grounding"
    
    # Ingestion & Sampling Parameters
    DEVICE: str = os.environ.get("DEVICE", _DEFAULT_DEVICE)
    KEYFRAME_SAMPLE_INTERVAL_SEC: float = 1.0
    SSIM_THRESHOLD: float = 0.65
    MAX_FRAMES_PER_SCENE: int = 60
    MAX_SCENE_LEN_SEC: float = float(os.environ.get("MAX_SCENE_LEN_SEC", "30.0"))
    MIN_SCENE_LEN_SEC: float = float(os.environ.get("MIN_SCENE_LEN_SEC", "1.5"))
    
    # Retrieval & Temporal Localization Parameters
    DEFAULT_RRF_K: int = 60
    DEFAULT_WEIGHT_VISUAL: float = 0.80
    DEFAULT_WEIGHT_CAPTION: float = 0.20
    TEMPORAL_GAUSSIAN_SIGMA: float = float(os.environ.get("TEMPORAL_GAUSSIAN_SIGMA", "0.35"))
    BOUNDARY_Z_THRESHOLD: float = float(os.environ.get("BOUNDARY_Z_THRESHOLD", "0.30"))
    BOUNDARY_MIN_PEAK_DROP: float = float(os.environ.get("BOUNDARY_MIN_PEAK_DROP", "0.008"))
    ENABLE_TTA_ENSEMBLE: bool = True
    DEFAULT_SEARCH_PROFILE: str = os.environ.get("SEARCH_PROFILE", "fast")
    VLM_RERANK_MAX_SECONDS: float = float(os.environ.get("VLM_RERANK_MAX_SECONDS", os.environ.get("ACCURATE_MAX_SECONDS", "60")))
    VLM_MIN_FREE_VRAM_MB: int = 1024
    CALIBRATION_TEMPERATURE: float = 1.0
    CALIBRATION_ARTIFACT_PATH: Path = DATA_DIR / "calibration_v2.json"
    FUSION_ARTIFACT_PATH: Path = DATA_DIR / "fusion_v2.json"
    NO_MATCH_THRESHOLD: float = 0.50

    # ==============================================================================
    # Pure-visual retrieval parameters
    # ==============================================================================

    # Strategy 5: Two-Stage VLM Temporal Verification & Endpoint Snapping
    ENABLE_VLM_STAGE2_VERIFY: bool = True      # Accurate profile reranks the top three visual proposals
    VLM_VERIFY_TOP_K: int = int(os.environ.get("VLM_VERIFY_TOP_K", "2"))
    # Accurate mode is capped by ACCURATE_MAX_SECONDS; up to four frames are
    # sent per candidate when the remaining budget permits it.
    VLM_VERIFY_FRAMES_PER_MOMENT: int = int(os.environ.get("VLM_VERIFY_FRAMES_PER_MOMENT", "4"))

    # Gaussian Soft-NMS is applied after proposal generation.
    ENABLE_GAUSSIAN_SOFT_NMS: bool = True
    GAUSSIAN_SOFT_NMS_SIGMA: float = 0.40      # sigma_soft
    GAUSSIAN_SOFT_NMS_FLOOR: float = 0.05
    
    if SettingsConfigDict is not None:
        model_config = SettingsConfigDict(case_sensitive=True, env_file=".env", extra="ignore")
    else:
        class Config:
            case_sensitive = True
            env_file = ".env"
            extra = "ignore"

settings = Settings()

# Export HF token to environment for HuggingFace Hub and Transformers
if settings.HF_TOKEN:
    os.environ["HF_TOKEN"] = settings.HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = settings.HF_TOKEN

# Ensure directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
settings.KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)
settings.LANCEDB_DIR.mkdir(parents=True, exist_ok=True)
settings.GROUNDING_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
