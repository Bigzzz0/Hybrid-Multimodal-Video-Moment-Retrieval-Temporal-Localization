"""Allow-listed production VLM runtime.

Production uses one local multimodal model for both stored captions and
Accurate verification. The old Qwen3-VL-2B runtime is intentionally not
registered here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class VLMVariant:
    backend: str
    label: str
    model_id: str
    revision: str
    runtime: str
    input_mode: str
    quantization: str
    model_file: str = ""
    mmproj_file: str = ""
    research_only: bool = False
    enabled: bool = True
    server_port: int = 18100
    vram_budget_mb: int = 7500
    ctx_size: int = 6144

    def public_dict(self) -> dict:
        data = asdict(self)
        data["model_file"] = self.model_file or None
        data["mmproj_file"] = self.mmproj_file or None
        return data


_VARIANTS: Dict[str, VLMVariant] = {
    "caprl_qwen3vl_4b_q6": VLMVariant(
        backend="caprl_qwen3vl_4b_q6",
        label="CapRL-Qwen3VL-4B Q6",
        model_id="internlm/CapRL-Qwen3VL-4B-GGUF",
        revision="922d08bb6257875336aa138616c74902f736099c",
        runtime="llama_cpp",
        input_mode="frames",
        quantization="Q6_K",
        model_file="CapRL-Qwen3VL-4B-q6_k.gguf",
        mmproj_file="CapRL-Qwen3VL-4B-mmproj-Q8_0.gguf",
        research_only=True,
        server_port=18101,
        vram_budget_mb=7400,
        ctx_size=6144,
    ),
    "qwen3_vl_8b_q4km": VLMVariant(
        backend="qwen3_vl_8b_q4km",
        label="Qwen3-VL-8B-Instruct Q4_K_M",
        model_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        revision="main",
        runtime="llama_cpp",
        input_mode="frames",
        quantization="Q4_K_M",
        model_file="Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        mmproj_file="mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        research_only=False,
        enabled=True,
        server_port=18102,
        vram_budget_mb=8912,
        ctx_size=6144,
    ),
    "lfm3_vl_2b": VLMVariant(
        backend="lfm3_vl_2b",
        label="LFM3-VL-2B (Liquid AI)",
        model_id="LiquidAI/LFM3-VL-2B",
        revision="main",
        runtime="transformers_lfm",
        input_mode="frames",
        quantization="4bit_nf4",
        research_only=False,
        enabled=True,
        server_port=18103,
        vram_budget_mb=4500,
        ctx_size=4096,
    ),
}


def all_variants() -> List[VLMVariant]:
    return list(_VARIANTS.values())


def get_variant(backend: Optional[str]) -> VLMVariant:
    key = (backend or "caprl_qwen3vl_4b_q6").strip().lower()
    if key not in _VARIANTS:
        raise ValueError(f"unsupported VLM backend: {backend}")
    variant = _VARIANTS[key]
    if not variant.enabled:
        raise ValueError(f"VLM backend is disabled: {key}")
    return variant


def is_supported_backend(backend: Optional[str]) -> bool:
    try:
        get_variant(backend)
        return True
    except ValueError:
        return False
