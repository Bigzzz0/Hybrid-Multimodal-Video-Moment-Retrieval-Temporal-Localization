from __future__ import annotations

import gc
import subprocess
import time
from typing import Any, Dict

from app.core.config import settings
from app.core.logger import logger


# Declarative VRAM mutual-exclusion policy for a 12 GB GPU.
# Heavyweight VLMs and SAM evict incompatible residents before loading;
# lightweight YOLO (~110 MB) can coexist with SigLIP (~780 MB) and d1-3B (~6.1 GB).
MODEL_CONFLICTS: Dict[str, tuple[str, ...]] = {
    "siglip": ("qwen8b", "q6", "sam", "d1"),
    "yolo": ("qwen8b", "q6", "sam"),
    "d1": ("qwen8b", "q6", "lfm3", "sam", "siglip"),
    "qwen8b": ("d1", "q6", "lfm3", "sam", "siglip", "yolo"),
    "q6": ("d1", "qwen8b", "lfm3", "sam", "siglip", "yolo"),
    "lfm3": ("d1", "qwen8b", "q6", "sam", "siglip"),
    "sam": ("d1", "qwen8b", "q6", "lfm3", "siglip", "yolo"),
}


class ModelManager:
    """Owns worker model lifecycle and exposes conservative VRAM telemetry."""

    def __init__(self) -> None:
        self.services: Dict[str, Any] = {}
        self.states: Dict[str, str] = {
            "siglip": "unloaded",
            "yolo": "unloaded",
            "d1": "unloaded",
            "q6": "unloaded",
            "qwen8b": "unloaded",
            "sam": "unloaded",
            "lfm3": "unloaded",
        }
        self.loaded_at: Dict[str, float] = {}
        self.current_model = ""
        self.current_task = ""
        self.cascade_stage = "idle"
        self.release_count = 0
        self.peak_vram_mb = 0.0
        self.timings: Dict[str, Dict[str, float]] = {}

    def _free_vram_mb(self) -> float:
        try:
            import torch
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                free_mb = float(free) / (1024 * 1024)
                if free_mb > 0:
                    return free_mb
        except Exception:
            pass
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
                check=True,
            )
            return float(result.stdout.strip().splitlines()[0].strip())
        except Exception:
            pass
        return 0.0

    def _used_vram_mb(self) -> float:
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                used_mb = max(0.0, float(total - free) / (1024 * 1024))
                if used_mb > 0:
                    return used_mb
        except Exception:
            pass
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
                check=True,
            )
            return float(result.stdout.strip().splitlines()[0].strip())
        except Exception:
            pass
        return 0.0

    def telemetry(self) -> Dict[str, Any]:
        used = self._used_vram_mb()
        self.peak_vram_mb = max(self.peak_vram_mb, used)
        return {
            "states": dict(self.states),
            "loaded_at": dict(self.loaded_at),
            "free_vram_mb": round(self._free_vram_mb(), 1),
            "used_vram_mb": round(used, 1),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "budget_mb": int(settings.MODEL_VRAM_BUDGET_MB),
            "current_model": self.current_model,
            "current_task": self.current_task,
            "cascade_stage": self.cascade_stage,
            "release_count": self.release_count,
            "timings_ms": dict(self.timings),
        }

    def get(self, name: str, factory):
        if name in self.services:
            self.states[name] = "ready"
            return self.services[name]
        # Enforce declarative VRAM conflict eviction on a 12 GB GPU before loading.
        for conflict in MODEL_CONFLICTS.get(name, ()):
            if conflict in self.services:
                self.unload(conflict)
        if self._free_vram_mb() and self._free_vram_mb() < float(settings.VLM_MIN_FREE_VRAM_MB):
            self.unload_inactive(except_name=name)
        self.states[name] = "loading"
        load_started = time.perf_counter()
        try:
            service = factory()
            service.load()
            self.services[name] = service
            self.loaded_at[name] = time.time()
            # Keep the newest requested model and evict older residents until
            # the physical VRAM budget is respected.  If a single model alone
            # exceeds the budget, fail this request instead of destabilizing
            # the worker process.
            if self._used_vram_mb() > float(settings.MODEL_VRAM_BUDGET_MB):
                for victim in sorted(self.loaded_at, key=self.loaded_at.get):
                    if victim != name and self._used_vram_mb() > float(settings.MODEL_VRAM_BUDGET_MB):
                        self.unload(victim)
            if self._used_vram_mb() > float(settings.MODEL_VRAM_BUDGET_MB):
                self.unload(name)
                raise RuntimeError(f"VRAM budget exceeded ({settings.MODEL_VRAM_BUDGET_MB} MB)")
            self.states[name] = "ready"
            self.timings.setdefault(name, {})["load_ms"] = round((time.perf_counter() - load_started) * 1000, 1)
            self.peak_vram_mb = max(self.peak_vram_mb, self._used_vram_mb())
            return service
        except Exception:
            self.states[name] = "error"
            raise

    def unload(self, name: str) -> None:
        unload_started = time.perf_counter()
        service = self.services.pop(name, None)
        if service is not None:
            try:
                service.unload()
            except Exception as exc:
                logger.debug("Worker model unload failed for {}: {}", name, exc)
        self.states[name] = "unloaded"
        self.loaded_at.pop(name, None)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.timings.setdefault(name, {})["unload_ms"] = round((time.perf_counter() - unload_started) * 1000, 1)
        if service is not None:
            self.release_count += 1

    def unload_inactive(self, except_name: str = "") -> None:
        for name in list(self.services):
            if name != except_name:
                self.unload(name)


model_manager = ModelManager()
