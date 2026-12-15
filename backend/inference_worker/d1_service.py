"""LiquidAI/d1-3B fast multi-image surveillance risk triage service."""

from __future__ import annotations

import gc
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from app.core.config import settings
from app.core.logger import logger
from app.inference.contracts import (
    D1SceneTriageResult,
    D1TriageRequest,
    D1TriageResponse,
)


TRIAGE_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "person_present": {
        "type": "noul",
        "instructions": "Is at least one person clearly visible in this surveillance scene?",
    },
    "vehicle_present": {
        "type": "noul",
        "instructions": "Is a car, motorcycle, bicycle, bus, or truck visible in this scene?",
    },
    "risk_score": {
        "type": "score",
        "instructions": "Rate the security risk or anomaly level of this surveillance camera sequence (hallway, lobby, shop, street, or entrance).",
        "criteria": [
            "0: Normal empty or quiet surveillance scene",
            "1: Routine walking, shopping, standing, chatting, or normal vehicle transit",
            "2: Unusual loitering/pacing, running indoors, peering into rooms/counters, or sudden crowding",
            "3: Suspicious door/locker/shelf or parked-vehicle tampering, crouching beside a parked bike/car to remove items, unattended bag drop, pocketing or concealing shop merchandise inside clothes/bags, or evasive hiding",
            "4: Clear emergency: person falling/collapsed, physical fighting/assault, robbery, weapon threat, fire, smoke, explosion, arson, or vandalism",
        ],
    },
    "behavior": {
        "type": "choice",
        "instructions": "What is the single primary observable activity in this clip?",
        "criteria": {
            "empty_corridor": "No active person or moving vehicle",
            "routine_activity": "Person walking, browsing, standing, or chatting normally",
            "vehicle_driving": "Car, truck, motorcycle, or bicycle moving along roadway",
            "loitering_pacing": "Person pacing back and forth or lingering aimlessly in one spot",
            "running_rushing": "Person running or rushing rapidly",
            "bending_picking_up": "Person bending down, crouching, placing/picking up items, or rummaging near the floor/bags/shelves",
            "falling_or_fighting": "Person falling/collapsed on the floor, hitting/kicking/fighting, pushing, or vandalizing property",
        },
    },
    "peering_or_tampering": {
        "type": "noul",
        "instructions": "Is anyone peering into doors/windows, prying locks, or crouching closely beside and tampering with shelves, lockers, equipment, or parked vehicles/motorcycles?",
    },
    "object_drop_or_theft": {
        "type": "noul",
        "instructions": "Is anyone leaving an unattended bag behind, stealthily pocketing/concealing merchandise inside clothing or bags, reaching behind a counter, or detaching items/bags from a parked vehicle/bike?",
    },
    "evasive_behavior": {
        "type": "noul",
        "instructions": "Is anyone ducking, hiding behind pillars or corners, fleeing rapidly, or glancing around nervously to avoid being seen?",
    },
    "physical_altercation": {
        "type": "noul",
        "instructions": "Is anyone hitting, kicking, pushing, wrestling, grabbing, or physically assaulting another person or vandalizing property?",
    },
    "weapon_or_threatening": {
        "type": "noul",
        "instructions": "Is anyone holding a weapon, pointing a dangerous object, cornering/intimidating someone, or raising hands in robbery/threat?",
    },
    "fire_smoke_or_explosion": {
        "type": "noul",
        "instructions": "Is there visible fire, flames, dense smoke, an explosion blast flash, sparks, or burning property or vehicles?",
    },
    "primary_color": {
        "type": "choice",
        "instructions": "What is the dominant color of clothing on the main person or body of the main vehicle?",
        "criteria": {
            "dark": "Black, dark grey, or dark navy",
            "white_light": "White, silver, beige, or light grey",
            "red_orange": "Red, maroon, or orange",
            "blue": "Blue or cyan",
            "green_yellow": "Green or yellow",
            "none": "No prominent person or vehicle",
        },
    },
}

ROUTINE_BEHAVIORS = frozenset({"empty", "empty_corridor", "walking_transit", "routine_activity", "standing_chatting", "vehicle_driving"})
ORTHOGONAL_FLAG_KEYS = (
    "peering_or_tampering",
    "object_drop_or_theft",
    "evasive_behavior",
    "physical_altercation",
    "weapon_or_threatening",
    "fire_smoke_or_explosion",
)
FLAG_HIGH_RISK_THRESHOLD = 0.55


class D1TriageService:
    """Zero-generation forward-pass triage classifier using 4 separate frames."""

    def __init__(self, model: Any = None, model_id: Optional[str] = None) -> None:
        self.model: Any = model
        self.model_id: str = str(model_id or settings.D1_MODEL_ID)

    @staticmethod
    def apply_windows_sdpa_guard() -> None:
        """Disable fused flash attention on Windows or builds without flash-attn support."""
        import torch

        needs_guard = (sys.platform == "win32") or (not hasattr(torch.ops.aten, "_flash_attention_forward"))
        if needs_guard:
            for mod_name, mod in list(sys.modules.items()):
                if "d1_hyphen_3B" in mod_name and hasattr(mod, "_fused"):
                    mod._fused = lambda q: False

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel

        device = "cuda" if settings.DEVICE == "cuda" and torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        token = settings.HF_TOKEN or None
        model = AutoModel.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            dtype=dtype,
            token=token,
        ).to(device).eval()
        self.apply_windows_sdpa_guard()
        self.model = model
        logger.info("Loaded LiquidAI d1 triage model: {} ({})", self.model_id, device)

    def unload(self) -> None:
        self.model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _validate_roi_box(roi_box: Optional[Sequence[float]]) -> Optional[tuple[float, float, float, float]]:
        """Validate normalized [x1, y1, x2, y2] ROI bounds in [0.0, 1.0]."""
        if roi_box is None or len(roi_box) != 4:
            return None
        try:
            x1, y1, x2, y2 = (float(v) for v in roi_box)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _load_separate_frames(
        frame_paths: List[str],
        max_width: int = 448,
        roi_box: Optional[Sequence[float]] = None,
    ) -> List[Image.Image]:
        """Open up to 4 separate RGB images (optionally cropped in RAM to roi_box) resized to <= 448px wide."""
        valid = [p for p in frame_paths if p and os.path.exists(p)]
        if len(valid) > 4:
            step = (len(valid) - 1) / 3.0
            valid = [valid[round(i * step)] for i in range(4)]
        norm_roi = D1TriageService._validate_roi_box(roi_box)
        images: List[Image.Image] = []
        for path in valid[:4]:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                if norm_roi is not None:
                    w, h = rgb.size
                    x1, y1, x2, y2 = norm_roi
                    left = max(0, min(w - 1, int(round(x1 * w))))
                    top = max(0, min(h - 1, int(round(y1 * h))))
                    right = max(left + 1, min(w, int(round(x2 * w))))
                    bottom = max(top + 1, min(h, int(round(y2 * h))))
                    rgb = rgb.crop((left, top, right, bottom))
                if rgb.width > max_width:
                    new_h = max(64, int(round(rgb.height * max_width / max(1, rgb.width))))
                    rgb = rgb.resize((max_width, new_h), Image.Resampling.BILINEAR)
                elif norm_roi is not None and rgb.width < 224:
                    scale = min(float(max_width) / max(1, rgb.width), 224.0 / max(1, rgb.width))
                    new_w = max(1, int(round(rgb.width * scale)))
                    new_h = max(64, int(round(rgb.height * scale)))
                    rgb = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
                else:
                    rgb = rgb.copy()
                images.append(rgb)
        return images

    @staticmethod
    def _normalize_risk_score(raw_score: float) -> float:
        # LiquidAI d1 score() returns expected level sum(i * p) across 0..4.
        return round(float(min(1.0, max(0.0, float(raw_score) / 4.0))), 4)

    def _run_batch(self, contexts: List[Dict[str, Any]], image_batches: List[List[Image.Image]]) -> List[Dict[str, Any]]:
        if len(contexts) > 1:
            batch_fn = getattr(self.model, "system_one_batch", None)
            if not callable(batch_fn) and hasattr(self.model, "engine"):
                batch_fn = getattr(self.model.engine, "system_one_batch", None)
            if callable(batch_fn):
                reqs = [(ctx, TRIAGE_QUESTIONS, imgs) for ctx, imgs in zip(contexts, image_batches)]
                try:
                    return list(batch_fn(reqs))
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    logger.warning("d1 micro-batch CUDA OOM (batch={}); falling back to sequential batch=1", len(reqs))
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
        return [
            self.model.system_one(ctx, TRIAGE_QUESTIONS, images=imgs)
            for ctx, imgs in zip(contexts, image_batches)
        ]

    @staticmethod
    def _compute_gated_kinematic_floor(
        kinematic_events: List[Dict[str, Any]],
        d1_risk: float,
        max_flag: float,
    ) -> float:
        floor = 0.0
        corroborated = (d1_risk >= 0.25) or (max_flag >= 0.40)
        for ev in kinematic_events or []:
            tag = str(ev.get("tag") or "")
            conf = float(ev.get("confidence", 0.0) or 0.0)
            if tag == "falling_collapsed" and conf >= 0.75:
                floor = max(floor, 0.75)
            elif tag == "unattended_bag_drop" and conf >= 0.75:
                floor = max(floor, 0.55)
            elif tag == "altercation_proximity_burst":
                if conf >= 0.72 or corroborated:
                    floor = max(floor, 0.55)
            elif tag in {"loitering_pacing", "running_rushing", "bending_picking_up"}:
                if conf >= 0.80 or corroborated:
                    floor = max(floor, 0.42)
        return floor

    def _build_result(
        self,
        scene: Any,
        out: Any,
        latency_ms: float,
        threshold: float,
    ) -> D1SceneTriageResult:
        answers = out.get("answers", {}) if isinstance(out, dict) else {}
        raw_risk = float(answers.get("risk_score", {}).get("score", 0.0))
        norm_risk = self._normalize_risk_score(raw_risk)
        person_prob = round(float(answers.get("person_present", {}).get("noul", 0.0)), 4)
        vehicle_prob = round(float(answers.get("vehicle_present", {}).get("noul", 0.0)), 4)
        behavior = str(answers.get("behavior", {}).get("choice", "empty_corridor") or "empty_corridor")
        color = str(answers.get("primary_color", {}).get("choice", "none") or "none")

        flags: Dict[str, float] = {
            key: round(float(answers.get(key, {}).get("noul", 0.0)), 4)
            for key in ORTHOGONAL_FLAG_KEYS
        }
        max_flag = max(flags.values(), default=0.0)
        kin_events = list(getattr(scene, "kinematic_events", None) or [])
        kin_floor = self._compute_gated_kinematic_floor(kin_events, norm_risk, max_flag)
        non_routine_floor = (
            0.40
            if (behavior and behavior not in ROUTINE_BEHAVIORS and (norm_risk >= 0.28 or max_flag >= 0.42))
            else 0.0
        )

        fused_risk = round(
            float(min(1.0, max(norm_risk, 0.85 * max_flag, kin_floor, non_routine_floor))),
            4,
        )

        action_tags: List[str] = []
        canonical_map = {
            "physical_altercation": "fighting_or_vandalism",
            "weapon_or_threatening": "fighting_or_vandalism",
            "altercation_proximity_burst": "fighting_or_vandalism",
            "fire_smoke_or_explosion": "fire_or_explosion",
        }
        if behavior and behavior not in ROUTINE_BEHAVIORS:
            action_tags.append(behavior)
        for key, prob in flags.items():
            if prob >= FLAG_HIGH_RISK_THRESHOLD:
                if key not in action_tags:
                    action_tags.append(key)
                mapped = canonical_map.get(key)
                if mapped and mapped not in action_tags:
                    action_tags.append(mapped)
        for ev in kin_events:
            tag = str(ev.get("tag") or "")
            if tag:
                if tag not in action_tags:
                    action_tags.append(tag)
                mapped = canonical_map.get(tag)
                if mapped and mapped not in action_tags:
                    action_tags.append(mapped)

        priority = "high_risk" if fused_risk >= threshold else "routine"
        return D1SceneTriageResult(
            scene_id=scene.scene_id,
            d1_risk_score=norm_risk,
            fused_risk_score=fused_risk,
            person_prob=person_prob,
            vehicle_prob=vehicle_prob,
            behavior_label=behavior,
            primary_color=color,
            caption_priority=priority,
            action_tags=action_tags,
            flags=flags,
            latency_ms=round(latency_ms, 2),
        )

    def triage_scenes(self, request: D1TriageRequest) -> D1TriageResponse:
        if self.model is None:
            self.load()

        threshold = float(settings.D1_RISK_THRESHOLD)
        batch_size = max(1, int(getattr(settings, "D1_TRIAGE_BATCH_SIZE", 2)))
        results_by_id: Dict[str, D1SceneTriageResult] = {}

        valid_entries: List[tuple[Any, List[Image.Image]]] = []
        for scene in request.scenes:
            imgs = self._load_separate_frames(
                scene.frame_paths,
                roi_box=getattr(scene, "roi_box", None),
            )
            if not imgs:
                results_by_id[scene.scene_id] = D1SceneTriageResult(
                    scene_id=scene.scene_id,
                    d1_risk_score=0.0,
                    fused_risk_score=0.0,
                    caption_priority="routine",
                    latency_ms=0.0,
                )
            else:
                valid_entries.append((scene, imgs))

        try:
            for start in range(0, len(valid_entries), batch_size):
                chunk = valid_entries[start : start + batch_size]
                contexts = []
                for sc, _ in chunk:
                    ctx: Dict[str, Any] = {
                        "scene_id": sc.scene_id,
                        "t_start": round(float(sc.t_start), 2),
                        "t_end": round(float(sc.t_end), 2),
                        "camera": "surveillance_cctv",
                    }
                    # Pass neutral numeric telemetry only (never pre-judged anomaly labels).
                    telemetry = getattr(sc, "kinematic_telemetry", None) or {}
                    if telemetry:
                        ctx["telemetry"] = {
                            str(k): v for k, v in telemetry.items() if isinstance(v, (int, float))
                        }
                    contexts.append(ctx)
                image_batches = [imgs for _, imgs in chunk]
                t0 = time.perf_counter()
                try:
                    outputs = self._run_batch(contexts, image_batches)
                finally:
                    for imgs in image_batches:
                        for im in imgs:
                            try:
                                im.close()
                            except Exception:
                                pass
                per_scene_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(chunk))
                for (sc, _), out in zip(chunk, outputs):
                    results_by_id[sc.scene_id] = self._build_result(sc, out, per_scene_ms, threshold)
        finally:
            for _, imgs in valid_entries:
                for im in imgs:
                    try:
                        im.close()
                    except Exception:
                        pass

        ordered_results = [results_by_id[sc.scene_id] for sc in request.scenes]
        return D1TriageResponse(
            results=ordered_results,
            model_id=self.model_id,
            status="ok",
        )
