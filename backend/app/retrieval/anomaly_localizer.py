"""Sub-scene temporal localization for high-risk anomaly scenes using stored SigLIP2 frame embeddings."""

from __future__ import annotations

from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.logger import logger

_ACTION_POSITIVE_PROMPTS: Dict[str, str] = {
    "falling_collapsed": "person falling down collapsed lying on the ground",
    "falling_or_fighting": "person falling down or people fighting pushing",
    "fighting_or_vandalism": "people fighting shoving punching or kicking",
    "physical_altercation": "people hitting pushing grabbing or fighting physically",
    "weapon_or_threatening": "person holding weapon or threatening someone with raised hands",
    "altercation_proximity_burst": "people grappling struggling colliding aggressively",
    "unattended_bag_drop": "unattended backpack or bag left alone on the floor",
    "peering_or_tampering": "person peering through door window or tampering with handle",
    "object_drop_or_theft": "person rummaging bag or carrying away equipment",
    "evasive_behavior": "person hiding ducking behind pillar or corner",
    "fire_or_explosion": "fire flames smoke plume explosion blast flash or burning object",
    "fire_smoke_or_explosion": "fire flames dense smoke explosion blast or burning vehicle",
    "loitering_pacing": "person pacing back and forth or loitering suspiciously",
    "running_rushing": "person running fast down corridor or street",
    "bending_picking_up": "person crouching bending down picking up object from floor",
}

_NORMAL_BASELINE_PROMPT = "person walking calmly or quiet empty surveillance scene"

_TEXT_VEC_CACHE: Dict[str, np.ndarray] = {}
_SCENE_LOC_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_CACHE_LOCK = Lock()


def _encode_unit(text: str) -> Optional[np.ndarray]:
    with _CACHE_LOCK:
        cached = _TEXT_VEC_CACHE.get(text)
    if cached is not None:
        return cached
    try:
        from app.retrieval.search_engine import search_engine

        raw = search_engine.text_encoder.encode_texts([text], release_after=False)
        if not raw:
            return None
        vec = np.asarray(raw[0], dtype=np.float32)
        vec /= max(1e-8, float(np.linalg.norm(vec)))
        with _CACHE_LOCK:
            _TEXT_VEC_CACHE[text] = vec
        return vec
    except Exception as exc:
        logger.debug(f"Anomaly text encoding skipped: {exc}")
        return None


def invalidate_video_localization(video_id: str) -> None:
    with _CACHE_LOCK:
        stale = [k for k in _SCENE_LOC_CACHE if k[0] == video_id]
        for k in stale:
            _SCENE_LOC_CACHE.pop(k, None)


def localize_scene_subwindow(
    *,
    video_id: str,
    scene_id: str,
    t_start: float,
    t_end: float,
    action_tags: Sequence[str],
    vlm_reason: str,
    scene_frames: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Estimate the tightest [focus_t_start, focus_t_end], peak_t, and dense timeline_points
    inside an anomaly scene using already-persisted SigLIP2 frame embeddings.
    """
    duration = float(t_end) - float(t_start)
    if duration <= 3.5 or len(scene_frames) < 3:
        return None

    clean_tags = [str(t).strip() for t in action_tags if str(t).strip()]
    cache_key = (str(video_id), str(scene_id), "|".join(clean_tags) + f"::{vlm_reason[:40]}")
    with _CACHE_LOCK:
        cached = _SCENE_LOC_CACHE.get(cache_key)
    if cached is not None:
        return cached

    valid = [
        f
        for f in scene_frames
        if f.get("siglip2_vector") is not None and len(f.get("siglip2_vector")) > 0
    ]
    if len(valid) < 3:
        return None

    valid_sorted = sorted(valid, key=lambda f: float(f.get("timestamp", 0.0)))
    ts_list = [float(f.get("timestamp", 0.0)) for f in valid_sorted]
    # Deduplicate identical frame timestamps (keep first/unique timestamps for interpolation)
    uniq_ts: List[float] = []
    uniq_vecs: List[Any] = []
    for f, t in zip(valid_sorted, ts_list):
        if not uniq_ts or abs(t - uniq_ts[-1]) > 1e-4:
            uniq_ts.append(t)
            uniq_vecs.append(f["siglip2_vector"])
    if len(uniq_ts) < 3:
        return None

    prompt_parts = [_ACTION_POSITIVE_PROMPTS[t] for t in clean_tags if t in _ACTION_POSITIVE_PROMPTS]
    if not prompt_parts and vlm_reason:
        prompt_parts = [vlm_reason.strip()]
    if not prompt_parts:
        return None

    pos_vec = _encode_unit(". ".join(prompt_parts[:2]))
    neg_vec = _encode_unit(_NORMAL_BASELINE_PROMPT)
    if pos_vec is None:
        return None

    mat = np.asarray(uniq_vecs, dtype=np.float32)
    if mat.shape[1] != pos_vec.shape[0]:
        return None
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)

    pos_sim = mat @ pos_vec
    if neg_vec is not None and neg_vec.shape[0] == mat.shape[1]:
        raw = pos_sim - 0.45 * (mat @ neg_vec)
    else:
        raw = pos_sim

    lo, hi = float(np.min(raw)), float(np.max(raw))
    if hi - lo < 0.008:
        return None

    norm = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    # Resample smoothly on 0.5s grid within [t_start, t_end]
    n_grid = max(6, min(120, int(np.ceil(duration / 0.5)) + 1))
    grid_t = np.linspace(float(t_start), float(t_end), n_grid)
    grid_s = np.interp(grid_t, np.asarray(uniq_ts, dtype=np.float32), norm)

    peak_idx = int(np.argmax(grid_s))
    peak_t = float(grid_t[peak_idx])

    # Expand contiguously around peak where relative score >= 0.42
    l_idx = peak_idx
    while l_idx > 0 and grid_s[l_idx - 1] >= 0.42:
        l_idx -= 1
    r_idx = peak_idx
    while r_idx + 1 < len(grid_s) and grid_s[r_idx + 1] >= 0.42:
        r_idx += 1

    focus_start = max(float(t_start), round(float(grid_t[l_idx]) - 0.25, 2))
    focus_end = min(float(t_end), round(float(grid_t[r_idx]) + 0.5, 2))
    if focus_end - focus_start < 1.5:
        focus_start = max(float(t_start), round(peak_t - 1.0, 2))
        focus_end = min(float(t_end), round(peak_t + 1.5, 2))

    result = {
        "focus_t_start": round(focus_start, 2),
        "focus_t_end": round(focus_end, 2),
        "peak_t": round(peak_t, 2),
        "timeline_points": [
            {"t": round(float(t), 2), "score": round(float(s), 4)}
            for t, s in zip(grid_t, grid_s)
        ],
    }
    with _CACHE_LOCK:
        _SCENE_LOC_CACHE[cache_key] = result
    return result
