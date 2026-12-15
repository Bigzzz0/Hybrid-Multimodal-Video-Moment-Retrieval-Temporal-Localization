import os
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Sequence
from app.core.config import settings
from app.core.logger import logger

def compute_pixel_motion(prev_img: Optional[Image.Image], curr_img: Optional[Image.Image]) -> float:
    """
    Computes zero-overhead normalized absolute pixel difference energy between two PIL frames.
    Downsamples to 64x64 luminance grid for ultra-fast vector difference (<0.08ms per pair).
    """
    if prev_img is None or curr_img is None:
        return 0.0
    
    t1 = np.array(prev_img.convert('L').resize((64, 64)), dtype=np.float32)
    t2 = np.array(curr_img.convert('L').resize((64, 64)), dtype=np.float32)
    
    diff = np.mean(np.abs(t1 - t2)) / 255.0
    return float(diff)


def compute_motion_roi_box(
    frame_paths: Sequence[str],
    analysis_max_side: int = 320,
) -> Optional[list[float]]:
    """Estimate normalized [x1, y1, x2, y2] ROI around localized foreground motion, or None if calm/wide."""
    valid = [str(p) for p in (frame_paths or []) if p and os.path.exists(str(p))]
    if len(valid) < 2:
        return None
    if len(valid) > 4:
        step = (len(valid) - 1) / 3.0
        valid = [valid[round(i * step)] for i in range(4)]

    arrs: list[np.ndarray] = []
    target_size: Optional[tuple[int, int]] = None
    for path in valid:
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                if target_size is None:
                    w0, h0 = rgb.size
                    longest = max(1, w0, h0)
                    if longest > analysis_max_side:
                        scale = float(analysis_max_side) / float(longest)
                        target_size = (max(32, int(round(w0 * scale))), max(32, int(round(h0 * scale))))
                    else:
                        target_size = (max(32, w0), max(32, h0))
                if rgb.size != target_size:
                    rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
                arrs.append(np.asarray(rgb, dtype=np.float32))
        except Exception:
            continue

    if len(arrs) < 2:
        return None

    h, w = arrs[0].shape[:2]
    motion = np.zeros((h, w), dtype=np.float32)
    for i in range(1, len(arrs)):
        motion += np.mean(np.abs(arrs[i] - arrs[i - 1]), axis=2)
    motion /= float(len(arrs) - 1)

    # Zero out top/bottom OSD clock & camera banner strips so blinking digits never hijack the ROI.
    motion[: int(0.12 * h), :] = 0.0
    motion[int(0.90 * h) :, :] = 0.0

    thr = max(6.0, float(np.percentile(motion, 88)))
    ys, xs = np.where(motion >= thr)
    if len(xs) < max(20, int(0.001 * h * w)):
        return None

    nx1 = float(np.percentile(xs, 5)) / float(w)
    nx2 = float(np.percentile(xs, 95)) / float(w)
    ny1 = float(np.percentile(ys, 5)) / float(h)
    ny2 = float(np.percentile(ys, 95)) / float(h)

    half_w = max(0.225, 0.65 * max(0.01, nx2 - nx1))
    half_h = max(0.225, 0.65 * max(0.01, ny2 - ny1))
    cx = 0.5 * (nx1 + nx2)
    cy = 0.5 * (ny1 + ny2)
    x1 = max(0.0, cx - half_w)
    x2 = min(1.0, cx + half_w)
    y1 = max(0.0, cy - half_h)
    y2 = min(1.0, cy + half_h)
    if x2 <= x1 or y2 <= y1 or ((x2 - x1) * (y2 - y1)) >= 0.72:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]

class SSIMKeyframeFilter:
    """Adaptive Structural Similarity Index (SSIM) & Difference Filter for Keyframe Sampling."""

    def __init__(self, ssim_threshold: float = settings.SSIM_THRESHOLD):
        self.ssim_threshold = ssim_threshold

    @staticmethod
    def _compute_fast_difference(img1: Image.Image, img2: Image.Image) -> float:
        """Fast normalized luminance difference approximation of SSIM on 64x64 thumbnails."""
        return compute_pixel_motion(img1, img2)

    def filter_keyframes(
        self,
        frames: List[Image.Image],
        timestamps: List[float]
    ) -> Tuple[List[Image.Image], List[float]]:
        """
        Filters out visually redundant frames.
        Returns: (filtered_frames, filtered_timestamps)
        """
        if not frames:
            return [], []

        filtered_frames = [frames[0]]
        filtered_timestamps = [timestamps[0]]
        last_kept_frame = frames[0]

        for i in range(1, len(frames)):
            diff = self._compute_fast_difference(last_kept_frame, frames[i])
            time_gap = timestamps[i] - filtered_timestamps[-1]
            # If visual difference exceeds threshold OR maximum gap of 2.0s reached, keep frame
            if diff >= (1.0 - self.ssim_threshold) * 0.15 or time_gap >= 2.0:
                filtered_frames.append(frames[i])
                filtered_timestamps.append(timestamps[i])
                last_kept_frame = frames[i]

        logger.debug(f"Filtered keyframes from {len(frames)} -> {len(filtered_frames)} (kept {len(filtered_frames)/max(1, len(frames))*100:.1f}%)")
        return filtered_frames, filtered_timestamps
