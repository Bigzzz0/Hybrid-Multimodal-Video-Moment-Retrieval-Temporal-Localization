"""YOLO26n + ByteTrack chunked surveillance tracking service for Phase 1 ingestion."""

from __future__ import annotations

import gc
from typing import Any, List, Optional

import cv2

from app.core.config import settings
from app.core.logger import logger
from app.inference.contracts import (
    YoloKeypointSample,
    YoloTrackChunkRequest,
    YoloTrackChunkResponse,
)
from inference_worker.kinematics import (
    BAG_CLASS_IDS,
    PERSON_CLASS_ID,
    KinematicsConfig,
    TrackObservation,
    analyze_chunk_kinematics,
)


VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}


class YoloTrackingService:
    """Lightweight object & motion tracker running chunk-by-chunk inside the worker."""

    def __init__(self, model: Any = None, model_path: Optional[str] = None) -> None:
        self.model: Any = model
        self.model_path: str = str(model_path or settings.YOLO_MODEL_PATH)
        self._tail_observations: List[TrackObservation] = []
        self._last_video_path: Optional[str] = None
        self._last_chunk_end: float = 0.0
        self._kinematics_cfg = KinematicsConfig()

    def load(self) -> None:
        if self.model is not None:
            return
        import numpy as np
        import torch
        from ultralytics import YOLO

        model = YOLO(self.model_path)
        if settings.DEVICE == "cuda" and torch.cuda.is_available():
            model.to("cuda")
        # Warm up Tensor/CUDA kernel allocation on a tiny frame.
        model.predict(np.zeros((256, 384, 3), dtype=np.uint8), verbose=False)
        self.model = model
        logger.info("Loaded YOLO tracker weights: {}", self.model_path)

    def unload(self) -> None:
        self.model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _reset_tracker_state(self) -> None:
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        if trackers:
            for tracker in trackers:
                if hasattr(tracker, "reset"):
                    try:
                        tracker.reset()
                    except Exception:
                        pass

    def track_chunk(self, request: YoloTrackChunkRequest) -> YoloTrackChunkResponse:
        if self.model is None:
            self.load()

        cap = cv2.VideoCapture(request.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for YOLO chunk tracking: {request.video_path}")

        try:
            fps = max(1.0, float(cap.get(cv2.CAP_PROP_FPS) or 25.0))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            video_dur = total_frames / fps if total_frames > 0 else float(request.t_end)
            t_start = max(0.0, float(request.t_start))
            t_end = min(video_dur, max(t_start, float(request.t_end)))
            stride_sec = max(0.1, float(request.stride_sec))
            heartbeat_sec = max(0.5, float(request.heartbeat_sec))
            step_frames = max(1, int(round(fps * stride_sec)))

            if request.reset_tracker:
                self._reset_tracker_state()
                self._tail_observations = []
                self._last_video_path = None
                self._last_chunk_end = 0.0

            is_contiguous = (
                not request.reset_tracker
                and self._last_video_path == str(request.video_path)
                and abs(t_start - self._last_chunk_end) <= 1.0
            )
            tail_obs = (
                [o for o in self._tail_observations if (t_start - 15.0) <= o.t_sec < t_start]
                if is_contiguous
                else []
            )

            samples: List[YoloKeypointSample] = []
            observations: List[TrackObservation] = []
            seen_tracks: set[int] = set()
            frames_scanned = 0
            last_emitted = -1e9

            start_frame = int(round(t_start * fps))
            end_frame = min(max(0, total_frames - 1), int(round(t_end * fps))) if total_frames > 0 else start_frame
            use_grab = callable(getattr(cap, "grab", None)) and callable(getattr(cap, "retrieve", None))

            frame_idx = start_frame
            if use_grab:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            while frame_idx <= end_frame:
                if use_grab:
                    ok, bgr = cap.retrieve() if frames_scanned > 0 else cap.read()
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                t_sec = round(frame_idx / fps, 2)
                frames_scanned += 1

                results = self.model.track(
                    bgr,
                    persist=(frames_scanned > 1 or not request.reset_tracker),
                    tracker="bytetrack.yaml",
                    classes=list(request.classes),
                    conf=float(request.conf_threshold),
                    verbose=False,
                )
                person_count = 0
                vehicle_count = 0
                bag_count = 0
                active_ids: List[int] = []
                if results:
                    boxes = getattr(results[0], "boxes", None)
                    if boxes is not None and len(boxes) > 0:
                        cls_ids = boxes.cls.cpu().numpy().astype(int).tolist()
                        track_ids = (
                            boxes.id.cpu().numpy().astype(int).tolist()
                            if getattr(boxes, "id", None) is not None
                            else [-1] * len(cls_ids)
                        )
                        xywh_raw = getattr(boxes, "xywh", None)
                        xywh_list = (
                            xywh_raw.cpu().numpy().tolist() if xywh_raw is not None else [None] * len(cls_ids)
                        )
                        conf_raw = getattr(boxes, "conf", None)
                        conf_list = (
                            conf_raw.cpu().numpy().tolist() if conf_raw is not None else [1.0] * len(cls_ids)
                        )

                        for cid, tid, xywh, det_conf in zip(cls_ids, track_ids, xywh_list, conf_list):
                            if cid == PERSON_CLASS_ID:
                                person_count += 1
                            elif cid in VEHICLE_CLASS_IDS:
                                vehicle_count += 1
                            elif cid in BAG_CLASS_IDS and float(det_conf) >= self._kinematics_cfg.bag_min_conf:
                                bag_count += 1
                            if tid >= 0:
                                active_ids.append(tid)
                                seen_tracks.add(tid)
                                if xywh is not None and len(xywh) >= 4:
                                    observations.append(
                                        TrackObservation(
                                            t_sec=t_sec,
                                            cx=float(xywh[0]),
                                            cy=float(xywh[1]),
                                            w=float(xywh[2]),
                                            h=float(xywh[3]),
                                            cls_id=int(cid),
                                            conf=float(det_conf),
                                            track_id=int(tid),
                                        )
                                    )

                has_event = (person_count > 0) or (vehicle_count > 0) or (bag_count > 0)
                needs_heartbeat = (t_sec - last_emitted) >= heartbeat_sec
                if has_event or needs_heartbeat:
                    samples.append(
                        YoloKeypointSample(
                            timestamp_sec=t_sec,
                            reason="track_event" if has_event else "heartbeat",
                            person_count=person_count,
                            vehicle_count=vehicle_count,
                            bag_count=bag_count,
                            active_track_ids=active_ids,
                        )
                    )
                    last_emitted = t_sec

                next_frame = frame_idx + step_frames
                if use_grab and next_frame <= end_frame:
                    grab_ok = True
                    for _ in range(step_frames):
                        if not cap.grab():
                            grab_ok = False
                            break
                    if not grab_ok:
                        break
                frame_idx = next_frame

            combined_obs = [*tail_obs, *observations]
            effective_chunk_start = (
                min([o.t_sec for o in tail_obs] + [t_start])
                if tail_obs
                else t_start
            )
            kinematic_events, _ = analyze_chunk_kinematics(
                combined_obs,
                chunk_t_start=effective_chunk_start,
                config=self._kinematics_cfg,
            )
            # Keep only events active inside this chunk interval so tail-only past events aren't re-emitted.
            kinematic_events = [
                ev for ev in kinematic_events if float(ev.t_end) >= (t_start - 0.5)
            ]
            self._tail_observations = [
                o for o in combined_obs if o.t_sec >= (t_end - 15.0)
            ]
            self._last_video_path = str(request.video_path)
            self._last_chunk_end = t_end

            return YoloTrackChunkResponse(
                samples=samples,
                kinematic_events=kinematic_events,
                frames_scanned=frames_scanned,
                tracks_detected=len(seen_tracks),
                status="ok",
            )
        finally:
            cap.release()
