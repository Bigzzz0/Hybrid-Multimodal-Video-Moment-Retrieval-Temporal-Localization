import os
import shutil
import uuid
import datetime
import json
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Callable, Optional, Dict, Any
from app.core.config import settings
from app.core.logger import logger
from app.db.connection import db_manager
from app.pipeline.video_decoder import GPUVideoDecoder
from app.pipeline.scene_detector import AdaptiveSceneDetector
from app.pipeline.keyframe_filter import SSIMKeyframeFilter, compute_motion_roi_box, compute_pixel_motion
from app.pipeline.visual_encoder import SigLIP2VisualEncoder
from app.pipeline.dense_captioner import QwenVLDenseCaptioner
from app.retrieval.grounding import grounding_orchestrator
from app.retrieval.vlm_artifacts import vlm_artifact_store
from app.inference.vlm_registry import get_variant
from app.inference.contracts import CaptionRequest, CaptionResponse


def is_strong_triage_signal(triage_risk: float, max_flag: float) -> bool:
    """Return True when Stage-3 triage risk or peak flag crosses the strong-signal review threshold."""
    threshold = float(getattr(settings, "D1_NEEDS_REVIEW_THRESHOLD", 0.50))
    return float(triage_risk) >= threshold or float(max_flag) >= threshold


def compute_needs_review_fused_score(triage_risk: float) -> float:
    """Compute bounded [0.45, 0.68] fused risk score above D1_RISK_THRESHOLD for needs_review scenes."""
    floor = max(0.45, min(0.68, round(float(getattr(settings, "D1_RISK_THRESHOLD", 0.38)) + 0.02, 4)))
    return round(max(floor, min(0.68, float(triage_risk) * 0.75)), 4)


class ProgressiveIngestionManager:
    """Orchestrates Progressive Two-Phase Video Ingestion and Visual-Centric Feature Extraction."""

    def __init__(self):
        self.scene_detector = AdaptiveSceneDetector(
            min_scene_len_sec=getattr(settings, "MIN_SCENE_LEN_SEC", 1.5),
            max_scene_len_sec=getattr(settings, "MAX_SCENE_LEN_SEC", 30.0),
        )
        self.keyframe_filter = SSIMKeyframeFilter()
        self.visual_encoder = SigLIP2VisualEncoder()
        self.dense_captioner = QwenVLDenseCaptioner()
        self.cancelled_caption_jobs: set[str] = set()
        self.active_caption_jobs: set[str] = set()
        self._last_yolo_kinematic_events: list[dict[str, Any]] = []

    def is_caption_job_running(self, video_id: str) -> bool:
        """Check whether a caption generation thread is actively running for this video."""
        return str(video_id) in self.active_caption_jobs

    def cancel_caption_job(self, video_id: str) -> bool:
        """Cancel an in-progress caption job for video_id and unload the worker model."""
        vid = str(video_id)
        self.cancelled_caption_jobs.add(vid)
        self.active_caption_jobs.discard(vid)
        primary = get_variant(settings.CAPTION_PRIMARY_BACKEND)
        previous_metadata = vlm_artifact_store.metadata(vid, primary.backend) or {}
        active_version = str(previous_metadata.get("active_artifact_version") or "")
        expected_count = int(previous_metadata.get("expected_count", 0) or 0)
        completed_count = int(previous_metadata.get("completed_count", 0) or 0)
        fallback_count = int(previous_metadata.get("fallback_count", 0) or 0)
        started_at = str(previous_metadata.get("started_at") or "")

        vlm_artifact_store.set_metadata(
            vid,
            primary,
            expected_count,
            completed_count,
            "ready" if active_version else "cancelled",
            error_message="User cancelled caption generation",
            started_at=started_at,
            fallback_count=fallback_count,
            active_artifact_version=active_version,
            pending_artifact_version="",
            build_status="cancelled",
        )
        if settings.INFERENCE_WORKER_ENABLED:
            try:
                from app.inference.client import inference_client
                inference_client.vlm_unload(primary.backend)
            except Exception:
                pass
        return True

    def process_video_phase1(
        self,
        video_id: str,
        video_path: str,
        filename: str,
        progress_callback: Optional[Callable[[str, int, str, str, Dict[str, Any]], None]] = None
    ):
        """
        Phase 1: Fast Ingestion (~45-60s) - Makes video searchable immediately.
        Extracts visual keyframes and raw SigLIP 2 NaFlex embeddings into LanceDB.
        """
        logger.info(f"=== Starting Phase 1 Ingestion for Video ID: {video_id} ({filename}) ===")
        if progress_callback:
            progress_callback(video_id, 10, "Initializing Decord GPU Decoder & Metadata...", "decoding", {})

        # 1. Decode Video Metadata
        decoder = GPUVideoDecoder(video_path)
        fps = decoder.fps
        duration = decoder.duration_sec
        resolution = decoder.resolution
        total_frames = decoder.total_frames
        logger.info(f"Video specs: {duration:.2f}s, {fps:.1f} fps, {resolution}, {total_frames} frames")

        # 2. Scene Detection
        formatted_res = f"{resolution[0]}x{resolution[1]}" if isinstance(resolution, (tuple, list)) else str(resolution)
        if progress_callback:
            progress_callback(
                video_id, 20,
                "Detecting Scene Cuts (Adaptive Content Detection)...",
                "scene_detect",
                {
                    "duration_sec": duration,
                    "fps": fps,
                    "resolution": formatted_res,
                    "sub_percent": 0,
                    "current_frame": 0,
                    "total_frames": total_frames,
                    "current_sec": 0.0,
                    "cuts_found": 0,
                    "speed_fps": 0.0,
                }
            )

        def on_scene_detect_progress(metrics: Dict[str, Any]):
            if not progress_callback:
                return
            sub_pct = int(metrics.get("sub_percent", 0))
            master_pct = 20 + int((sub_pct / 100.0) * 15)
            curr_s = metrics.get("current_sec", 0.0)
            dur_s = metrics.get("duration_sec", duration)
            speed = metrics.get("speed_fps", 0.0)
            cuts = metrics.get("cuts_found", 0)
            curr_f = metrics.get("current_frame", 0)
            tot_f = metrics.get("total_frames", total_frames)
            msg = (
                f"Detecting Scene Cuts ({sub_pct}% • {curr_s:.0f}s/{dur_s:.0f}s "
                f"• {curr_f:,}/{tot_f:,} frames • {cuts} cuts • {speed:.0f} fps)"
            )
            progress_callback(video_id, master_pct, msg, "scene_detect", metrics)

        yolo_anchor_timestamps: list[float] = []
        self._last_yolo_kinematic_events = []
        scenes = []
        if settings.ENABLE_YOLO_TRACK_INGESTION and settings.INFERENCE_WORKER_ENABLED and duration > 0:
            try:
                scenes, yolo_anchor_timestamps = self._detect_scenes_with_yolo_chunks(
                    video_id=video_id,
                    video_path=video_path,
                    duration=duration,
                    progress_callback=progress_callback,
                )
            except Exception as exc:
                logger.warning(f"YOLO chunked scene detection fallback to AdaptiveSceneDetector: {exc}")
                scenes = []
                yolo_anchor_timestamps = []

        if not scenes:
            scenes = self.scene_detector.detect_scenes(
                video_path,
                on_progress=on_scene_detect_progress,
                resolution=formatted_res,
                fps=fps,
                duration_sec=duration,
                total_frames=total_frames,
            )

        if progress_callback:
            progress_callback(
                video_id, 35,
                f"Detected {len(scenes)} scenes. Sampling Keyframes with SSIM...",
                "keyframe_ssim",
                {"scene_count": len(scenes), "sub_percent": 0}
            )

        # 3. Keyframe Sampling & SSIM Filtering
        video_keyframe_dir = settings.KEYFRAMES_DIR / video_id
        video_keyframe_dir.mkdir(parents=True, exist_ok=True)

        scene_records = []
        frame_records = []
        all_sampled_images = []
        all_sampled_meta = []
        kinematics_by_scene: Dict[str, Dict[str, Any]] = {}
        total_scenes = max(1, len(scenes))

        for s_idx, (t_start, t_end) in enumerate(scenes):
            scene_id = str(uuid.uuid4())
            scene_duration = t_end - t_start
            scene_kin_events = [
                ev
                for ev in self._last_yolo_kinematic_events
                if float(ev.get("t_end", 0.0)) >= float(t_start)
                and float(ev.get("t_start", 0.0)) <= float(t_end)
            ]
            peak_timestamps = sorted(
                {
                    round(float(ev["peak_timestamp"]), 3)
                    for ev in scene_kin_events
                    if float(t_start) <= float(ev.get("peak_timestamp", -1.0)) <= float(t_end)
                }
            )
            kinematics_by_scene[scene_id] = {
                "events": scene_kin_events,
                "peak_timestamps": peak_timestamps,
                "summary": self._summarize_scene_kinematics(scene_kin_events),
            }

            # Keep scene boundaries and a strict <=1s visual gap. Static scenes
            # may later be compacted, but boundary/transition frames remain.
            sample_count = max(1, int(np.ceil(scene_duration / 1.0)) + 1)
            if scene_duration > 1.5:
                sample_count = max(3, sample_count)
            sample_count = min(settings.MAX_FRAMES_PER_SCENE, sample_count)
            base_timestamps = np.linspace(float(t_start), float(t_end), sample_count).tolist()
            # Merge mandatory YOLO track_event, kinematic peaks & <=4s heartbeat timestamps inside this scene.
            scene_yolo_ts = [ts for ts in yolo_anchor_timestamps if float(t_start) <= ts <= float(t_end)]
            if scene_yolo_ts or peak_timestamps:
                cap = max(sample_count, int(settings.MAX_FRAMES_PER_SCENE))
                mandatory_ts = {round(float(t_start), 3), round(float(t_end), 3)}
                if scene_duration > 1.5:
                    mandatory_ts.add(round(float((t_start + t_end) / 2.0), 3))
                mandatory_ts.update(peak_timestamps)
                all_candidates = sorted(
                    {round(float(x), 3) for x in [*base_timestamps, *scene_yolo_ts, *peak_timestamps]}
                )
                if len(all_candidates) <= cap:
                    sample_timestamps = all_candidates
                else:
                    optional_ts = [x for x in all_candidates if x not in mandatory_ts]
                    slots = max(0, cap - len(mandatory_ts))
                    if slots > 0 and optional_ts:
                        if len(optional_ts) > slots:
                            pick_idx = np.linspace(0, len(optional_ts) - 1, slots).round().astype(int).tolist()
                            kept_optional = [optional_ts[idx] for idx in sorted(set(pick_idx))]
                        else:
                            kept_optional = optional_ts
                    else:
                        kept_optional = []
                    sample_timestamps = sorted(mandatory_ts.union(kept_optional))
            else:
                sample_timestamps = base_timestamps
            sample_frame_indices = [int(ts * fps) for ts in sample_timestamps]

            raw_frames = decoder.get_batch_frames(sample_frame_indices)
            filtered_frames, filtered_ts = self.keyframe_filter.filter_keyframes(raw_frames, sample_timestamps)

            # SSIM filtering is allowed to remove redundant frames, but it must
            # never remove the temporal anchors required by the v2 contract or
            # kinematic peak frames detected by 4 FPS ByteTrack.
            mandatory_indices = [0, len(raw_frames) - 1]
            if scene_duration > 1.5:
                mandatory_indices.insert(1, len(raw_frames) // 2)
            if peak_timestamps:
                peak_set = set(peak_timestamps)
                for idx_ts, ts_val in enumerate(sample_timestamps):
                    if round(float(ts_val), 3) in peak_set and idx_ts not in mandatory_indices:
                        mandatory_indices.append(idx_ts)
            kept_timestamps = {round(float(ts), 6) for ts in filtered_ts}
            for mandatory_index in mandatory_indices:
                if not (0 <= mandatory_index < len(raw_frames)):
                    continue
                mandatory_ts = float(sample_timestamps[mandatory_index])
                if round(mandatory_ts, 6) not in kept_timestamps:
                    filtered_frames.append(raw_frames[mandatory_index])
                    filtered_ts.append(mandatory_ts)
                    kept_timestamps.add(round(mandatory_ts, 6))
            ordered = sorted(zip(filtered_ts, filtered_frames), key=lambda pair: pair[0])
            filtered_ts = [pair[0] for pair in ordered]
            filtered_frames = [pair[1] for pair in ordered]

            scene_records.append({
                "id": scene_id,
                "video_id": video_id,
                "scene_index": s_idx,
                "t_start": float(t_start),
                "t_end": float(t_end),
                "keyframe_count": len(filtered_frames),
                "caption": "",
                "caption_status": "unavailable",
                "transition_energy": 0.0,
                "embedding_model": settings.SIGLIP2_MODEL_ID,
                "caption_model": settings.QWEN_VL_MODEL_ID,
            })

            for frame_index, (f_img, f_ts) in enumerate(zip(filtered_frames, filtered_ts)):
                frame_id = str(uuid.uuid4())
                # Include scene/frame indices so adjacent scene endpoints at
                # the same timestamp never overwrite one another on disk.
                frame_filename = f"s{s_idx:04d}_f{frame_index:03d}_{f_ts:.2f}s.jpg"
                frame_save_path = video_keyframe_dir / frame_filename
                f_img.save(str(frame_save_path), "JPEG", quality=85)

                all_sampled_images.append(f_img)
                all_sampled_meta.append({
                    "id": frame_id,
                    "video_id": video_id,
                    "scene_id": scene_id,
                    "timestamp": float(f_ts),
                    "frame_path": str(frame_save_path),
                })

            if progress_callback and (s_idx % max(1, total_scenes // 15) == 0 or s_idx == total_scenes - 1):
                sub_pct = int(((s_idx + 1) / total_scenes) * 100)
                macro_pct = min(65, 35 + int(((s_idx + 1) / total_scenes) * 30))
                progress_callback(
                    video_id,
                    macro_pct,
                    f"Sampling Keyframes: Scene {s_idx + 1}/{total_scenes} ({sub_pct}%) • {len(all_sampled_images)} frames",
                    "keyframe_ssim",
                    {
                        "sub_percent": sub_pct,
                        "scene_idx": s_idx + 1,
                        "total_scenes": total_scenes,
                        "frame_count": len(all_sampled_images)
                    }
                )

        # Persist immutable Phase 1 -> Phase 2 kinematics handoff file.
        try:
            kinematics_path = video_keyframe_dir / "kinematics.json"
            tmp_path = video_keyframe_dir / "kinematics.json.tmp"
            payload = {
                "version": "v1",
                "video_id": str(video_id),
                "scenes": kinematics_by_scene,
            }
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp_path), str(kinematics_path))
        except Exception as kin_exc:
            logger.warning(f"Failed to write kinematics.json for {video_id}: {kin_exc}")

        # 4. SigLIP 2 Visual Embedding
        def siglip_sub_progress(macro_pct, msg, stg, details):
            if progress_callback:
                progress_callback(video_id, macro_pct, msg, stg, details)

        if settings.INFERENCE_WORKER_ENABLED:
            try:
                from app.inference.client import inference_client
                from app.inference.contracts import EmbedImagesRequest
                all_paths = [str(meta["frame_path"]) for meta in all_sampled_meta]
                embeddings = []
                embed_chunk_limit = 64
                for start_idx in range(0, len(all_paths), embed_chunk_limit):
                    batch_paths = all_paths[start_idx : start_idx + embed_chunk_limit]
                    embeddings_response = inference_client.embed_images(
                        EmbedImagesRequest(frame_paths=batch_paths, batch_size=16)
                    )
                    embeddings.extend(embeddings_response.embeddings)
                    if progress_callback and all_paths:
                        done_cnt = min(len(all_paths), start_idx + len(batch_paths))
                        pct = 65 + int((done_cnt / len(all_paths)) * 29)
                        progress_callback(
                            video_id,
                            pct,
                            f"SigLIP 2 worker embedded {done_cnt}/{len(all_paths)} frames",
                            "siglip2_embedding",
                            {"sub_percent": int((done_cnt / len(all_paths)) * 100)},
                        )
            except Exception as exc:
                logger.warning(f"SigLIP worker embedding fallback to local encoder: {exc}")
                embeddings = self.visual_encoder.encode_images(all_sampled_images, batch_size=16, progress_callback=siglip_sub_progress)
        else:
            embeddings = self.visual_encoder.encode_images(all_sampled_images, batch_size=16, progress_callback=siglip_sub_progress)
        
        # 5. Inter-Frame Pixel Motion Energy.  v2 stores the raw encoder output;
        # temporal context is applied at retrieval time so re-indexing is not
        # required when the proposal profile changes.
        # 5A. Compute Normalized Inter-Frame Pixel Motion
        pixel_motion_values = [0.0]
        for idx in range(1, len(all_sampled_images)):
            prev_sid = all_sampled_meta[idx - 1].get("scene_id")
            curr_sid = all_sampled_meta[idx].get("scene_id")
            if prev_sid != curr_sid:
                pixel_motion_values.append(0.0)
            else:
                p_mot = compute_pixel_motion(all_sampled_images[idx - 1], all_sampled_images[idx])
                pixel_motion_values.append(p_mot)

        if len(pixel_motion_values) > 1:
            p5 = float(np.percentile(pixel_motion_values, 5))
            p95 = float(np.percentile(pixel_motion_values, 95))
            denom = max(1e-6, p95 - p5)
            norm_pixel_motion = [float(np.clip((p - p5) / denom, 0.0, 1.0)) for p in pixel_motion_values]
        else:
            norm_pixel_motion = [0.0] * len(pixel_motion_values)

        for i, meta in enumerate(all_sampled_meta):
            emb_curr = np.array(embeddings[i], dtype=np.float32)
            meta["siglip2_vector"] = (emb_curr / (np.linalg.norm(emb_curr) + 1e-6)).tolist()
            meta["embedding_model"] = settings.SIGLIP2_MODEL_ID
            meta["embedding_version"] = settings.SIGLIP2_EMBEDDING_VERSION
            meta["transition_energy"] = norm_pixel_motion[i]
            frame_records.append(meta)

        # 6. Commit to the isolated visual index v2.
        if progress_callback:
            progress_callback(
                video_id, 92,
                f"Building LanceDB IVF-PQ Vector & Full-Text Indices ({len(frame_records)} frames)...",
                "lancedb_commit",
                {"frame_count": len(frame_records), "sub_percent": 80}
            )

        # Insert Video Metadata
        tbl_videos = db_manager.get_table("videos")
        video_record = {
            "id": video_id,
            "filename": filename,
            "filepath": str(video_path),
            "duration_sec": float(duration),
            "fps": float(fps),
            "resolution": resolution,
            "total_frames": int(total_frames),
            "ingestion_phase": "phase1_ready",
            "visual_index_version": settings.VISUAL_INDEX_VERSION,
            "embedding_model": settings.SIGLIP2_MODEL_ID,
            "created_at": datetime.datetime.now().isoformat()
        }
        try:
            names = set(tbl_videos.schema.names)
            video_record = {key: value for key, value in video_record.items() if key in names}
        except Exception:
            pass
        tbl_videos.add([video_record])

        # Insert Scenes
        if scene_records:
            tbl_scenes = db_manager.get_table("scenes_v2")
            tbl_scenes.add(scene_records)

        # Insert Frames
        if frame_records:
            tbl_frames = db_manager.get_table("video_frames_v2")
            tbl_frames.add(frame_records)
            db_manager.mark_visual_index_v2(video_id)

        # Create Indices
        db_manager.create_indices()

        if progress_callback:
            progress_callback(
                video_id, 100,
                f"Phase 1 Ready: Indexed {len(frame_records)} raw v2 visual keyframes. Instant Search is Active!",
                "complete",
                {"duration_sec": duration, "keyframes": len(frame_records)}
            )
        logger.info(f"Phase 1 Visual Ingestion Complete for {video_id}.")

    @staticmethod
    def _summarize_scene_kinematics(events: list[dict[str, Any]]) -> Dict[str, Any]:
        """Build neutral numeric kinematic telemetry for d1-3B context (no biased label words)."""
        if not events:
            return {}
        track_ids = sorted({int(ev.get("track_id", -1)) for ev in events if int(ev.get("track_id", -1)) >= 0})
        summary: Dict[str, Any] = {
            "event_count": len(events),
            "tracked_actors": len(track_ids),
        }
        max_speed = 0.0
        max_dwell = 0.0
        max_tortuosity = 0.0
        min_rel_h = 1.0
        max_bag_alone = 0.0
        max_hold = 0.0
        for ev in events:
            metrics = ev.get("metrics") or {}
            if not isinstance(metrics, dict):
                continue
            spd = metrics.get("peak_speed_bh_sec", metrics.get("speed_bh_per_sec"))
            if spd is not None:
                max_speed = max(max_speed, float(spd))
            if "dwell_sec" in metrics:
                max_dwell = max(max_dwell, float(metrics["dwell_sec"]))
            ratio = metrics.get("pacing_ratio", metrics.get("path_ratio"))
            if ratio is not None:
                max_tortuosity = max(max_tortuosity, float(ratio))
            if "min_rel_height" in metrics:
                min_rel_h = min(min_rel_h, float(metrics["min_rel_height"]))
            if "unattended_sec" in metrics:
                max_bag_alone = max(max_bag_alone, float(metrics["unattended_sec"]))
            if "hold_sec" in metrics:
                max_hold = max(max_hold, float(metrics["hold_sec"]))
        if max_speed > 0.0:
            summary["max_norm_speed"] = round(max_speed, 2)
        if max_dwell > 0.0:
            summary["max_dwell_sec"] = round(max_dwell, 1)
        if max_tortuosity > 0.0:
            summary["max_pacing_ratio"] = round(max_tortuosity, 2)
        if min_rel_h < 1.0:
            summary["min_rel_height"] = round(min_rel_h, 2)
        if max_bag_alone > 0.0:
            summary["unattended_bag_sec"] = round(max_bag_alone, 1)
        if max_hold > 0.0:
            summary["low_posture_hold_sec"] = round(max_hold, 1)
        return summary

    @staticmethod
    def _load_video_kinematics(video_id: str) -> Dict[str, Dict[str, Any]]:
        """Load immutable Phase 1 kinematics handoff JSON if present."""
        kin_path = settings.KEYFRAMES_DIR / str(video_id) / "kinematics.json"
        if not kin_path.exists():
            return {}
        try:
            data = json.loads(kin_path.read_text(encoding="utf-8"))
            scenes_map = data.get("scenes") if isinstance(data, dict) else None
            return scenes_map if isinstance(scenes_map, dict) else {}
        except Exception as exc:
            logger.warning(f"Failed to load kinematics.json for {video_id}: {exc}")
            return {}

    @staticmethod
    def _effective_triage_risk(triage: Any) -> float:
        """Read fused_risk_score with backward-compatible fallback to d1_risk_score."""
        if triage is None:
            return 1.0
        fused = getattr(triage, "fused_risk_score", None)
        d1_risk = float(getattr(triage, "d1_risk_score", 0.0) or 0.0)
        if fused is None:
            return d1_risk
        fused_val = float(fused)
        if fused_val == 0.0 and d1_risk > 0.0:
            return d1_risk
        return fused_val

    @staticmethod
    def _merge_chunk_kinematic_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate and merge matching (tag, track_id) events spanning adjacent chunk boundaries."""
        if not events:
            return []
        ordered = sorted(
            events,
            key=lambda ev: (
                str(ev.get("tag") or ""),
                int(ev.get("track_id", -1)),
                float(ev.get("t_start", 0.0)),
            ),
        )
        merged: list[dict[str, Any]] = []
        for ev in ordered:
            cur = dict(ev)
            if not merged:
                merged.append(cur)
                continue
            prev = merged[-1]
            same_key = (
                str(prev.get("tag") or "") == str(cur.get("tag") or "")
                and int(prev.get("track_id", -1)) == int(cur.get("track_id", -1))
                and int(cur.get("track_id", -1)) >= 0
            )
            overlaps_or_touches = float(cur.get("t_start", 0.0)) <= float(prev.get("t_end", 0.0)) + 1.0
            if same_key and overlaps_or_touches:
                prev["t_start"] = min(float(prev.get("t_start", 0.0)), float(cur.get("t_start", 0.0)))
                prev["t_end"] = max(float(prev.get("t_end", 0.0)), float(cur.get("t_end", 0.0)))
                if float(cur.get("confidence", 0.0)) > float(prev.get("confidence", 0.0)):
                    prev["confidence"] = float(cur.get("confidence", 0.0))
                    prev["peak_timestamp"] = float(cur.get("peak_timestamp", prev.get("peak_timestamp", 0.0)))
                    if cur.get("metrics"):
                        prev["metrics"] = dict(cur["metrics"])
            else:
                merged.append(cur)
        return sorted(merged, key=lambda ev: (float(ev.get("t_start", 0.0)), -float(ev.get("confidence", 0.0))))

    def _detect_scenes_with_yolo_chunks(
        self,
        video_id: str,
        video_path: str,
        duration: float,
        progress_callback: Optional[Callable[[str, int, str, str, Dict[str, Any]], None]] = None,
    ):
        """Chunk video into bounded intervals for ByteTrack detection + <=4s heartbeats."""
        from app.inference.client import inference_client
        from app.inference.contracts import YoloTrackChunkRequest

        chunk_sec = max(5.0, float(settings.YOLO_CHUNK_SEC))
        heartbeat_sec = max(0.5, float(settings.YOLO_HEARTBEAT_SEC))
        stride_sec = max(0.1, float(settings.YOLO_STRIDE_SEC))
        max_scene_len = float(getattr(settings, "MAX_SCENE_LEN_SEC", 30.0))
        min_scene_len = float(getattr(settings, "MIN_SCENE_LEN_SEC", 1.5))
        track_classes = settings.yolo_track_class_ids()

        all_samples = []
        all_kin_events: list[dict[str, Any]] = []
        self._last_yolo_kinematic_events = []
        chunk_start = 0.0
        chunk_idx = 0
        total_chunks = max(1, int(np.ceil(duration / chunk_sec)))
        while chunk_start < duration - 1e-3:
            chunk_end = min(duration, chunk_start + chunk_sec)
            resp = inference_client.yolo_track_chunk(
                YoloTrackChunkRequest(
                    video_path=str(video_path),
                    t_start=round(chunk_start, 2),
                    t_end=round(chunk_end, 2),
                    stride_sec=stride_sec,
                    heartbeat_sec=heartbeat_sec,
                    conf_threshold=float(settings.YOLO_CONF_THRESHOLD),
                    classes=track_classes,
                    reset_tracker=(chunk_idx == 0),
                )
            )
            all_samples.extend(getattr(resp, "samples", []) or [])
            for ev in getattr(resp, "kinematic_events", []) or []:
                if hasattr(ev, "model_dump"):
                    all_kin_events.append(ev.model_dump())
                elif isinstance(ev, dict):
                    all_kin_events.append(dict(ev))
            chunk_idx += 1
            if progress_callback:
                sub_pct = int((chunk_idx / total_chunks) * 100)
                macro_pct = 20 + int((sub_pct / 100.0) * 15)
                progress_callback(
                    video_id,
                    macro_pct,
                    f"YOLO26n Tracking Chunk {chunk_idx}/{total_chunks} ({chunk_end:.0f}s/{duration:.0f}s)",
                    "scene_detect",
                    {"sub_percent": sub_pct, "current_sec": round(chunk_end, 1), "duration_sec": round(duration, 1)},
                )
            chunk_start = chunk_end

        self._last_yolo_kinematic_events = self._merge_chunk_kinematic_events(all_kin_events)

        if not all_samples:
            return [], []

        anchor_ts = sorted({round(float(s.timestamp_sec), 2) for s in all_samples})
        active_ts = sorted({round(float(s.timestamp_sec), 2) for s in all_samples if s.reason == "track_event"})

        # Build event-aligned intervals around contiguous tracks, then tile full timeline.
        event_windows = []
        for ts in active_ts:
            if not event_windows or (ts - event_windows[-1][1]) > max(2.0, heartbeat_sec):
                event_windows.append([max(0.0, ts - 1.0), min(duration, ts + 1.0)])
            else:
                event_windows[-1][1] = min(duration, ts + 1.0)

        boundaries = {0.0, round(duration, 2)}
        for w_start, w_end in event_windows:
            boundaries.add(round(w_start, 2))
            boundaries.add(round(w_end, 2))
        pts = sorted(boundaries)

        scenes = []
        for a, b in zip(pts[:-1], pts[1:]):
            if (b - a) < min_scene_len and scenes:
                scenes[-1] = (scenes[-1][0], round(b, 2))
                continue
            scenes.append((round(a, 2), round(b, 2)))

        refined = []
        for s_start, s_end in scenes:
            span = s_end - s_start
            if span <= max_scene_len:
                refined.append((round(s_start, 2), round(s_end, 2)))
            else:
                n_chunks = int(np.ceil(span / max_scene_len))
                sub_dur = span / n_chunks
                for i in range(n_chunks):
                    c0 = s_start + i * sub_dur
                    c1 = s_start + (i + 1) * sub_dur if i < n_chunks - 1 else s_end
                    refined.append((round(c0, 2), round(c1, 2)))

        return refined or [(0.0, round(duration, 2))], anchor_ts

    def _build_d1_triage_v2_rows(
        self,
        video_id: str,
        scenes: list[dict],
        triage_by_scene: Dict[str, Any],
        kinematics_by_scene: Optional[Dict[str, Dict[str, Any]]] = None,
        vlm_updates: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        now = datetime.datetime.now().isoformat()
        scene_lookup = {str(s.get("id")): s for s in scenes}
        kin_map = kinematics_by_scene or {}
        updates = vlm_updates or {}
        rows: list[dict[str, Any]] = []
        for sid, r in triage_by_scene.items():
            sc = scene_lookup.get(str(sid), {})
            base_tags = list(getattr(r, "action_tags", []) or [])
            flags = dict(getattr(r, "flags", {}) or {})
            kin_payload = kin_map.get(str(sid), {})
            fused_risk = self._effective_triage_risk(r)
            vlm_status = "unverified"
            vlm_confirmed = False
            vlm_reason = ""
            if str(sid) in updates:
                upd = updates[str(sid)]
                vlm_status = str(upd.get("vlm_status", "unverified"))
                vlm_confirmed = bool(upd.get("vlm_confirmed", False))
                vlm_reason = str(upd.get("vlm_reason", "") or "")
                fused_risk = float(upd.get("fused_risk_score", fused_risk))
                merged_tags = list(upd.get("action_tags", base_tags))
            else:
                merged_tags = base_tags
            priority = "high_risk" if fused_risk >= float(settings.D1_RISK_THRESHOLD) else "routine"
            rows.append({
                "id": f"{video_id}:{sid}",
                "video_id": str(video_id),
                "scene_id": str(sid),
                "t_start": float(sc.get("t_start", 0.0)),
                "t_end": float(sc.get("t_end", 0.0)),
                "d1_risk_score": float(getattr(r, "d1_risk_score", 0.0) or 0.0),
                "person_prob": float(getattr(r, "person_prob", 0.0) or 0.0),
                "vehicle_prob": float(getattr(r, "vehicle_prob", 0.0) or 0.0),
                "behavior_label": str(getattr(r, "behavior_label", "empty_corridor") or "empty_corridor"),
                "primary_color": str(getattr(r, "primary_color", "none") or "none"),
                "caption_priority": priority,
                "model_id": settings.D1_MODEL_ID,
                "created_at": now,
                "action_tags_json": json.dumps(merged_tags, ensure_ascii=False),
                "flags_json": json.dumps(flags, ensure_ascii=False),
                "kinematics_json": json.dumps(kin_payload, ensure_ascii=False),
                "fused_risk_score": float(round(fused_risk, 4)),
                "vlm_status": vlm_status,
                "vlm_confirmed": vlm_confirmed,
                "vlm_reason": vlm_reason,
            })
        return rows

    def _persist_d1_triage_v2(self, video_id: str, rows: list[dict[str, Any]]) -> None:
        """Atomically replace d1_triage_v2 rows for video_id and clear stale v1 rows."""
        try:
            tbl = db_manager.get_table("d1_triage_v2")
            try:
                tbl.delete(f"video_id = '{video_id}'")
            except Exception:
                pass
            if rows:
                tbl.add(rows)
            try:
                db_manager.get_table("d1_triage_v1").delete(f"video_id = '{video_id}'")
            except Exception:
                pass
        except Exception as exc:
            logger.warning(f"Notice saving d1_triage_v2 rows for {video_id}: {exc}")

    def _run_d1_triage_stage(
        self,
        video_id: str,
        scenes: list[dict],
        choose_frames_fn,
        kinematics_by_scene: Optional[Dict[str, Dict[str, Any]]] = None,
        frames_by_scene: Optional[Dict[str, list[dict[str, Any]]]] = None,
    ) -> dict[str, Any]:
        """Score scenes (and active sub-windows) with LiquidAI/d1-3B, persist d1_triage_v2, and unload d1."""
        from app.inference.client import inference_client
        from app.inference.contracts import D1SceneTriageItem, D1TriageRequest

        kin_map = kinematics_by_scene or {}
        frames_map = frames_by_scene or {}
        triage_items = []
        subwindow_meta: Dict[str, tuple[str, float, float]] = {}
        scene_by_id: Dict[str, dict] = {}
        scene_rows_by_id: Dict[str, list[dict[str, Any]]] = {}
        telemetry_by_id: Dict[str, Dict[str, Any]] = {}
        kin_events_by_id: Dict[str, list[dict[str, Any]]] = {}
        subwindow_rows_by_id: Dict[str, list[dict[str, Any]]] = {}

        for scene in scenes:
            sid = str(scene.get("id"))
            t0 = float(scene.get("t_start", 0.0))
            t1 = float(scene.get("t_end", 0.0))
            duration = max(0.0, t1 - t0)
            scene_kin = kin_map.get(sid) or {}
            kin_events = list(scene_kin.get("events") or [])
            telemetry = dict(scene_kin.get("summary") or {})
            scene_by_id[sid] = scene
            telemetry_by_id[sid] = telemetry
            kin_events_by_id[sid] = kin_events

            paths, _ = choose_frames_fn(sid)
            if paths:
                triage_items.append(
                    D1SceneTriageItem(
                        scene_id=sid,
                        t_start=t0,
                        t_end=t1,
                        frame_paths=paths[:4],
                        kinematic_telemetry=telemetry,
                        kinematic_events=kin_events,
                    )
                )

            scene_rows = sorted(
                frames_map.get(sid) or [],
                key=lambda r: float(r.get("timestamp", 0.0)),
            )
            scene_rows_by_id[sid] = scene_rows
            tracked_actors = float(telemetry.get("tracked_actors", 0.0) or 0.0)
            max_intra_motion = max(
                (float(r.get("transition_energy", 0.0) or 0.0) for r in scene_rows),
                default=0.0,
            )
            if (
                duration > 7.0
                and len(scene_rows) >= 6
                and (bool(kin_events) or tracked_actors > 0.0 or max_intra_motion >= 0.15)
            ):
                cand_windows: list[tuple[int, float, int, float, float, list[dict[str, Any]]]] = []
                win_start = t0
                while win_start < t1 - 2.0:
                    win_end = min(t1, win_start + 6.0)
                    win_rows = [
                        r
                        for r in scene_rows
                        if (win_start - 0.1) <= float(r.get("timestamp", 0.0)) <= (win_end + 0.1)
                    ]
                    if len(win_rows) >= 3:
                        win_kin = [
                            ev
                            for ev in kin_events
                            if float(ev.get("t_end", 0.0)) >= win_start
                            and float(ev.get("t_start", 0.0)) <= win_end
                        ]
                        win_motion = max(
                            (float(r.get("transition_energy", 0.0) or 0.0) for r in win_rows),
                            default=0.0,
                        )
                        cand_windows.append(
                            (len(win_kin), win_motion, len(win_rows), win_start, win_end, win_rows)
                        )
                    if win_end >= t1:
                        break
                    win_start += 3.0

                if len(cand_windows) > 3:
                    cand_windows.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                    cand_windows = sorted(cand_windows[:3], key=lambda item: item[3])

                for w_idx, (_, _, _, w_start, w_end, w_rows) in enumerate(cand_windows):
                    w_id = f"{sid}__win_{w_idx}"
                    picks = np.linspace(0, len(w_rows) - 1, min(4, len(w_rows))).round().astype(int).tolist()
                    w_paths = [str(w_rows[idx]["frame_path"]) for idx in picks]
                    w_kin = [
                        ev
                        for ev in kin_events
                        if float(ev.get("t_end", 0.0)) >= w_start
                        and float(ev.get("t_start", 0.0)) <= w_end
                    ]
                    triage_items.append(
                        D1SceneTriageItem(
                            scene_id=w_id,
                            t_start=w_start,
                            t_end=w_end,
                            frame_paths=w_paths,
                            kinematic_telemetry=telemetry,
                            kinematic_events=w_kin,
                        )
                    )
                    subwindow_meta[w_id] = (sid, w_start, w_end)
                    subwindow_rows_by_id[w_id] = w_rows
        if not triage_items:
            return {}

        threshold = float(getattr(settings, "D1_RISK_THRESHOLD", 0.38))
        batch_size = 6
        triage_results = []
        by_scene: Dict[str, Any] = {}
        focus_windows: Dict[str, tuple[float, float]] = {}
        try:
            for start_idx in range(0, len(triage_items), batch_size):
                batch = triage_items[start_idx : start_idx + batch_size]
                resp = inference_client.d1_triage_scenes(
                    D1TriageRequest(scenes=batch, release_after=False)
                )
                triage_results.extend(resp.results)

            raw_by_id = {r.scene_id: r for r in triage_results}
            windows_by_parent: Dict[str, list[str]] = {}
            for w_id, (parent_sid, _, _) in subwindow_meta.items():
                windows_by_parent.setdefault(parent_sid, []).append(w_id)

            win_choice_by_scene: Dict[str, str] = {}
            for scene in scenes:
                sid = str(scene.get("id"))
                cands = []
                if sid in raw_by_id:
                    cands.append((sid, raw_by_id[sid]))
                for w_id in windows_by_parent.get(sid, []):
                    if w_id in raw_by_id:
                        cands.append((w_id, raw_by_id[w_id]))
                if not cands:
                    continue
                win_id, best_res = max(
                    cands,
                    key=lambda pair: float(getattr(pair[1], "fused_risk_score", 0.0) or 0.0),
                )
                win_choice_by_scene[sid] = win_id
                if win_id != sid and win_id in subwindow_meta:
                    _, fw_t0, fw_t1 = subwindow_meta[win_id]
                    focus_windows[sid] = (fw_t0, fw_t1)
                    by_scene[sid] = best_res.model_copy(update={"scene_id": sid})
                else:
                    by_scene[sid] = best_res

            # Pass B (Gated Motion-ROI): inspect subtle borderline scenes missed in full-FOV Pass A.
            max_roi_scenes = 12
            borderline: list[tuple[float, str]] = []
            for sid, best_res in by_scene.items():
                fused = float(getattr(best_res, "fused_risk_score", 0.0) or 0.0)
                person_prob = float(getattr(best_res, "person_prob", 0.0) or 0.0)
                max_flag = max((float(v) for v in (getattr(best_res, "flags", None) or {}).values()), default=0.0)
                if fused >= threshold or person_prob < 0.45:
                    continue
                if fused < 0.15 and max_flag < 0.15:
                    continue
                win_id = win_choice_by_scene.get(sid, sid)
                sc = scene_by_id[sid]
                sc_dur = max(0.0, float(sc.get("t_end", 0.0)) - float(sc.get("t_start", 0.0)))
                use_subwindow = win_id != sid and win_id in subwindow_rows_by_id and sc_dur > 18.0
                cand_rows = subwindow_rows_by_id.get(win_id) if use_subwindow else scene_rows_by_id.get(sid, [])
                if len(cand_rows or []) < 3:
                    continue
                borderline.append((fused, sid))

            borderline.sort(key=lambda pair: pair[0], reverse=True)
            pass_b_items = []
            for _, sid in borderline[:max_roi_scenes]:
                win_id = win_choice_by_scene.get(sid, sid)
                sc = scene_by_id[sid]
                sc_dur = max(0.0, float(sc.get("t_end", 0.0)) - float(sc.get("t_start", 0.0)))
                use_subwindow = win_id != sid and win_id in subwindow_meta and sc_dur > 18.0
                cand_rows = subwindow_rows_by_id.get(win_id) if use_subwindow else scene_rows_by_id.get(sid, [])
                cand_paths = [str(r.get("frame_path") or "") for r in cand_rows if r.get("frame_path")]
                roi_box = compute_motion_roi_box(cand_paths)
                if roi_box is None:
                    continue
                if use_subwindow:
                    _, w_t0, w_t1 = subwindow_meta[win_id]
                    picks = np.linspace(0, len(cand_paths) - 1, min(4, len(cand_paths))).round().astype(int).tolist()
                    item_paths = [cand_paths[idx] for idx in picks]
                    item_kin = [
                        ev for ev in kin_events_by_id.get(sid, [])
                        if float(ev.get("t_end", 0.0)) >= w_t0 and float(ev.get("t_start", 0.0)) <= w_t1
                    ]
                else:
                    w_t0 = float(sc.get("t_start", 0.0))
                    w_t1 = float(sc.get("t_end", 0.0))
                    item_paths = cand_paths
                    item_kin = kin_events_by_id.get(sid, [])
                pass_b_items.append(
                    D1SceneTriageItem(
                        scene_id=f"{sid}__roi",
                        t_start=w_t0,
                        t_end=w_t1,
                        frame_paths=item_paths,
                        kinematic_telemetry=telemetry_by_id.get(sid, {}),
                        kinematic_events=item_kin,
                        roi_box=roi_box,
                    )
                )

            if pass_b_items:
                roi_results = []
                for start_idx in range(0, len(pass_b_items), batch_size):
                    batch = pass_b_items[start_idx : start_idx + batch_size]
                    is_last = (start_idx + batch_size) >= len(pass_b_items)
                    resp = inference_client.d1_triage_scenes(
                        D1TriageRequest(scenes=batch, release_after=is_last)
                    )
                    roi_results.extend(resp.results)
                for roi_res in roi_results:
                    raw_sid = str(getattr(roi_res, "scene_id", ""))
                    if not raw_sid.endswith("__roi"):
                        continue
                    parent_sid = raw_sid[: -len("__roi")]
                    cur_res = by_scene.get(parent_sid)
                    if cur_res is None:
                        continue
                    if float(getattr(roi_res, "fused_risk_score", 0.0) or 0.0) > float(getattr(cur_res, "fused_risk_score", 0.0) or 0.0):
                        by_scene[parent_sid] = roi_res.model_copy(update={"scene_id": parent_sid})
        finally:
            try:
                inference_client.d1_unload()
            except Exception:
                pass

        if not hasattr(self, "_d1_focus_windows") or not isinstance(self._d1_focus_windows, dict):
            self._d1_focus_windows = {}
        self._d1_focus_windows[str(video_id)] = focus_windows

        rows = self._build_d1_triage_v2_rows(
            video_id=video_id,
            scenes=scenes,
            triage_by_scene=by_scene,
            kinematics_by_scene=kin_map,
        )
        self._persist_d1_triage_v2(video_id, rows)
        return by_scene

    def process_video_phase2_background(
        self,
        video_id: str,
        progress_callback: Optional[Callable[[str, int, str, str, Dict[str, Any]], None]] = None
    ):
        """
        Legacy phase 2 path retained for old data, but production uploads use
        ``process_video_primary_captions`` with CapRL Q6 artifacts below.
        """
        logger.info(f"=== Starting Phase 2 Background Captioning for Video ID: {video_id} ===")
        if progress_callback:
            progress_callback(video_id, 10, "Generating Qwen3-VL Dense Visual Captions (Background)...", "dense_visual_caption", {})

        try:
            from collections import defaultdict
            tbl_frames = db_manager.get_table("video_frames_v2")
            
            # Fetch frames for this video natively using PyArrow / LanceDB
            try:
                all_frames = tbl_frames.search().where(f"video_id = '{video_id}'").limit(5000).to_list()
            except Exception:
                all_frames = [r for r in tbl_frames.to_arrow().to_pylist() if r.get("video_id") == video_id]

            if not all_frames:
                return

            # Group frames by scene_id
            scenes_grouped = defaultdict(list)
            for f in all_frames:
                scenes_grouped[f.get("scene_id")].append(f)

            total_scene_groups = max(1, len(scenes_grouped))
            for s_idx, (scene_id, group) in enumerate(scenes_grouped.items()):
                group = sorted(group, key=lambda row: float(row.get("timestamp", 0.0)))
                frame_paths = [g.get("frame_path") for g in group if g.get("frame_path")]
                valid_paths = [str(fp) for fp in frame_paths if os.path.exists(str(fp))]
                images = []
                if settings.INFERENCE_WORKER_ENABLED:
                    timestamps = [float(g.get("timestamp", 0.0)) for g in group if g.get("frame_path") and os.path.exists(str(g.get("frame_path")))]
                    caption = self.dense_captioner.generate_scene_caption_from_paths(
                        valid_paths,
                        timestamps=timestamps,
                        max_frames=settings.QWEN_MAX_FRAMES_PER_CANDIDATE,
                    )
                else:
                    images = [Image.open(fp) for fp in valid_paths]
                    caption = self.dense_captioner.generate_scene_caption(images) if images else ""
                if valid_paths:
                    caption_status = "generated" if caption else getattr(self.dense_captioner, "last_status", "unavailable")
                    try:
                        db_manager.get_table("scenes_v2").update(
                            where=f"id = '{scene_id}'",
                            values={
                                "caption": caption,
                                "caption_status": caption_status,
                                "caption_model": settings.QWEN_VL_MODEL_ID if caption else "",
                            }
                        )
                    except Exception as up_err:
                        logger.debug(f"Update scene caption error: {up_err}")
                    try:
                        analysis_table = db_manager.get_table("scene_analysis_v1")
                        analysis_row = {
                            "scene_id": str(scene_id),
                            "video_id": str(video_id),
                            "caption_text": str(caption or ""),
                            "structured_json": json.dumps(getattr(self.dense_captioner, "last_structured", {}) or {}, ensure_ascii=False),
                            "model_id": settings.QWEN_VL_MODEL_ID,
                            "caption_version": settings.CAPTION_VERSION,
                            "prompt_version": "classroom-caption-v1",
                            "status": caption_status,
                            "created_at": datetime.datetime.now().isoformat(),
                        }
                        existing = analysis_table.search().where(f"scene_id = '{scene_id}'").limit(1).to_list()
                        if existing:
                            analysis_table.update(where=f"scene_id = '{scene_id}'", values=analysis_row)
                        else:
                            analysis_table.add([analysis_row])
                    except Exception as analysis_err:
                        logger.debug(f"Persist scene analysis error: {analysis_err}")
                for image in images:
                    try:
                        image.close()
                    except Exception:
                        pass

                if progress_callback:
                    sub_pct = int(((s_idx + 1) / total_scene_groups) * 100)
                    progress_callback(
                        video_id,
                        sub_pct,
                        f"Generating Qwen3-VL Action Captions: Scene {s_idx + 1}/{total_scene_groups} ({sub_pct}%)",
                        "dense_visual_caption",
                        {
                            "sub_percent": sub_pct,
                            "scene_idx": s_idx + 1,
                            "total_scenes": total_scene_groups
                        }
                    )

            # Update video phase status
            tbl_videos = db_manager.get_table("videos")
            tbl_videos.update(
                where=f"id = '{video_id}'",
                values={"ingestion_phase": "phase2_complete"}
            )
            
            # Refresh the scene-caption FTS index only after captions exist.
            try:
                db_manager.get_table("scenes_v2").create_fts_index("caption", replace=True)
            except Exception as fts_err:
                logger.debug(f"Caption FTS refresh deferred: {fts_err}")

            if progress_callback:
                progress_callback(video_id, 100, "Phase 2 Complete: Deep Action Captions Generated!", "complete", {})
            logger.info(f"Phase 2 Captioning Complete for {video_id}.")

        except Exception as e:
            logger.error(f"Error in Phase 2 background captioning: {e}")

    def process_video_primary_captions(
        self,
        video_id: str,
        progress_callback: Optional[Callable[[str, int, str, str, Dict[str, Any]], None]] = None,
        job_version: Optional[str] = None,
        max_frames_per_scene: Optional[int] = None,
        force: bool = False,
    ):
        """Create the active Q6 scene-caption version after Phase 1.

        CapRL Q6 remains resident for the whole video. A scene-level failure
        stays unresolved for a later resumable retry; it never switches to a
        second VLM silently.
        The old scene caption columns are left untouched until the new version
        has a complete artifact set.
        """
        from collections import defaultdict
        from app.inference.client import inference_client

        primary = get_variant(settings.CAPTION_PRIMARY_BACKEND)
        fallback_backend = str(settings.CAPTION_FALLBACK_BACKEND or "").strip()
        fallback = get_variant(fallback_backend) if fallback_backend else None
        frames_table = db_manager.get_table("video_frames_v2")
        scenes_table = db_manager.get_table("scenes_v2")
        try:
            frames = frames_table.search().where(f"video_id = '{video_id}'").limit(200000).to_list()
            scenes = scenes_table.search().where(f"video_id = '{video_id}'").limit(10000).to_list()
        except Exception:
            frames = [row for row in frames_table.to_arrow().to_pylist() if str(row.get("video_id")) == video_id]
            scenes = [row for row in scenes_table.to_arrow().to_pylist() if str(row.get("video_id")) == video_id]
        scenes = sorted(scenes, key=lambda row: float(row.get("t_start", 0.0)))
        if not scenes:
            return
        video_path = ""
        try:
            vrows = db_manager.get_table("videos").search().where(f"id = '{video_id}'").limit(1).to_list()
            if vrows:
                video_path = str(vrows[0].get("filepath") or "")
        except Exception:
            pass

        vid_str = str(video_id)
        self.active_caption_jobs.add(vid_str)
        try:
            meta_cols = set(db_manager.get_table("vlm_artifact_metadata_v1").schema.names)
            supports_versioned_meta = "active_artifact_version" in meta_cols
        except Exception:
            supports_versioned_meta = True
        previous_metadata = vlm_artifact_store.metadata(video_id, primary.backend) or {}
        active_version = str(previous_metadata.get("active_artifact_version") or "")
        if not active_version and previous_metadata.get("status") == "ready":
            active_version = settings.VLM_ARTIFACT_VERSION
        pending_version = str(previous_metadata.get("pending_artifact_version") or "")
        if force:
            job_version = (
                f"{settings.VLM_ARTIFACT_VERSION}:{uuid.uuid4().hex[:10]}"
                if supports_versioned_meta
                else settings.VLM_ARTIFACT_VERSION
            )
            existing = []
            existing_ids = set()
        elif pending_version and previous_metadata.get("build_status", previous_metadata.get("status")) in {"running", "error", "interrupted"}:
            job_version = pending_version
            existing = vlm_artifact_store.caption_rows(
                video_id, settings.CAPTION_PRIMARY_BACKEND, require_ready=False, artifact_version=job_version
            )
            existing_ids = {str(row.get("id")) for row in existing}
        elif active_version:
            # Never overwrite the active scene rows while rebuilding.  The
            # active pointer changes only after every scene in this version
            # has a valid Q6/fallback artifact.
            job_version = (
                f"{settings.VLM_ARTIFACT_VERSION}:{uuid.uuid4().hex[:10]}"
                if supports_versioned_meta
                else settings.VLM_ARTIFACT_VERSION
            )
            existing = []
            existing_ids = set()
        else:
            job_version = settings.VLM_ARTIFACT_VERSION
            existing = vlm_artifact_store.caption_rows(
                video_id, settings.CAPTION_PRIMARY_BACKEND, require_ready=False, artifact_version=job_version
            )
            existing_ids = {str(row.get("id")) for row in existing}

        started_at = datetime.datetime.now().isoformat()
        vlm_artifact_store.set_metadata(
            video_id, primary, len(scenes), len(existing_ids),
            "ready" if active_version else "running",
            started_at=started_at, active_artifact_version=active_version,
            pending_artifact_version=job_version, build_status="running",
        )

        active_backend = ""
        fallback_count = sum(1 for row in existing if fallback and row.get("vlm_backend") == fallback.backend)

        effective_frame_limit = int(max_frames_per_scene or settings.CAPTION_MAX_FRAMES_PER_SCENE)
        kinematics_by_scene = self._load_video_kinematics(video_id)
        kin_severity = {
            "falling_collapsed": 5,
            "altercation_proximity_burst": 5,
            "fighting_or_vandalism": 5,
            "unattended_bag_drop": 4,
            "running_rushing": 3,
            "bending_picking_up": 2,
            "loitering_pacing": 1,
        }
        frames_by_scene: Dict[str, list[dict[str, Any]]] = {}
        for row in frames:
            fpath = str(row.get("frame_path", ""))
            if fpath and os.path.exists(fpath):
                frames_by_scene.setdefault(str(row.get("scene_id")), []).append(row)
        for sid_rows in frames_by_scene.values():
            sid_rows.sort(key=lambda r: float(r.get("timestamp", 0.0)))

        def choose_frames(
            scene_id: str,
            focus_window: Optional[tuple[float, float]] = None,
            limit: Optional[int] = None,
        ):
            group = list(frames_by_scene.get(str(scene_id)) or [])
            if not group:
                return [], []
            if focus_window is not None:
                fw_t0, fw_t1 = focus_window
                focused = [
                    row
                    for row in group
                    if (fw_t0 - 0.5) <= float(row.get("timestamp", 0.0)) <= (fw_t1 + 0.5)
                ]
                if len(focused) >= 2:
                    group = focused
            target_limit = max(1, int(limit if limit is not None else effective_frame_limit))
            count = min(len(group), target_limit)
            scene_kin = kinematics_by_scene.get(str(scene_id)) or {}
            kin_events = list(scene_kin.get("events") or [])
            if focus_window is not None:
                fw_t0, fw_t1 = focus_window
                kin_events = [
                    ev
                    for ev in kin_events
                    if float(ev.get("t_end", 0.0)) >= (fw_t0 - 0.5)
                    and float(ev.get("t_start", 0.0)) <= (fw_t1 + 0.5)
                ]
            if kin_events and len(group) > count:
                primary_ev = max(
                    kin_events,
                    key=lambda ev: (
                        kin_severity.get(str(ev.get("tag") or ""), 0),
                        float(ev.get("confidence", 0.0) or 0.0),
                    ),
                )
                peak_ts = float(primary_ev.get("peak_timestamp", group[len(group) // 2].get("timestamp", 0.0)))
                ev_start = float(primary_ev.get("t_start", peak_ts))
                scene_t0 = float(group[0].get("timestamp", 0.0))
                pre_ts = max(scene_t0, min(ev_start, peak_ts - 2.0))
                targets = [pre_ts, peak_ts - 1.0, peak_ts, peak_ts + 1.0]
            elif len(group) > count and any(float(r.get("transition_energy", 0.0) or 0.0) > 0.0 for r in group):
                peak_row = max(group, key=lambda r: float(r.get("transition_energy", 0.0) or 0.0))
                peak_ts = float(peak_row.get("timestamp", group[len(group) // 2].get("timestamp", 0.0)))
                scene_t0 = float(group[0].get("timestamp", 0.0))
                scene_t1 = float(group[-1].get("timestamp", peak_ts))
                targets = [
                    max(scene_t0, peak_ts - 1.5),
                    max(scene_t0, peak_ts - 0.5),
                    peak_ts,
                    min(scene_t1, peak_ts + 1.0),
                ]
            else:
                targets = []

            if targets:
                picked_indices: list[int] = []
                for target in targets:
                    best_idx = min(
                        range(len(group)),
                        key=lambda idx: abs(float(group[idx].get("timestamp", 0.0)) - target),
                    )
                    if best_idx not in picked_indices:
                        picked_indices.append(best_idx)
                    if len(picked_indices) >= count:
                        break
                if len(picked_indices) < count:
                    uniform_idx = np.linspace(0, len(group) - 1, count).round().astype(int).tolist()
                    for idx in uniform_idx:
                        if idx not in picked_indices:
                            picked_indices.append(idx)
                        if len(picked_indices) >= count:
                            break
                picked_indices = sorted(picked_indices[:count])
                selected = [group[index] for index in picked_indices]
                return [str(row["frame_path"]) for row in selected], [float(row.get("timestamp", 0.0)) for row in selected]
            indexes = np.linspace(0, len(group) - 1, count).round().astype(int).tolist()
            selected = [group[index] for index in indexes]
            return [str(row["frame_path"]) for row in selected], [float(row.get("timestamp", 0.0)) for row in selected]

        def _build_targeted_guidance(tags: Optional[list[str]]) -> str:
            tag_set = {str(t).strip().lower() for t in (tags or []) if t}
            hints: list[str] = []
            if tag_set & {
                "physical_altercation",
                "weapon_or_threatening",
                "fighting_or_vandalism",
                "altercation_proximity_burst",
                "falling_or_fighting",
            }:
                hints.append(
                    "Check carefully for threatening gestures, striking, lunging, cornering, pushing, shoving, "
                    "or weapons/objects used to intimidate or assault someone (distinguish from routine carrying, cleaning/mopping, or friendly interaction)."
                )
            if tag_set & {"object_drop_or_theft", "unattended_bag_drop", "peering_or_tampering"}:
                hints.append(
                    "Check carefully for concealing items or merchandise inside clothing or bags, snatching property, "
                    "crouching closely to tamper with or detach parts from a parked motorcycle, bicycle, or car (even if passing items to an accomplice), "
                    "prying/forcing locks, or leaving an unattended bag/box behind while walking away (distinguish from routine browsing or carrying belongings)."
                )
            if tag_set & {"fire_or_explosion", "fire_smoke_or_explosion"}:
                hints.append(
                    "Check carefully for visible flames, active smoke plumes, bright blast flashes, sparks, or burning objects/vehicles."
                )
            return (" " + " ".join(hints)) if hints else ""

        def _sample_dense_raw_frames(
            src_video: str,
            w_start: float,
            w_end: float,
            count: int,
            out_dir: Path,
        ) -> tuple[list[str], list[float]]:
            if not src_video or not os.path.exists(src_video) or count <= 0:
                return [], []
            import cv2

            out_dir.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(src_video)
            if not cap.isOpened():
                return [], []
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if fps <= 0.0:
                    fps = 25.0
                total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                t0 = max(0.0, float(w_start))
                t1 = max(t0 + 0.1, float(w_end))
                sample_ts = np.linspace(t0, t1, count).tolist()
                dense_paths: list[str] = []
                dense_ts: list[float] = []
                seen_frames: set[int] = set()
                for idx, ts in enumerate(sample_ts):
                    frame_idx = max(0, int(round(ts * fps)))
                    if total_f > 0:
                        frame_idx = min(total_f - 1, frame_idx)
                    if frame_idx in seen_frames:
                        continue
                    seen_frames.add(frame_idx)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    h, w = frame.shape[:2]
                    longest = max(h, w)
                    if longest > 672:
                        scale = 672.0 / float(longest)
                        frame = cv2.resize(
                            frame,
                            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    fpath = out_dir / f"dense_{idx:02d}_{ts:.2f}s.jpg"
                    cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    dense_paths.append(str(fpath))
                    dense_ts.append(round(float(frame_idx) / fps, 3))
                return dense_paths, dense_ts
            finally:
                cap.release()

        def caption_with_backend(
            backend: str,
            paths: list[str],
            timestamps: list[float],
            max_frames: int,
            expect_confirmation: bool = False,
            suspected_tags: Optional[list[str]] = None,
            frame_labels: Optional[list[str]] = None,
            max_new_tokens_override: Optional[int] = None,
        ):
            base_prompt = (
                "Analyze visible visual content in these chronological CCTV/surveillance video frames. "
                "Describe specifically what happens across time: count exact number of persons/animals/vehicles, "
                "their distinct clothing or colors, entries/exits, interactions, and specific physical motions (such as running, walking, carrying items). "
                "Return exactly one compact JSON object with keys summary, objects, attributes, "
                "actions, relations, temporal_events, uncertainty. Do not use OCR, subtitles, "
                "audio, names, or face recognition. Keep summary informative and concise (under 40 words). "
                "List short items in each array, and use empty arrays when absent."
            )
            if expect_confirmation:
                tags_hint = ", ".join(suspected_tags or []) or "general_anomaly"
                pre_note = (
                    " Frames labeled 'Before scene' show earlier context only; describe summary strictly for 'Current scene' frames."
                    if any(str(lbl).startswith("Before scene") for lbl in (frame_labels or []))
                    else ""
                )
                targeted_note = _build_targeted_guidance(suspected_tags)
                prompt_text = (
                    f"{base_prompt}{pre_note}{targeted_note} Also verify whether a genuine surveillance anomaly or suspicious behavior "
                    f"(suspected: {tags_hint}) actually occurs across these frames, vs routine normal activity "
                    "(normal walking, shopping, standing and chatting, or normal camera perspective). Include three extra JSON keys: "
                    "confirmed_anomaly (boolean true/false), action_tags (array of matching canonical tags from "
                    "[loitering_pacing, running_rushing, bending_picking_up, falling_collapsed, unattended_bag_drop, "
                    "peering_or_tampering, object_drop_or_theft, evasive_behavior, fighting_or_vandalism, fire_or_explosion]), "
                    "and confirmation_reason (short <=20-word visual justification). Do not include markdown or extra keys."
                )
            else:
                prompt_text = f"{base_prompt} Do not include markdown or extra keys."
            target_tokens = (
                int(max_new_tokens_override)
                if max_new_tokens_override is not None
                else max(512, int(settings.CAPTION_MAX_NEW_TOKENS))
            )
            request = CaptionRequest(
                scene_id="",
                frame_paths=paths[:max_frames],
                timestamps=timestamps[:max_frames],
                prompt=prompt_text,
                prompt_version=settings.CAPTION_PROMPT_VERSION,
                max_new_tokens=target_tokens,
                vlm_backend=backend,
                release_after=False,
                max_frames=max_frames,
                frame_labels=list(frame_labels or [])[:max_frames],
                expect_confirmation=expect_confirmation,
                suspected_tags=list(suspected_tags or []),
            )
            if settings.INFERENCE_WORKER_ENABLED:
                return inference_client.vlm_caption(request, timeout_sec=240.0)
            raise RuntimeError("CapRL Q6 caption requires the local inference worker")

        if settings.INFERENCE_WORKER_ENABLED:
            health = inference_client.health()
            if health.get("status") != "healthy":
                err_msg = health.get("error", "offline")
                logger.error(
                    f"Inference Worker (:8011) is not running or unreachable ({err_msg}). "
                    "Cannot process captions. Please start the worker: python -m inference_worker.main"
                )
                vlm_artifact_store.set_metadata(
                    video_id, primary, len(scenes), len(existing_ids),
                    "ready" if active_version else "error",
                    error_message=f"Inference Worker (:8011) unreachable: {err_msg}",
                    started_at=started_at, fallback_count=fallback_count,
                    active_artifact_version=active_version,
                    pending_artifact_version=job_version,
                    build_status="error",
                )
                return

        chron_scenes = sorted(
            scenes,
            key=lambda s: (float(s.get("t_start", 0.0)), float(s.get("t_end", 0.0))),
        )
        prev_scene_by_id: Dict[str, dict] = {}
        for pos in range(1, len(chron_scenes)):
            curr_s = chron_scenes[pos]
            prev_s = chron_scenes[pos - 1]
            if (float(curr_s.get("t_start", 0.0)) - float(prev_s.get("t_end", 0.0))) <= 5.0:
                prev_scene_by_id[str(curr_s.get("id"))] = prev_s

        prior_triage_updates: Dict[str, Dict[str, Any]] = {}
        if existing_ids:
            try:
                prior_rows = (
                    db_manager.get_table("d1_triage_v2")
                    .search()
                    .where(f"video_id = '{video_id}'")
                    .limit(10000)
                    .to_list()
                )
                for prow in prior_rows:
                    psid = str(prow.get("scene_id") or "")
                    pvlm_status = str(prow.get("vlm_status") or "unverified")
                    if psid in existing_ids and pvlm_status != "unverified":
                        try:
                            ptags = json.loads(str(prow.get("action_tags_json") or "[]"))
                        except Exception:
                            ptags = []
                        prior_triage_updates[psid] = {
                            "vlm_status": pvlm_status,
                            "vlm_confirmed": bool(prow.get("vlm_confirmed", False)),
                            "vlm_reason": str(prow.get("vlm_reason") or ""),
                            "fused_risk_score": float(prow.get("fused_risk_score", 0.0) or 0.0),
                            "action_tags": ptags if isinstance(ptags, list) else [],
                        }
            except Exception:
                pass

        triage_by_scene: Dict[str, Any] = {}
        if settings.ENABLE_D1_TRIAGE and settings.INFERENCE_WORKER_ENABLED:
            try:
                triage_by_scene = self._run_d1_triage_stage(
                    video_id,
                    scenes,
                    choose_frames,
                    kinematics_by_scene=kinematics_by_scene,
                    frames_by_scene=frames_by_scene,
                )
                if triage_by_scene:
                    # Prioritize highest-risk scenes before routine ones.
                    scenes = sorted(
                        scenes,
                        key=lambda s: self._effective_triage_risk(triage_by_scene.get(str(s.get("id")))),
                        reverse=True,
                    )
            except Exception as triage_exc:
                logger.warning(f"Stage 2 d1 triage failed for {video_id}, falling back to full VLM captioning: {triage_exc}")
                triage_by_scene = {}

        focus_map = (getattr(self, "_d1_focus_windows", None) or {}).get(str(video_id), {})
        vlm_triage_updates: Dict[str, Dict[str, Any]] = dict(prior_triage_updates)

        pass2_count = 0
        MAX_PASS2_SCENES_PER_VIDEO = 4
        try:
            for index, scene in enumerate(scenes):
                if str(video_id) in self.cancelled_caption_jobs:
                    logger.info(f"Caption generation for {video_id} cancelled by user at scene {index + 1}/{len(scenes)}.")
                    self.cancelled_caption_jobs.discard(str(video_id))
                    return
                scene_id = str(scene.get("id"))
                if scene_id in existing_ids:
                    continue
                triage = triage_by_scene.get(scene_id)
                triage_risk = self._effective_triage_risk(triage)
                max_triage_flag = (
                    max((float(v or 0.0) for v in (getattr(triage, "flags", None) or {}).values()), default=0.0)
                    if triage is not None
                    else 0.0
                )
                is_high_risk_triage = (
                    triage is not None and triage_risk >= float(settings.D1_RISK_THRESHOLD)
                )
                focus_win = focus_map.get(scene_id) if is_high_risk_triage else None
                pass1_limit = (
                    max(effective_frame_limit, 6)
                    if (is_high_risk_triage and is_strong_triage_signal(triage_risk, max_triage_flag))
                    else None
                )
                paths, timestamps = choose_frames(scene_id, focus_window=focus_win, limit=pass1_limit)
                if not paths:
                    continue

                if (
                    triage is not None
                    and settings.D1_SELECTIVE_CAPTION_ONLY
                    and triage_risk < float(settings.D1_RISK_THRESHOLD)
                ):
                    behavior_txt = str(triage.behavior_label or "routine").replace("_", " ")
                    color_txt = str(triage.primary_color or "none")
                    routine_summary = (
                        f"Routine {behavior_txt} scene (primary color: {color_txt}, "
                        f"d1 risk {triage_risk:.2f})."
                    )
                    routine_resp = CaptionResponse(
                        text=routine_summary,
                        summary=routine_summary,
                        objects=["person"] if float(triage.person_prob) >= 0.5 else (["vehicle"] if float(triage.vehicle_prob) >= 0.5 else []),
                        attributes=[color_txt] if color_txt not in {"", "none"} else [],
                        actions=[behavior_txt],
                        model_id=settings.D1_MODEL_ID,
                        status="generated",
                        vlm_backend=primary.backend,
                        quantization=primary.quantization,
                        input_mode=primary.input_mode,
                        artifact_version=job_version,
                        json_valid=True,
                    )
                    vlm_artifact_store.save_caption(
                        video_id, primary, "scene", scene_id,
                        float(scene.get("t_start", 0.0)), float(scene.get("t_end", 0.0)), timestamps, routine_resp,
                        settings.CAPTION_PROMPT_VERSION, artifact_version=job_version,
                    )
                    existing_ids.add(scene_id)
                    if progress_callback:
                        percent = int(((index + 1) / max(1, len(scenes))) * 100)
                        progress_callback(
                            video_id,
                            percent,
                            f"{primary.label}: Scene {index + 1}/{len(scenes)} (d1 routine summary)",
                            "dense_visual_caption",
                            {"scene_idx": index + 1, "total_scenes": len(scenes), "fallback_count": fallback_count},
                        )
                    continue

                suspected_tags = list(getattr(triage, "action_tags", []) or []) if is_high_risk_triage else []
                req_paths = list(paths)
                req_timestamps = list(timestamps)
                req_labels: list[str] = []
                scene_dur = max(0.0, float(scene.get("t_end", 0.0)) - float(scene.get("t_start", 0.0)))
                if is_high_risk_triage and len(scenes) > 1 and scene_dur < 6.0:
                    prev_scene = prev_scene_by_id.get(scene_id)
                    if prev_scene is not None:
                        prev_rows = sorted(
                            frames_by_scene.get(str(prev_scene.get("id"))) or [],
                            key=lambda r: float(r.get("timestamp", 0.0)),
                        )
                        if prev_rows:
                            pre_picks = (
                                [prev_rows[len(prev_rows) // 2], prev_rows[-1]]
                                if len(prev_rows) >= 2
                                else [prev_rows[-1]]
                            )
                            pre_paths = [str(r["frame_path"]) for r in pre_picks]
                            pre_ts = [float(r.get("timestamp", 0.0)) for r in pre_picks]
                            cur_cap = max(2, 8 - len(pre_paths))
                            cur_paths = req_paths[:cur_cap]
                            cur_ts = req_timestamps[:cur_cap]
                            req_paths = pre_paths + cur_paths
                            req_timestamps = pre_ts + cur_ts
                            req_labels = [
                                f"Before scene ({t_sec:.1f}s) - prior context only:" for t_sec in pre_ts
                            ] + [
                                f"Current scene ({t_sec:.1f}s):" for t_sec in cur_ts
                            ]

                response = None
                backend_used = active_backend or primary.backend
                try:
                    response = caption_with_backend(
                        backend_used,
                        req_paths,
                        req_timestamps,
                        min(8, len(req_paths)),
                        expect_confirmation=is_high_risk_triage,
                        suspected_tags=suspected_tags,
                        frame_labels=req_labels or None,
                    )
                    if not getattr(response, "summary", "") and not getattr(response, "text", ""):
                        raise RuntimeError("empty caption response")
                    if backend_used == primary.backend and not bool(getattr(response, "json_valid", False)):
                        if not getattr(response, "summary", ""):
                            raise RuntimeError("primary caption returned invalid JSON")
                except Exception as first_error:
                    logger.warning(f"Primary caption failed for scene {scene_id}: {first_error}")
                    if backend_used == primary.backend and fallback and fallback.backend != primary.backend:
                        try:
                            inference_client.vlm_unload(primary.backend)
                        except Exception:
                            pass
                        active_backend = fallback.backend
                        try:
                            response = caption_with_backend(
                                fallback.backend,
                                paths,
                                timestamps,
                                min(len(paths), settings.CAPTION_RETRY_FRAMES),
                                expect_confirmation=is_high_risk_triage,
                                suspected_tags=suspected_tags,
                            )
                            fallback_count += 1
                        except Exception as fallback_error:
                            logger.error(f"Fallback caption failed for scene {scene_id}: {fallback_error}")
                            response = None
                    else:
                        response = None
                if (
                    response is not None
                    and is_high_risk_triage
                    and getattr(response, "confirmed_anomaly", None) is False
                    and is_strong_triage_signal(triage_risk, max_triage_flag)
                    and pass2_count < MAX_PASS2_SCENES_PER_VIDEO
                    and video_path
                    and os.path.exists(video_path)
                ):
                    t_s_raw = float(scene.get("t_start", 0.0))
                    t_e_raw = float(scene.get("t_end", 0.0))
                    if (t_e_raw - t_s_raw) <= 25.0:
                        w0, w1 = t_s_raw, t_e_raw
                    elif focus_win is not None:
                        w_mid = 0.5 * (float(focus_win[0]) + float(focus_win[1]))
                        w0 = max(t_s_raw, w_mid - 4.0)
                        w1 = min(t_e_raw, w_mid + 4.0)
                    else:
                        w_mid = 0.5 * (t_s_raw + t_e_raw)
                        w0 = max(t_s_raw, w_mid - 4.0)
                        w1 = min(t_e_raw, w_mid + 4.0)
                    pass2_dir = Path(settings.KEYFRAMES_DIR) / vid_str / f"_pass2_{scene_id}"
                    try:
                        dense_paths, dense_ts = _sample_dense_raw_frames(video_path, w0, w1, 8, pass2_dir)
                        if len(dense_paths) >= 4:
                            pass2_count += 1
                            dense_labels = [f"Dense frame ({ts:.1f}s):" for ts in dense_ts]
                            p2_resp = caption_with_backend(
                                backend_used,
                                dense_paths,
                                dense_ts,
                                len(dense_paths),
                                expect_confirmation=True,
                                suspected_tags=suspected_tags,
                                frame_labels=dense_labels,
                                max_new_tokens_override=384,
                            )
                            if (
                                p2_resp is not None
                                and (getattr(p2_resp, "summary", "") or getattr(p2_resp, "text", ""))
                                and getattr(p2_resp, "confirmed_anomaly", None) is True
                            ):
                                response = p2_resp
                                timestamps = dense_ts
                    except Exception as p2_exc:
                        logger.warning(f"Pass-2 dense verification failed for scene {scene_id}: {p2_exc}")
                    finally:
                        shutil.rmtree(pass2_dir, ignore_errors=True)

                if response is not None:
                    variant_used = get_variant(getattr(response, "vlm_backend", backend_used) or backend_used)
                    save_resp = response
                    if is_high_risk_triage and getattr(response, "confirmed_anomaly", None) is False:
                        save_resp = response.model_copy(update={"action_tags": []})
                    vlm_artifact_store.save_caption(
                        video_id, variant_used, "scene", scene_id,
                        float(scene.get("t_start", 0.0)), float(scene.get("t_end", 0.0)), timestamps, save_resp,
                        settings.CAPTION_PROMPT_VERSION, artifact_version=job_version,
                    )
                    existing_ids.add(scene_id)
                    if triage is not None and is_high_risk_triage:
                        from inference_worker.d1_service import ROUTINE_BEHAVIORS

                        confirmed = getattr(response, "confirmed_anomaly", None)
                        reason = str(getattr(response, "confirmation_reason", "") or "")
                        vlm_canonical = {
                            "physical_altercation": "fighting_or_vandalism",
                            "weapon_or_threatening": "fighting_or_vandalism",
                            "altercation_proximity_burst": "fighting_or_vandalism",
                            "fighting": "fighting_or_vandalism",
                            "assault": "fighting_or_vandalism",
                            "robbery": "fighting_or_vandalism",
                            "vandalism": "fighting_or_vandalism",
                            "fire": "fire_or_explosion",
                            "flames": "fire_or_explosion",
                            "smoke": "fire_or_explosion",
                            "explosion": "fire_or_explosion",
                            "arson": "fire_or_explosion",
                            "fire_smoke_or_explosion": "fire_or_explosion",
                        }
                        merged_tags = [
                            t for t in (getattr(triage, "action_tags", []) or [])
                            if str(t).strip() and str(t).strip() not in ROUTINE_BEHAVIORS
                        ]
                        for t in getattr(save_resp, "action_tags", []) or []:
                            t_str = str(t).strip()
                            mapped_t = vlm_canonical.get(t_str.lower(), t_str)
                            if mapped_t and mapped_t not in ROUTINE_BEHAVIORS and mapped_t not in merged_tags:
                                merged_tags.append(mapped_t)
                        if confirmed is True:
                            vlm_triage_updates[scene_id] = {
                                "vlm_status": "confirmed",
                                "vlm_confirmed": True,
                                "vlm_reason": reason,
                                "fused_risk_score": max(triage_risk, 0.75),
                                "action_tags": merged_tags,
                            }
                        elif confirmed is False:
                            if is_strong_triage_signal(triage_risk, max_triage_flag):
                                vlm_triage_updates[scene_id] = {
                                    "vlm_status": "needs_review",
                                    "vlm_confirmed": False,
                                    "vlm_reason": reason,
                                    "fused_risk_score": compute_needs_review_fused_score(triage_risk),
                                    "action_tags": merged_tags,
                                }
                            else:
                                vlm_triage_updates[scene_id] = {
                                    "vlm_status": "refuted",
                                    "vlm_confirmed": False,
                                    "vlm_reason": reason,
                                    "fused_risk_score": min(triage_risk, 0.20),
                                    "action_tags": [
                                        t for t in (getattr(triage, "action_tags", []) or [])
                                        if str(t).strip() not in ROUTINE_BEHAVIORS
                                    ],
                                }
                        else:
                            vlm_triage_updates[scene_id] = {
                                "vlm_status": "unverified",
                                "vlm_confirmed": False,
                                "vlm_reason": reason,
                                "fused_risk_score": triage_risk,
                                "action_tags": merged_tags,
                            }
                if progress_callback:
                    percent = int(((index + 1) / max(1, len(scenes))) * 100)
                    progress_callback(video_id, percent, f"{primary.label} captions: Scene {index + 1}/{len(scenes)}", "dense_visual_caption", {"scene_idx": index + 1, "total_scenes": len(scenes), "fallback_count": fallback_count})
            if triage_by_scene and vlm_triage_updates:
                final_rows = self._build_d1_triage_v2_rows(
                    video_id=video_id,
                    scenes=scenes,
                    triage_by_scene=triage_by_scene,
                    kinematics_by_scene=kinematics_by_scene,
                    vlm_updates=vlm_triage_updates,
                )
                self._persist_d1_triage_v2(video_id, final_rows)
            complete = len(existing_ids) == len(scenes)
            status = "ready" if complete else ("ready" if active_version else "error")
            vlm_artifact_store.set_metadata(
                video_id, primary, len(scenes), len(existing_ids), status,
                error_message="" if complete else "one or more scenes failed",
                started_at=started_at,
                completed_at=datetime.datetime.now().isoformat() if complete else "",
                fallback_count=fallback_count,
                active_artifact_version=job_version if complete else active_version,
                pending_artifact_version="" if complete else job_version,
                build_status="ready" if complete else "error",
            )
            if complete:
                try:
                    db_manager.get_table("videos").update(where=f"id = '{video_id}'", values={"ingestion_phase": "caption_ready"})
                except Exception:
                    pass
                if progress_callback:
                    progress_callback(video_id, 100, "Caption artifacts ready: Fast and Accurate search can use them.", "dense_visual_caption", {"caption_backend": primary.backend, "fallback_count": fallback_count})
        except Exception as exc:
            logger.exception("Primary captioning failed for %s", video_id)
            vlm_artifact_store.set_metadata(
                video_id, primary, len(scenes), len(existing_ids),
                "ready" if active_version else "error", error_message=str(exc),
                started_at=started_at, fallback_count=fallback_count,
                active_artifact_version=active_version,
                pending_artifact_version=job_version,
                build_status="error",
            )
        finally:
            self.active_caption_jobs.discard(vid_str)
            for backend in {primary.backend, fallback.backend if fallback else ""}:
                if not backend:
                    continue
                try:
                    if settings.INFERENCE_WORKER_ENABLED:
                        inference_client.vlm_unload(backend)
                except Exception:
                    pass

    def process_video_phase3_background(
        self,
        video_id: str,
        progress_callback: Optional[Callable[[str, int, str, str, Dict[str, Any]], None]] = None,
    ):
        """Phase 3: optional SAM 3.1 generic classroom grounding cache."""
        if progress_callback:
            progress_callback(video_id, 5, "Preparing SAM 3.1 grounding cache...", "sam_grounding", {})
        if not settings.INFERENCE_WORKER_ENABLED:
            if progress_callback:
                progress_callback(video_id, 100, "SAM 3.1 worker disabled; on-demand grounding remains available after worker startup.", "sam_unavailable", {"skipped": True})
            return
        try:
            tbl_frames = db_manager.get_table("video_frames_v2")
            tbl_scenes = db_manager.get_table("scenes_v2")
            try:
                frames = tbl_frames.search().where(f"video_id = '{video_id}'").limit(200000).to_list()
                scenes = tbl_scenes.search().where(f"video_id = '{video_id}'").limit(10000).to_list()
            except Exception:
                frames = [row for row in tbl_frames.to_arrow().to_pylist() if str(row.get("video_id")) == video_id]
                scenes = [row for row in tbl_scenes.to_arrow().to_pylist() if str(row.get("video_id")) == video_id]
            concepts = ["person", "backpack or school bag", "book", "laptop or computer", "mobile phone"]
            total = max(1, len(scenes))
            for index, scene in enumerate(sorted(scenes, key=lambda row: float(row.get("t_start", 0.0)))):
                candidate = [{"t_start": float(scene.get("t_start", 0.0)), "t_end": float(scene.get("t_end", 0.0))}]
                _, warnings, _ = grounding_orchestrator.ground_candidates(
                    video_id,
                    candidate,
                    frames,
                    concepts,
                    limit=1,
                    fps=settings.SAM_PRECOMPUTE_FPS,
                )
                if warnings:
                    logger.warning("SAM grounding warnings for scene {}: {}", scene.get("id"), warnings)
                if progress_callback:
                    percent = int(((index + 1) / total) * 100)
                    progress_callback(video_id, percent, f"SAM 3.1 Grounding: Scene {index + 1}/{total}", "sam_grounding", {"sub_percent": percent, "scene_idx": index + 1, "total_scenes": total})
            try:
                db_manager.get_table("videos").update(where=f"id = '{video_id}'", values={"ingestion_phase": "phase3_complete"})
            except Exception:
                pass
            if progress_callback:
                progress_callback(video_id, 100, "Phase 3 Complete: SAM 3.1 Grounding Cache Ready", "complete", {})
        except Exception as exc:
            logger.error(f"Error in Phase 3 SAM grounding: {exc}")
            if progress_callback:
                progress_callback(video_id, 100, f"SAM grounding unavailable: {exc}", "sam_unavailable", {})

ingestion_manager = ProgressiveIngestionManager()
