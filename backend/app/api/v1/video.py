import json
import os
import re
import shutil
import subprocess
import urllib.parse
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Request, HTTPException, status, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from app.core.config import settings
from app.core.logger import logger
from app.db.connection import db_manager
from app.db.schemas import VideoMetadata
from app.retrieval.anomaly_localizer import invalidate_video_localization, localize_scene_subwindow
from app.utils.video_stream import range_requests_response

router = APIRouter()

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _validate_video_id(video_id: str) -> str:
    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid video_id format.")
    return video_id

def _get_ffmpeg_bin() -> str:
    """Finds FFmpeg binary from PATH or fallback to imageio_ffmpeg bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"

@router.get("/list", response_model=List[VideoMetadata])
async def list_videos():
    """Returns list of all indexed videos with metadata and ingestion phase."""
    tbl_videos = db_manager.get_table("videos")
    try:
        records_list = tbl_videos.to_arrow().to_pylist()
    except Exception:
        records_list = []

    if not records_list:
        return []

    records = []
    for row in records_list:
        records.append(VideoMetadata(
            id=str(row["id"]),
            filename=str(row["filename"]),
            filepath=str(row["filepath"]),
            duration_sec=float(row["duration_sec"]),
            fps=float(row["fps"]),
            resolution=str(row["resolution"]),
            total_frames=int(row["total_frames"]),
            ingestion_phase=str(row["ingestion_phase"]),
            visual_index_version=row.get("visual_index_version"),
            embedding_model=row.get("embedding_model"),
            created_at=str(row["created_at"])
        ))
    return records

@router.get("/{video_id}/stream")
async def stream_video(video_id: str, request: Request):
    """Streams video with HTTP 206 Byte-Range requests for instant HTML5 seek."""
    tbl_videos = db_manager.get_table("videos")
    try:
        matches = tbl_videos.search().where(f"id = '{video_id}'").limit(1).to_list()
    except Exception:
        matches = [r for r in tbl_videos.to_arrow().to_pylist() if r.get("id") == video_id]

    if not matches:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    video_path = matches[0]["filepath"]
    return range_requests_response(request, video_path)

@router.get("/frame-preview")
async def get_frame_preview(path: str = Query(...)):
    """Serves extracted keyframe image thumbnails."""
    decoded_path = urllib.parse.unquote(path)
    if os.path.exists(decoded_path):
        return FileResponse(decoded_path, media_type="image/jpeg")
    norm_path = os.path.normpath(decoded_path)
    if os.path.exists(norm_path):
        return FileResponse(norm_path, media_type="image/jpeg")
    if os.path.exists(path):
        return FileResponse(path, media_type="image/jpeg")
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyframe image not found.")

@router.get("/{video_id}/keyframes")
async def get_video_keyframes(video_id: str):
    """
    Returns sorted list of extracted keyframes with timestamps for UI timeline scrubbing.
    """
    tbl_frames = db_manager.get_table("video_frames_v2")
    try:
        matches = tbl_frames.search().where(f"video_id = '{video_id}'").limit(500).to_list()
    except Exception:
        matches = [r for r in tbl_frames.to_arrow().to_pylist() if r.get("video_id") == video_id]

    keyframes = []
    for r in sorted(matches, key=lambda x: float(x.get("timestamp", 0.0))):
        frame_path = r.get("frame_path", "")
        keyframes.append({
            "timestamp": float(r.get("timestamp", 0.0)),
            "frame_path": frame_path,
            "thumbnail_url": f"/api/v1/videos/frame-preview?path={urllib.parse.quote(frame_path)}"
        })
    return keyframes


@router.get("/{video_id}/scenes")
async def get_video_scenes(video_id: str):
    """
    Returns list of detected scenes with preview thumbnails and CapRL Q6 action captions.
    """
    tbl_scenes = db_manager.get_table("scenes_v2")
    tbl_frames = db_manager.get_table("video_frames_v2")
    try:
        scenes = tbl_scenes.search().where(f"video_id = '{video_id}'").limit(5000).to_list()
    except Exception:
        scenes = [r for r in tbl_scenes.to_arrow().to_pylist() if r.get("video_id") == video_id]

    if not scenes:
        return []

    scenes = sorted(scenes, key=lambda s: float(s.get("t_start", 0.0)))

    # Fetch frames to pick representative thumbnail for each scene
    try:
        frames = tbl_frames.search().where(f"video_id = '{video_id}'").limit(200000).to_list()
    except Exception:
        frames = [r for r in tbl_frames.to_arrow().to_pylist() if r.get("video_id") == video_id]

    scene_frames_map = {}
    for f in frames:
        s_id = str(f.get("scene_id", ""))
        if s_id not in scene_frames_map:
            scene_frames_map[s_id] = []
        scene_frames_map[s_id].append(f)

    # Fetch VLM captions
    from app.retrieval.vlm_artifacts import vlm_artifact_store
    cap_rows = vlm_artifact_store.caption_rows(
        video_id, settings.CAPTION_PRIMARY_BACKEND, require_ready=False
    )
    cap_map = {str(r.get("id", "")): r for r in cap_rows if r.get("id")}

    result = []
    for s in scenes:
        scene_id = str(s.get("id", ""))
        t_start = float(s.get("t_start", 0.0))
        t_end = float(s.get("t_end", 0.0))
        duration = max(0.0, t_end - t_start)

        s_frames = scene_frames_map.get(scene_id, [])
        thumb_path = ""
        if s_frames:
            s_frames_sorted = sorted(s_frames, key=lambda x: float(x.get("timestamp", 0.0)))
            mid_idx = len(s_frames_sorted) // 2
            thumb_path = s_frames_sorted[mid_idx].get("frame_path", "")

        import urllib.parse
        thumbnail_url = f"/api/v1/videos/frame-preview?path={urllib.parse.quote(thumb_path)}" if thumb_path else ""

        cap_row = cap_map.get(scene_id)
        raw_caption = cap_row.get("caption", "") if cap_row else s.get("caption", "")
        structured = {}
        summary = ""
        if raw_caption:
            try:
                import json
                structured = json.loads(raw_caption)
                if isinstance(structured, dict):
                    summary = structured.get("summary", "")
                else:
                    summary = str(raw_caption)
            except Exception:
                summary = str(raw_caption)

        result.append({
            "scene_id": scene_id,
            "scene_index": int(s.get("scene_index", len(result))),
            "t_start": t_start,
            "t_end": t_end,
            "duration_sec": round(duration, 2),
            "keyframe_count": len(s_frames) or int(s.get("keyframe_count", 0)),
            "frame_path": thumb_path,
            "thumbnail_url": thumbnail_url,
            "summary": summary,
            "structured": structured,
            "caption_status": "ready" if summary else "pending",
        })


    return result


@router.get("/download-clip/{clip_filename}")
async def download_video_clip(clip_filename: str):
    """Serves clipped video file for direct download."""
    clip_path = settings.DATA_DIR / "clips" / clip_filename
    if not clip_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip file not found.")
    return FileResponse(str(clip_path), media_type="video/mp4", filename=clip_filename)

@router.post("/{video_id}/cut-clip")
async def cut_video_clip(
    video_id: str,
    t_start: float = Query(...),
    t_end: float = Query(...)
):
    """Cut a visual moment using a fast stream copy."""
    tbl_videos = db_manager.get_table("videos")
    try:
        matches = tbl_videos.search().where(f"id = '{video_id}'").limit(1).to_list()
    except Exception:
        matches = [r for r in tbl_videos.to_arrow().to_pylist() if r.get("id") == video_id]

    if not matches:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    src_path = matches[0]["filepath"]
    clip_filename = f"moment_{video_id[:8]}_{t_start:.1f}_{t_end:.1f}.mp4"
    out_dir = settings.DATA_DIR / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / clip_filename
    duration = max(0.5, t_end - t_start)

    # Execute FFmpeg stream copy.
    try:
        ffmpeg_bin = _get_ffmpeg_bin()
        cmd = [ffmpeg_bin, "-y", "-ss", str(t_start), "-i", src_path,
               "-t", str(duration), "-c", "copy", str(out_path)]

        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        return {
            "status": "success",
            "clip_path": str(out_path),
            "clip_filename": clip_filename,
            "download_url": f"/api/v1/videos/download-clip/{clip_filename}",
        }
    except Exception as e:
        logger.error(f"FFmpeg clipping failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to export clip: {str(e)}")

@router.delete("/{video_id}")
async def delete_video(video_id: str):
    """
    Cascade deletes video metadata, visual embeddings, scene records, and physical files.
    """
    _validate_video_id(video_id)
    tbl_videos = db_manager.get_table("videos")
    try:
        matches = tbl_videos.search().where(f"id = '{video_id}'").limit(1).to_list()
    except Exception:
        matches = [r for r in tbl_videos.to_arrow().to_pylist() if r.get("id") == video_id]

    if not matches:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    video_record = matches[0]
    filename = str(video_record.get("filename", "video"))
    filepath = str(video_record.get("filepath", ""))

    # 0. Cancel any in-progress Phase 2 caption/triage job to prevent race re-inserts
    try:
        from app.pipeline.ingestion_manager import ingestion_manager
        if ingestion_manager.is_caption_job_running(video_id):
            ingestion_manager.cancel_caption_job(video_id)
        else:
            ingestion_manager.cancelled_caption_jobs.add(str(video_id))
    except Exception as e:
        logger.warning(f"Notice cancelling caption job during delete for {video_id}: {e}")

    # 1. Delete from LanceDB tables
    tables_to_clean = [
        ("videos", f"id = '{video_id}'"),
        ("video_frames_v2", f"video_id = '{video_id}'"),
        ("scenes_v2", f"video_id = '{video_id}'"),
        ("search_logs", f"video_id = '{video_id}'"),
        ("sam_tracks_v1", f"video_id = '{video_id}'"),
        ("sam_observations_v1", f"video_id = '{video_id}'"),
        ("model_artifact_cache", f"video_id = '{video_id}'"),
        ("scene_analysis_v1", f"video_id = '{video_id}'"),
        ("qwen_verifications_v1", f"video_id = '{video_id}'"),
        ("qwen_verifications_v2", f"video_id = '{video_id}'"),
        ("vlm_caption_artifacts_v1", f"video_id = '{video_id}'"),
        ("vlm_artifact_metadata_v1", f"video_id = '{video_id}'"),
        ("d1_triage_v1", f"video_id = '{video_id}'"),
        ("d1_triage_v2", f"video_id = '{video_id}'"),
    ]

    for tbl_name, filter_expr in tables_to_clean:
        try:
            tbl = db_manager.get_table(tbl_name)
            tbl.delete(filter_expr)
        except Exception as e:
            logger.warning(f"Notice while deleting from {tbl_name}: {e}")

    try:
        db_manager.get_index_metadata_table().delete(f"id = '{video_id}'")
    except Exception as e:
        logger.warning(f"Notice while deleting index metadata: {e}")

    # Clean up from legacy EventService store only when gemma2 backend is enabled
    if settings.RETRIEVAL_BACKEND == "gemma2":
        try:
            from app.gemma2.service import get_service
            ev_service = get_service()
            ev_service.store.delete("videos", video_id)
            with ev_service.store.db() as conn:
                conn.execute("DELETE FROM jobs WHERE video_id = ?", (video_id,))
                conn.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
        except Exception as e:
            logger.warning(f"Notice while deleting from EventService: {e}")

    # 2. Delete raw video file
    if filepath and os.path.exists(filepath):
        try:
            os.remove(filepath)
            logger.info(f"Removed raw video file: {filepath}")
        except Exception as e:
            logger.warning(f"Could not remove raw video {filepath}: {e}")
    else:
        for ext in [".mp4", ".mkv", ".mov", ".webm", ".avi"]:
            possible_path = settings.RAW_VIDEOS_DIR / f"{video_id}{ext}"
            if possible_path.exists():
                try:
                    os.remove(possible_path)
                except Exception:
                    pass

    # 3. Delete keyframe directory
    keyframe_dir = settings.KEYFRAMES_DIR / video_id
    if keyframe_dir.exists():
        try:
            shutil.rmtree(keyframe_dir, ignore_errors=True)
            logger.info(f"Removed keyframes folder: {keyframe_dir}")
        except Exception as e:
            logger.warning(f"Could not remove keyframes {keyframe_dir}: {e}")

    grounding_dir = settings.GROUNDING_ARTIFACTS_DIR / video_id
    if grounding_dir.exists():
        try:
            shutil.rmtree(grounding_dir, ignore_errors=True)
            logger.info(f"Removed SAM grounding artifacts folder: {grounding_dir}")
        except Exception as e:
            logger.warning(f"Could not remove grounding artifacts {grounding_dir}: {e}")

    # 4. Clean up any exported clips for this video
    clips_dir = settings.DATA_DIR / "clips"
    if clips_dir.exists():
        prefix = f"moment_{video_id[:8]}_"
        for clip_file in clips_dir.glob(f"{prefix}*"):
            try:
                os.remove(clip_file)
            except Exception:
                pass

    logger.info(f"Successfully deleted video {video_id} ('{filename}')")
    invalidate_video_localization(video_id)
    return {
        "status": "success",
        "message": f"Video '{filename}' and all associated indexed data removed successfully.",
        "deleted_id": video_id
    }


@router.get("/{video_id}/triage-alerts")
async def get_video_triage_alerts(
    video_id: str,
    min_risk: float = Query(default=0.0, ge=0.0, le=1.0),
    only_high_risk: bool = Query(default=False),
    action_tag: Optional[str] = None,
    confirmed_only: bool = False,
):
    """Return Stage 2 LiquidAI d1-3B + kinematics + VLM confirmation triage alerts for a video."""
    _validate_video_id(video_id)
    tbl_videos = db_manager.get_table("videos")
    try:
        matches = tbl_videos.search().where(f"id = '{video_id}'").limit(1).to_list()
    except Exception:
        matches = [r for r in tbl_videos.to_arrow().to_pylist() if r.get("id") == video_id]
    if not matches:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    triage_rows = []
    for table_name in ("d1_triage_v2", "d1_triage_v1"):
        try:
            tbl_triage = db_manager.get_table(table_name)
            try:
                raw_rows = tbl_triage.search().where(f"video_id = '{video_id}'").limit(10000).to_list()
            except Exception:
                raw_rows = [r for r in tbl_triage.to_arrow().to_pylist() if str(r.get("video_id")) == video_id]
            valid_rows = [
                r for r in raw_rows
                if str(r.get("scene_id") or "") and str(r.get("video_id") or "") == str(video_id)
            ]
            if valid_rows:
                triage_rows = valid_rows
                break
        except Exception:
            continue

    from app.retrieval.vlm_artifacts import vlm_artifact_store
    try:
        cap_rows = vlm_artifact_store.caption_rows(
            video_id, settings.CAPTION_PRIMARY_BACKEND, require_ready=False
        )
    except Exception:
        cap_rows = []
    cap_by_scene = {str(r.get("id")): str(r.get("caption", "") or "") for r in cap_rows}

    def _safe_json(val, default):
        if isinstance(val, (list, dict)):
            return val
        if not val:
            return default
        try:
            parsed = json.loads(str(val))
            return parsed if isinstance(parsed, type(default)) else default
        except Exception:
            return default

    def _row_fused_risk(r: dict) -> float:
        d1_val = float(r.get("d1_risk_score", 0.0) or 0.0)
        fused = r.get("fused_risk_score")
        if fused is None:
            return d1_val
        fused_val = float(fused)
        return d1_val if (fused_val == 0.0 and d1_val > 0.0) else fused_val

    def _format_caption_summary(raw_val: str) -> str:
        if not raw_val:
            return ""
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, dict) and parsed.get("summary"):
                return str(parsed["summary"])
        except Exception:
            pass
        return raw_val

    risk_threshold = float(settings.D1_RISK_THRESHOLD)
    min_risk_val = float(getattr(min_risk, "default", min_risk) or 0.0)
    only_high_val = bool(getattr(only_high_risk, "default", only_high_risk))
    effective_min = risk_threshold if only_high_val else min_risk_val

    enriched = []
    needs_localization = False
    for r in triage_rows:
        fused_risk = _row_fused_risk(r)
        tags = _safe_json(r.get("action_tags_json"), [])
        flags = _safe_json(r.get("flags_json"), {})
        kinematics = _safe_json(r.get("kinematics_json"), {})
        vlm_status = str(r.get("vlm_status") or "unverified")
        vlm_confirmed = bool(r.get("vlm_confirmed", False))
        vlm_reason = str(r.get("vlm_reason") or "")
        behavior = str(r.get("behavior_label", "empty_corridor") or "empty_corridor")
        t_s = round(float(r.get("t_start", 0.0) or 0.0), 2)
        t_e = round(float(r.get("t_end", 0.0) or 0.0), 2)
        kin_events = kinematics.get("events") or []
        item = {
            "scene_id": str(r.get("scene_id", "")),
            "t_start": t_s,
            "t_end": t_e,
            "d1_risk_score": round(float(r.get("d1_risk_score", 0.0) or 0.0), 4),
            "fused_risk_score": round(fused_risk, 4),
            "person_prob": round(float(r.get("person_prob", 0.0) or 0.0), 4),
            "vehicle_prob": round(float(r.get("vehicle_prob", 0.0) or 0.0), 4),
            "behavior_label": behavior,
            "primary_color": str(r.get("primary_color", "none") or "none"),
            "caption_priority": str(r.get("caption_priority", "routine") or "routine"),
            "action_tags": tags,
            "flags": flags,
            "kinematics": kinematics,
            "vlm_status": vlm_status,
            "vlm_confirmed": vlm_confirmed,
            "vlm_reason": vlm_reason,
            "caption_summary": _format_caption_summary(cap_by_scene.get(str(r.get("scene_id", "")), "")),
        }
        if kin_events:
            primary = max(kin_events, key=lambda ev: float(ev.get("confidence", 0.0) or 0.0))
            item["focus_t_start"] = max(t_s, round(float(primary.get("t_start", t_s)) - 0.5, 2))
            item["focus_t_end"] = min(t_e, round(float(primary.get("t_end", t_e)) + 0.5, 2))
            if primary.get("peak_timestamp") is not None:
                item["peak_t"] = round(float(primary["peak_timestamp"]), 2)
        elif (
            vlm_status != "refuted"
            and (fused_risk >= risk_threshold or vlm_confirmed)
            and (t_e - t_s) > 3.5
            and (tags or vlm_reason)
        ):
            needs_localization = True
        enriched.append(item)

    if needs_localization:
        def _localize_needed() -> None:
            frames_by_scene: dict[str, list[dict]] = {}
            try:
                tbl_frames = db_manager.get_table("video_frames_v2")
                try:
                    q = tbl_frames.search().where(f"video_id = '{video_id}'")
                    if hasattr(q, "select"):
                        q = q.select(["scene_id", "timestamp", "siglip2_vector"])
                    frame_rows = q.limit(200000).to_list()
                except Exception:
                    frame_rows = [
                        fr for fr in tbl_frames.to_arrow().to_pylist()
                        if str(fr.get("video_id")) == video_id
                    ]
                for fr in frame_rows:
                    frames_by_scene.setdefault(str(fr.get("scene_id") or ""), []).append(fr)
            except Exception as exc:
                logger.debug(f"Frame load for anomaly localization failed: {exc}")
                return

            for item in enriched:
                if "focus_t_start" in item or item["vlm_status"] == "refuted":
                    continue
                if not (item["fused_risk_score"] >= risk_threshold or item["vlm_confirmed"]):
                    continue
                loc = localize_scene_subwindow(
                    video_id=video_id,
                    scene_id=item["scene_id"],
                    t_start=item["t_start"],
                    t_end=item["t_end"],
                    action_tags=item["action_tags"],
                    vlm_reason=item["vlm_reason"],
                    scene_frames=frames_by_scene.get(item["scene_id"], []),
                )
                if loc:
                    item.update(loc)

        await run_in_threadpool(_localize_needed)

    high_risk_count = sum(1 for item in enriched if item["fused_risk_score"] >= risk_threshold)
    filtered = [item for item in enriched if item["fused_risk_score"] >= effective_min]
    if action_tag:
        wanted = str(action_tag).strip().casefold()
        filtered = [
            item for item in filtered
            if wanted in {str(t).casefold() for t in item["action_tags"]}
            or item["behavior_label"].casefold() == wanted
        ]
    if confirmed_only:
        filtered = [
            item for item in filtered
            if item["vlm_status"] == "confirmed" or item["vlm_confirmed"] is True
        ]
    filtered.sort(key=lambda item: (-item["fused_risk_score"], item["t_start"]))

    return {
        "video_id": video_id,
        "risk_threshold": risk_threshold,
        "total_scenes_triaged": len(triage_rows),
        "high_risk_count": high_risk_count,
        "alerts": filtered,
    }

