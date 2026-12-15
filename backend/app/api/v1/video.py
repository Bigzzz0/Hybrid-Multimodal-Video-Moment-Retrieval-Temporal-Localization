import datetime
import json
import os
import re
import shutil
import subprocess
import threading
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import APIRouter, Request, HTTPException, status, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from app.core.config import settings
from app.core.logger import logger
from app.db.connection import db_manager
from app.db.schemas import TriageReviewRequest, VideoMetadata
from app.retrieval.anomaly_localizer import invalidate_video_localization, localize_scene_subwindow
from app.utils.video_stream import range_requests_response

router = APIRouter()

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9_:-]{1,128}$")
_triage_review_lock = threading.Lock()


def _validate_video_id(video_id: str) -> str:
    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid video_id format.")
    return video_id


def _validate_scene_id(scene_id: str) -> str:
    if not scene_id or not _SCENE_ID_RE.match(scene_id):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid scene_id format.")
    return scene_id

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

    with _triage_review_lock:
        try:
            db_manager.get_table("triage_reviews_v1").delete(f"video_id = '{video_id}'")
        except Exception as e:
            logger.warning(f"Notice while deleting from triage_reviews_v1: {e}")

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


def _load_reviews_map(video_id: Optional[str] = None) -> Dict[tuple[str, str], Dict[str, str]]:
    """Load persisted operator triage reviews keyed by (video_id, scene_id)."""
    try:
        tbl = db_manager.get_table("triage_reviews_v1")
    except Exception:
        return {}
    try:
        q = tbl.search()
        if video_id:
            q = q.where(f"video_id = '{video_id}'")
        rows = q.limit(200000).to_list()
    except Exception:
        try:
            rows = tbl.to_arrow().to_pylist()
            if video_id:
                rows = [r for r in rows if str(r.get("video_id") or "") == str(video_id)]
        except Exception:
            return {}

    reviews: Dict[tuple[str, str], Dict[str, str]] = {}
    for row in rows:
        vid = str(row.get("video_id") or "")
        sid = str(row.get("scene_id") or "")
        if not vid or not sid:
            continue
        reviews[(vid, sid)] = {
            "status": str(row.get("status") or "pending"),
            "note": str(row.get("note") or ""),
            "updated_at": str(row.get("updated_at") or ""),
        }
    return reviews


def _pick_scene_thumbnails(alerts: List[dict]) -> Dict[tuple[str, str], str]:
    """Fetch one nearest-to-focus thumbnail URL per surviving cross-video alert without loading vectors."""
    targets: Dict[tuple[str, str], float] = {}
    wanted_vids: set[str] = set()
    for item in alerts:
        vid = str(item.get("video_id") or "")
        sid = str(item.get("scene_id") or "")
        if not vid or not sid:
            continue
        f_start = float(item.get("focus_t_start", item.get("t_start", 0.0)) or 0.0)
        f_end = float(item.get("focus_t_end", item.get("t_end", f_start)) or f_start)
        targets[(vid, sid)] = 0.5 * (f_start + f_end)
        wanted_vids.add(vid)
    if not targets:
        return {}

    cols = ["video_id", "scene_id", "timestamp", "frame_path"]
    frame_rows: List[dict] = []
    try:
        tbl_frames = db_manager.get_table("video_frames_v2")
        try:
            frame_rows = tbl_frames.to_lance().to_table(columns=cols).to_pylist()
        except Exception:
            try:
                q = tbl_frames.search()
                if hasattr(q, "select"):
                    q = q.select(cols)
                frame_rows = q.limit(200000).to_list()
            except Exception:
                frame_rows = tbl_frames.to_arrow(columns=cols).to_pylist()
    except Exception as exc:
        logger.debug(f"Thumbnail projection lookup skipped: {exc}")
        return {}

    best_frame: Dict[tuple[str, str], tuple[float, str]] = {}
    for fr in frame_rows:
        vid = str(fr.get("video_id") or "")
        sid = str(fr.get("scene_id") or "")
        key = (vid, sid)
        if vid not in wanted_vids or key not in targets:
            continue
        fp = str(fr.get("frame_path") or "")
        if not fp:
            continue
        dist = abs(float(fr.get("timestamp", 0.0) or 0.0) - targets[key])
        prev = best_frame.get(key)
        if prev is None or dist < prev[0]:
            best_frame[key] = (dist, fp)

    return {
        key: f"/api/v1/videos/frame-preview?path={urllib.parse.quote(fp)}"
        for key, (_, fp) in best_frame.items()
    }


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


def _read_triage_rows(table_name: str, video_id: Optional[str]) -> List[dict]:
    try:
        tbl = db_manager.get_table(table_name)
    except Exception:
        return []
    try:
        q = tbl.search()
        if video_id:
            q = q.where(f"video_id = '{video_id}'")
        return q.limit(200000).to_list()
    except Exception:
        try:
            rows = tbl.to_arrow().to_pylist()
            if video_id:
                return [r for r in rows if str(r.get("video_id") or "") == str(video_id)]
            return rows
        except Exception:
            return []


def _load_triage_alerts_sync(
    video_id: Optional[str],
    min_risk: float,
    only_high_risk: bool,
    action_tag: Optional[str],
    confirmed_only: bool,
    limit: Optional[int] = None,
) -> dict:
    tbl_videos = db_manager.get_table("videos")
    try:
        all_videos = tbl_videos.to_arrow().to_pylist()
    except Exception:
        all_videos = tbl_videos.search().limit(10000).to_list()

    filename_by_vid = {
        str(v["id"]): str(v.get("filename") or "")
        for v in all_videos
        if v.get("id")
    }
    if video_id is not None and video_id not in filename_by_vid:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    raw_v2 = _read_triage_rows("d1_triage_v2", video_id)
    v2_by_vid: Dict[str, List[dict]] = {}
    for row in raw_v2:
        r_vid = str(row.get("video_id") or "")
        r_sid = str(row.get("scene_id") or "")
        if r_vid in filename_by_vid and r_sid and (video_id is None or r_vid == video_id):
            v2_by_vid.setdefault(r_vid, []).append(row)

    triage_rows: List[dict] = []
    for r_rows in v2_by_vid.values():
        triage_rows.extend(r_rows)

    missing_vids = (
        {video_id} - set(v2_by_vid.keys())
        if video_id is not None
        else set(filename_by_vid.keys()) - set(v2_by_vid.keys())
    )
    if missing_vids:
        raw_v1 = _read_triage_rows("d1_triage_v1", video_id)
        for row in raw_v1:
            r_vid = str(row.get("video_id") or "")
            r_sid = str(row.get("scene_id") or "")
            if r_vid in missing_vids and r_sid:
                triage_rows.append(row)

    triaged_vids = sorted({str(r.get("video_id") or "") for r in triage_rows if r.get("video_id")})
    from app.retrieval.vlm_artifacts import vlm_artifact_store
    try:
        if video_id is not None:
            cap_rows = vlm_artifact_store.caption_rows(
                video_id, settings.CAPTION_PRIMARY_BACKEND, require_ready=False
            )
            cap_by_key = {(video_id, str(r.get("id", ""))): str(r.get("caption", "") or "") for r in cap_rows}
        else:
            cap_by_key = vlm_artifact_store.caption_rows_bulk(
                triaged_vids, settings.CAPTION_PRIMARY_BACKEND, require_ready=False
            )
    except Exception:
        cap_by_key = {}

    reviews_by_key = _load_reviews_map(video_id)
    risk_threshold = float(settings.D1_RISK_THRESHOLD)
    min_risk_val = float(getattr(min_risk, "default", min_risk) or 0.0)
    only_high_val = bool(getattr(only_high_risk, "default", only_high_risk))
    effective_min = risk_threshold if only_high_val else min_risk_val

    enriched: List[dict] = []
    needs_localization = False
    for r in triage_rows:
        vid = str(r.get("video_id") or "")
        sid = str(r.get("scene_id") or "")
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
            "video_id": vid,
            "video_filename": filename_by_vid.get(vid, ""),
            "scene_id": sid,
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
            "caption_summary": _format_caption_summary(cap_by_key.get((vid, sid), "")),
            "review": reviews_by_key.get((vid, sid)),
        }
        if kin_events:
            primary = max(kin_events, key=lambda ev: float(ev.get("confidence", 0.0) or 0.0))
            item["focus_t_start"] = max(t_s, round(float(primary.get("t_start", t_s)) - 0.5, 2))
            item["focus_t_end"] = min(t_e, round(float(primary.get("t_end", t_e)) + 0.5, 2))
            if primary.get("peak_timestamp") is not None:
                item["peak_t"] = round(float(primary["peak_timestamp"]), 2)
        elif (
            video_id is not None
            and vlm_status != "refuted"
            and (fused_risk >= risk_threshold or vlm_confirmed)
            and (t_e - t_s) > 3.5
            and (tags or vlm_reason)
        ):
            needs_localization = True
        enriched.append(item)

    if video_id is not None and needs_localization:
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
        except Exception as exc:
            logger.debug(f"Frame load for anomaly localization failed: {exc}")

    high_risk_count = sum(1 for item in enriched if item["fused_risk_score"] >= risk_threshold)
    confirmed_vlm_count = sum(1 for item in enriched if item["vlm_status"] == "confirmed" or item["vlm_confirmed"])
    needs_review_count = sum(1 for item in enriched if item["vlm_status"] == "needs_review")
    refuted_vlm_count = sum(1 for item in enriched if item["vlm_status"] == "refuted")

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
    filtered.sort(key=lambda item: (-item["fused_risk_score"], item["video_filename"], item["t_start"]))

    limit_raw = getattr(limit, "default", limit)
    limit_val = int(limit_raw) if limit_raw is not None else None
    truncated = False
    if limit_val is not None and len(filtered) > limit_val:
        filtered = filtered[:limit_val]
        truncated = True

    if video_id is None and filtered:
        thumbs = _pick_scene_thumbnails(filtered)
        for item in filtered:
            thumb_url = thumbs.get((item["video_id"], item["scene_id"]))
            if thumb_url:
                item["thumbnail_url"] = thumb_url

    return {
        "scope": "video" if video_id is not None else "all",
        "video_id": video_id or "",
        "video_filename": filename_by_vid.get(video_id, "") if video_id is not None else "",
        "videos_count": len(filename_by_vid),
        "triaged_videos_count": len(triaged_vids),
        "risk_threshold": risk_threshold,
        "total_scenes_triaged": len(triage_rows),
        "high_risk_count": high_risk_count,
        "confirmed_vlm_count": confirmed_vlm_count,
        "needs_review_count": needs_review_count,
        "refuted_vlm_count": refuted_vlm_count,
        "truncated": truncated,
        "alerts": filtered,
    }


@router.get("/triage-alerts")
async def get_all_triage_alerts(
    min_risk: float = Query(default=0.0, ge=0.0, le=1.0),
    only_high_risk: bool = Query(default=False),
    action_tag: Optional[str] = None,
    confirmed_only: bool = False,
    limit: Optional[int] = Query(default=None, ge=1, le=5000),
):
    """Return Stage 2 LiquidAI d1-3B + kinematics + VLM alerts aggregated across all triaged videos."""
    return await run_in_threadpool(
        _load_triage_alerts_sync,
        None,
        min_risk,
        only_high_risk,
        action_tag,
        confirmed_only,
        limit,
    )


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
    return await run_in_threadpool(
        _load_triage_alerts_sync,
        video_id,
        min_risk,
        only_high_risk,
        action_tag,
        confirmed_only,
        None,
    )


@router.put("/{video_id}/triage-alerts/{scene_id}/review")
async def save_triage_alert_review(
    video_id: str,
    scene_id: str,
    payload: TriageReviewRequest,
):
    """Persist operator triage decision and note for a scene into LanceDB table triage_reviews_v1."""
    _validate_video_id(video_id)
    _validate_scene_id(scene_id)

    def _upsert_sync() -> dict:
        tbl_videos = db_manager.get_table("videos")
        try:
            v_matches = tbl_videos.search().where(f"id = '{video_id}'").limit(1).to_list()
        except Exception:
            v_matches = [r for r in tbl_videos.to_arrow().to_pylist() if str(r.get("id")) == video_id]
        if not v_matches:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

        scene_found = False
        for tbl_name in ("d1_triage_v2", "d1_triage_v1", "scenes_v2"):
            for r in _read_triage_rows(tbl_name, video_id):
                cand_sid = str(r.get("scene_id") or r.get("id") or "")
                if cand_sid == scene_id:
                    scene_found = True
                    break
            if scene_found:
                break
        if not scene_found:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scene not found for video.")

        review_id = f"{video_id}:{scene_id}"
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        record = {
            "id": review_id,
            "video_id": video_id,
            "scene_id": scene_id,
            "status": str(payload.status),
            "note": str(payload.note or "").strip(),
            "updated_at": now_iso,
        }

        with _triage_review_lock:
            tbl = db_manager.get_table("triage_reviews_v1")
            if hasattr(tbl, "merge_insert"):
                tbl.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute([record])
            else:
                try:
                    safe_id = review_id.replace("'", "''")
                    tbl.delete(f"id = '{safe_id}'")
                except Exception:
                    pass
                tbl.add([record])

        return {"status": "ok", "review": record}

    return await run_in_threadpool(_upsert_sync)

