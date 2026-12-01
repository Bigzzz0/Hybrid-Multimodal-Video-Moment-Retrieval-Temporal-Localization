from __future__ import annotations

import threading
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from app.core.config import settings
from app.db.connection import db_manager
from app.inference.client import inference_client
from app.inference.vlm_registry import get_variant
from app.pipeline.ingestion_manager import ingestion_manager
from app.retrieval.vlm_artifacts import vlm_artifact_store

router = APIRouter()
_rebuild_lock = threading.Lock()


def _video_exists(video_id: str) -> bool:
    rows = db_manager.get_table("videos").search().where(f"id = '{video_id}'").limit(1).to_list()
    return bool(rows)


@router.get("/{video_id}/caption-status")
def caption_status(video_id: str) -> Dict[str, Any]:
    if not _video_exists(video_id):
        raise HTTPException(status_code=404, detail="video not found")
    primary = get_variant(settings.CAPTION_PRIMARY_BACKEND)
    fallback_backend = str(settings.CAPTION_FALLBACK_BACKEND or "").strip()
    metadata = vlm_artifact_store.metadata(video_id, primary.backend) or {}
    status = metadata.get("build_status", metadata.get("status", "unavailable"))
    # Backfill workers may run in a separate process (for example through the
    # resumable CLI), so the metadata row is only a checkpoint. Count the
    # scene artifacts themselves to expose live progress without requiring the
    # worker to be restarted or to share Python memory with the API process.
    pending_version = str(metadata.get("pending_artifact_version") or "")
    active_version = str(metadata.get("active_artifact_version") or "")
    observed_version = pending_version if status in {"running", "pending"} and pending_version else active_version
    observed_rows = vlm_artifact_store.caption_rows(
        video_id,
        primary.backend,
        require_ready=False,
        artifact_version=observed_version or None,
    )
    observed_count = len({str(row.get("id", "")) for row in observed_rows if row.get("id")})
    expected_count = int(metadata.get("expected_count", 0) or 0)
    completed_count = max(int(metadata.get("completed_count", 0) or 0), observed_count)
    progress_percent = int((completed_count / expected_count) * 100) if expected_count else 0

    # Auto self-healing for ghost/orphan jobs left behind by reloads/crashes
    is_actively_running = ingestion_manager.is_caption_job_running(video_id)
    if status in {"running", "pending"} and not is_actively_running:
        if expected_count > 0 and completed_count >= expected_count:
            status = "ready"
            vlm_artifact_store.set_metadata(
                video_id=video_id,
                variant=primary,
                expected_count=expected_count,
                completed_count=completed_count,
                status="ready",
                build_status="ready",
                active_artifact_version=observed_version or settings.VLM_ARTIFACT_VERSION,
                pending_artifact_version="",
            )
        else:
            status = "interrupted"
            vlm_artifact_store.set_metadata(
                video_id=video_id,
                variant=primary,
                expected_count=expected_count,
                completed_count=completed_count,
                status="interrupted" if not active_version else "ready",
                build_status="interrupted",
                error_message=f"Processing was interrupted at scene {completed_count}/{expected_count}. Click Rebuild to resume.",
                active_artifact_version=active_version,
                pending_artifact_version=observed_version,
            )

    worker = inference_client.health()
    worker_models = worker.get("models", {}) if isinstance(worker, dict) else {}
    return {
        "video_id": video_id,
        "status": status,
        "expected_count": expected_count,
        "completed_count": completed_count,
        "progress_percent": min(100, max(0, progress_percent)),
        "fallback_count": int(metadata.get("fallback_count", 0) or 0),
        "active_backend": primary.backend,
        "active_model_id": primary.model_id,
        "fallback_backend": fallback_backend,
        "artifact_version": settings.CAPTION_ARTIFACT_VERSION,
        "worker": worker,
        "current_model": worker_models.get("current_model", ""),
        "current_task": worker_models.get("current_task", ""),
        "cascade_stage": worker_models.get("cascade_stage", "idle"),
        "warnings": [metadata["error_message"]] if metadata.get("error_message") else [],
    }


@router.post("/{video_id}/captions/rebuild")
def rebuild_captions(
    video_id: str,
    max_frames: int = Query(default=8, ge=2, le=32),
    force: bool = Query(default=True),
) -> Dict[str, Any]:
    if not _video_exists(video_id):
        raise HTTPException(status_code=404, detail="video not found")
    with _rebuild_lock:
        if ingestion_manager.is_caption_job_running(video_id):
            return {
                "status": "already_running",
                "video_id": video_id,
                "resume": not force,
                "max_frames": max_frames,
                "message": "Anomaly triage & captioning is already running for this video.",
            }
        ingestion_manager.active_caption_jobs.add(str(video_id))
        ingestion_manager.cancelled_caption_jobs.discard(str(video_id))
        thread = threading.Thread(
            target=ingestion_manager.process_video_primary_captions,
            kwargs={"video_id": video_id, "max_frames_per_scene": max_frames, "force": force},
            daemon=True,
        )
        thread.start()
    return {
        "status": "started",
        "video_id": video_id,
        "resume": not force,
        "max_frames": max_frames,
        "message": f"Anomaly triage & caption rebuild started in background with {max_frames} frames/scene.",
    }


@router.post("/{video_id}/captions/cancel")
def cancel_captions(video_id: str) -> Dict[str, Any]:
    if not _video_exists(video_id):
        raise HTTPException(status_code=404, detail="video not found")
    ingestion_manager.cancel_caption_job(video_id)
    return {
        "status": "cancelled",
        "video_id": video_id,
        "message": "Caption generation cancelled successfully.",
    }

