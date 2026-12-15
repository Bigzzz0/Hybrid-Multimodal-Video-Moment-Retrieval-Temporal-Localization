"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "./api";
import type { CaptionStatus, VideoKeyframeItem, VideoMetadata } from "./types";

const ACTIVE_VIDEO_STORAGE_KEY = "vmr_active_video_id";

export function getStoredActiveVideoId(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(ACTIVE_VIDEO_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredActiveVideoId(videoId: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (videoId) {
      window.localStorage.setItem(ACTIVE_VIDEO_STORAGE_KEY, videoId);
    } else {
      window.localStorage.removeItem(ACTIVE_VIDEO_STORAGE_KEY);
    }
  } catch {}
}

function syncUrlVideoId(videoId: string | null): void {
  if (typeof window === "undefined") return;
  try {
    const url = new URL(window.location.href);
    if (videoId) {
      url.searchParams.set("videoId", videoId);
    } else {
      url.searchParams.delete("videoId");
    }
    window.history.replaceState({}, "", url.toString());
  } catch {}
}

export interface SelectVideoOptions {
  preserveSearch?: boolean;
}

export interface UseVideoWorkspaceOptions {
  onVideoChanged?: (video: VideoMetadata | null, options?: SelectVideoOptions) => void;
  onVideoDeleted?: (videoId: string) => void;
}

export function useVideoWorkspace(options?: UseVideoWorkspaceOptions) {
  const [videos, setVideos] = useState<VideoMetadata[]>([]);
  const [selectedVideo, setSelectedVideoState] = useState<VideoMetadata | null>(null);
  const [keyframeRecords, setKeyframeRecords] = useState<VideoKeyframeItem[]>([]);
  const [isLoadingVideos, setIsLoadingVideos] = useState(true);

  // Shared modals
  const [showUploadModal, setShowUploadModal] = useState(false);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const [videoToDelete, setVideoToDelete] = useState<VideoMetadata | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const selectedVideoRef = useRef<VideoMetadata | null>(null);
  selectedVideoRef.current = selectedVideo;
  const onVideoChangedRef = useRef(options?.onVideoChanged);
  onVideoChangedRef.current = options?.onVideoChanged;
  const onVideoDeletedRef = useRef(options?.onVideoDeleted);
  onVideoDeletedRef.current = options?.onVideoDeleted;

  const selectVideo = useCallback((video: VideoMetadata | null, selectOptions?: SelectVideoOptions) => {
    setSelectedVideoState(video);
    setStoredActiveVideoId(video?.id ?? null);
    syncUrlVideoId(video?.id ?? null);
    onVideoChangedRef.current?.(video, selectOptions);
  }, []);

  const fetchVideos = useCallback(
    async (preferVideoId?: string) => {
      try {
        const data = await apiClient.getVideos();
        setVideos(data);

        if (data.length === 0) {
          selectVideo(null);
          return data;
        }

        // Priority: explicit preferVideoId -> URL ?videoId= (initial) -> current selected -> localStorage -> data[0]
        const urlVideoId =
          typeof window !== "undefined"
            ? new URLSearchParams(window.location.search).get("videoId")
            : null;
        const candidateIds = [
          preferVideoId,
          selectedVideoRef.current?.id,
          urlVideoId,
          getStoredActiveVideoId(),
        ].filter(Boolean) as string[];

        let next: VideoMetadata | undefined;
        for (const cid of candidateIds) {
          const found = data.find((v) => v.id === cid);
          if (found) {
            next = found;
            break;
          }
        }
        if (!next) {
          next = data[0];
        }

        if (!selectedVideoRef.current || selectedVideoRef.current.id !== next.id || preferVideoId) {
          selectVideo(next);
        }
        return data;
      } catch (e) {
        console.error("Failed to load videos:", e);
        return [];
      } finally {
        setIsLoadingVideos(false);
      }
    },
    [selectVideo]
  );

  useEffect(() => {
    void fetchVideos();
  }, [fetchVideos]);

  // Fetch keyframes whenever selected video changes (stale-request safe)
  useEffect(() => {
    const vid = selectedVideo?.id;
    if (!vid) {
      setKeyframeRecords([]);
      return;
    }
    let cancelled = false;
    apiClient
      .getVideoKeyframes(vid)
      .then((kfs) => {
        if (!cancelled) setKeyframeRecords(kfs || []);
      })
      .catch(() => {
        if (!cancelled) setKeyframeRecords([]);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedVideo?.id]);

  const handleUploadSuccess = useCallback(
    async (newVideoId: string) => {
      setShowUploadModal(false);
      await fetchVideos(newVideoId);
    },
    [fetchVideos]
  );

  const handleRequestDelete = useCallback((video: VideoMetadata) => {
    setVideoToDelete(video);
    setDeleteError(null);
    setShowDeleteConfirm(true);
  }, []);

  const handleCancelDelete = useCallback(() => {
    setShowDeleteConfirm(false);
    setVideoToDelete(null);
    setDeleteError(null);
  }, []);

  const handleConfirmDelete = useCallback(async () => {
    const target = videoToDelete || selectedVideoRef.current;
    if (!target) return;

    setIsDeleting(true);
    setDeleteError(null);
    try {
      await apiClient.deleteVideo(target.id);
      onVideoDeletedRef.current?.(target.id);
      setShowDeleteConfirm(false);
      setVideoToDelete(null);

      const wasSelected = selectedVideoRef.current?.id === target.id;
      if (wasSelected) {
        setStoredActiveVideoId(null);
        syncUrlVideoId(null);
        selectedVideoRef.current = null;
      }

      const remaining = await apiClient.getVideos();
      setVideos(remaining);
      if (wasSelected) {
        selectVideo(remaining.length > 0 ? remaining[0] : null);
      }
    } catch (err: any) {
      console.error("Delete video failed:", err);
      const detail = err?.response?.data?.detail;
      setDeleteError(typeof detail === "string" ? detail : "ลบวิดีโอไม่สำเร็จ กรุณาลองใหม่อีกครั้ง");
    } finally {
      setIsDeleting(false);
    }
  }, [videoToDelete, selectVideo]);

  return {
    videos,
    selectedVideo,
    keyframeRecords,
    isLoadingVideos,
    selectVideo,
    fetchVideos,
    showUploadModal,
    setShowUploadModal,
    handleUploadSuccess,
    showDeleteConfirm,
    videoToDelete,
    isDeleting,
    deleteError,
    handleRequestDelete,
    handleCancelDelete,
    handleConfirmDelete,
  };
}

const TERMINAL_CAPTION_STATUSES = new Set([
  "ready",
  "error",
  "cancelled",
  "interrupted",
  "unavailable",
]);

export interface UseCaptionStatusOptions {
  /** Called once whenever status transitions from running/pending to ready/error. */
  onTransitionToTerminal?: (status: CaptionStatus) => void;
  /** Called on each polling tick while running/pending so /events can show incremental updates. */
  onRunningTick?: (status: CaptionStatus) => void;
}

/**
 * Chained setTimeout polling hook for Phase 2 (d1-3B triage + Qwen3-VL-8B confirmation).
 * Stops polling once terminal, avoids overlapping requests, and supports a short grace window
 * right after upload or rebuild trigger while backend flips unavailable -> running.
 */
export function useCaptionStatus(
  videoId?: string,
  options?: UseCaptionStatusOptions
) {
  const [captionStatus, setCaptionStatus] = useState<CaptionStatus | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [pollTrigger, setPollTrigger] = useState(0);

  const graceUntilRef = useRef<number>(0);
  const prevStatusRef = useRef<string | null>(null);
  const onTerminalRef = useRef(options?.onTransitionToTerminal);
  const onRunningTickRef = useRef(options?.onRunningTick);
  onTerminalRef.current = options?.onTransitionToTerminal;
  onRunningTickRef.current = options?.onRunningTick;

  const pokePolling = useCallback((graceMs: number = 10000) => {
    graceUntilRef.current = Date.now() + graceMs;
    setPollTrigger((n) => n + 1);
  }, []);

  useEffect(() => {
    if (!videoId) {
      setCaptionStatus(null);
      prevStatusRef.current = null;
      return;
    }

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    prevStatusRef.current = null;

    const tick = async () => {
      try {
        const next = await apiClient.getCaptionStatus(videoId);
        if (cancelled) return;

        const prev = prevStatusRef.current;
        const curr = next?.status || "unavailable";
        prevStatusRef.current = curr;
        setCaptionStatus(next);

        const isActive = curr === "running" || curr === "pending";
        if (isActive) {
          onRunningTickRef.current?.(next);
        } else if ((prev === "running" || prev === "pending") && (curr === "ready" || curr === "error")) {
          onTerminalRef.current?.(next);
        }

        const inGrace = Date.now() < graceUntilRef.current;
        if (!cancelled && (isActive || (inGrace && curr === "unavailable"))) {
          timer = setTimeout(tick, 3000);
        }
      } catch {
        if (!cancelled && Date.now() < graceUntilRef.current) {
          timer = setTimeout(tick, 3000);
        }
      }
    };

    void tick();

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [videoId, pollTrigger]);

  const triggerRebuild = useCallback(
    async (maxFrames: number = 8, force: boolean = true) => {
      if (!videoId || isSubmitting) return;
      setIsSubmitting(true);
      try {
        await apiClient.rebuildCaptions(videoId, maxFrames, force);
        setCaptionStatus((prev) =>
          prev
            ? {
                ...prev,
                status: "running",
                completed_count: force ? 0 : prev.completed_count,
                progress_percent: force ? 0 : prev.progress_percent,
              }
            : null
        );
        prevStatusRef.current = "running";
        pokePolling(12000);
      } finally {
        setIsSubmitting(false);
      }
    },
    [videoId, isSubmitting, pokePolling]
  );

  const triggerCancel = useCallback(async () => {
    if (!videoId || isCancelling) return;
    setIsCancelling(true);
    try {
      await apiClient.cancelCaptions(videoId);
      graceUntilRef.current = 0;
      const next = await apiClient.getCaptionStatus(videoId);
      prevStatusRef.current = next.status;
      setCaptionStatus(next);
    } finally {
      setIsCancelling(false);
    }
  }, [videoId, isCancelling]);

  const isRunning = captionStatus?.status === "running" || captionStatus?.status === "pending";
  const isTerminal = !captionStatus || TERMINAL_CAPTION_STATUSES.has(captionStatus.status);

  return {
    captionStatus,
    isRunning,
    isTerminal,
    isSubmitting,
    isCancelling,
    triggerRebuild,
    triggerCancel,
    pokePolling,
  };
}
