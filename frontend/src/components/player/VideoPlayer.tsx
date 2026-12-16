"use client";

import React, { useRef, useEffect, useState } from "react";
import {
  Play,
  Pause,
  RotateCcw,
  Volume2,
  VolumeX,
  Maximize,
  Repeat,
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
  Gauge,
  ChartSpline,
  ListRestart,
} from "lucide-react";
import { TimelineHeatmap } from "./TimelineHeatmap";
import { GroundingEvidence, MomentItem, VideoKeyframeItem, VideoMetadata } from "@/lib/types";
import { apiClient } from "@/lib/api";
import { useLanguage } from "@/lib/language";

interface VideoPlayerProps {
  streamUrl: string;
  duration: number;
  seekTime?: number | null;
  seekSeq?: number;
  highlightInterval?: [number, number] | null;
  heatmapData: number[];
  heatmapLabel?: string;
  heatmapTone?: "relevance" | "risk";
  moments?: MomentItem[];
  keyframeRecords?: VideoKeyframeItem[];
  fps?: number;
  isCinemaMode?: boolean;
  onToggleCinemaMode?: () => void;
  onBoundaryChange?: (newStart: number, newEnd: number) => void;
  boundaryAdjusted?: boolean;
  contextExpanded?: boolean;
  onResetBoundary?: () => void;
  groundingEvidence?: GroundingEvidence[];
  videoMetadata?: VideoMetadata | null;
  activeMoment?: MomentItem | null;
  searchQuery?: string;
}

export const VideoPlayer: React.FC<VideoPlayerProps> = ({
  streamUrl,
  duration,
  seekTime,
  seekSeq = 0,
  highlightInterval,
  heatmapData,
  heatmapLabel,
  heatmapTone = "relevance",
  moments = [],
  keyframeRecords = [],
  fps = 25,
  isCinemaMode = false,
  onToggleCinemaMode,
  onBoundaryChange,
  boundaryAdjusted = false,
  contextExpanded = false,
  onResetBoundary,
  groundingEvidence = [],
  videoMetadata,
  activeMoment,
  searchQuery,
}) => {
  const { language, t } = useLanguage();
  const isThai = language === "th";
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [isMuted, setIsMuted] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [clipMode, setClipMode] = useState<"once" | "loop" | null>(null);
  const [playbackBlocked, setPlaybackBlocked] = useState(false);
  const [exportFailed, setExportFailed] = useState(false);
  const [maskEnabled, setMaskEnabled] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [isExportingCurrent, setIsExportingCurrent] = useState(false);
  const [groundingArtifact, setGroundingArtifact] = useState<any>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastTrackRef = useRef<string | null>(null);
  const pendingSeekRef = useRef<number | null>(null);
  const prevStreamUrlRef = useRef<string>(streamUrl);
  const isLoadingSourceRef = useRef<boolean>(false);

  // Grounding track sync
  useEffect(() => {
    const evidence = groundingEvidence.find(
      (item) => currentTime >= item.t_start - 0.25 && currentTime <= item.t_end + 0.25
    );
    if (!evidence || !maskEnabled) {
      setGroundingArtifact(null);
      lastTrackRef.current = null;
      return;
    }
    if (lastTrackRef.current === `${evidence.track_id}:${Math.floor(currentTime * 2)}`) return;
    lastTrackRef.current = `${evidence.track_id}:${Math.floor(currentTime * 2)}`;
    apiClient
      .getGroundingTrack(evidence.track_id, currentTime)
      .then(setGroundingArtifact)
      .catch(() => setGroundingArtifact(null));
  }, [currentTime, groundingEvidence, maskEnabled]);

  // Grounding SAM Mask Canvas Drawing
  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const parent = canvas.parentElement;
    if (!parent) return;
    const width = parent.clientWidth;
    const height = parent.clientHeight;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, width, height);

    // Note: Bounding box drawing temporarily disabled per user instruction
    if (!groundingArtifact || !maskEnabled) return;
  }, [groundingArtifact, maskEnabled]);

  const play = React.useCallback((video: HTMLVideoElement) => {
    const source = video.currentSrc;
    void video.play()?.catch((error) => {
      // A new seek or pause can interrupt play without a playback failure.
      if (error?.name !== "AbortError" && source === video.currentSrc && video.paused) {
        setPlaybackBlocked(true);
      }
    });
  }, []);

  // Handle external seek requests (supports repeat-clicking same timestamp via seekSeq)
  // Run before the prevStreamUrlRef update below so same-render src + seekTime changes
  // defer the seek until onLoadedMetadata instead of being wiped by browser reload.
  useEffect(() => {
    if (seekTime === null || seekTime === undefined || !videoRef.current) return;
    setClipMode(null);
    const videoEl = videoRef.current;
    const isSourceChanging = prevStreamUrlRef.current !== streamUrl;
    if (isSourceChanging || isLoadingSourceRef.current || (typeof videoEl.readyState === "number" && videoEl.readyState === 0)) {
      pendingSeekRef.current = seekTime;
      setCurrentTime(seekTime);
      return;
    }
    pendingSeekRef.current = null;
    videoEl.currentTime = seekTime;
    setCurrentTime(seekTime);
    play(videoEl);
  }, [seekTime, seekSeq, streamUrl, play]);

  // Reset transient player state when video source changes
  useEffect(() => {
    if (prevStreamUrlRef.current === streamUrl) return;
    prevStreamUrlRef.current = streamUrl;
    isLoadingSourceRef.current = true;
    setIsPlaying(false);
    setClipMode(null);
    setPlaybackBlocked(false);
    setExportFailed(false);
    setGroundingArtifact(null);
    lastTrackRef.current = null;
    if (seekTime === null || seekTime === undefined) {
      pendingSeekRef.current = null;
      setCurrentTime(0);
    }
  }, [streamUrl, seekTime]);

  const handleLoadedMetadata = () => {
    isLoadingSourceRef.current = false;
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackSpeed;
    }
    if (pendingSeekRef.current === null || !videoRef.current) return;
    const target = pendingSeekRef.current;
    pendingSeekRef.current = null;
    videoRef.current.currentTime = target;
    setCurrentTime(target);
    play(videoRef.current);
  };

  // Playback rate
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackSpeed;
    }
  }, [playbackSpeed]);

  const clipStart = highlightInterval?.[0];
  const clipEnd = highlightInterval?.[1];
  const hasClip = clipStart !== undefined && clipEnd !== undefined && clipEnd > clipStart;

  useEffect(() => {
    setClipMode(null);
  }, [clipStart, clipEnd]);

  const togglePlay = () => {
    const video = videoRef.current;
    if (!video) return;
    if (isPlaying) video.pause();
    else play(video);
  };

  const handleSeek = (time: number) => {
    const video = videoRef.current;
    if (!video) return;
    // A deliberate jump should never snap the user back into the old selection.
    if (clipMode === "once" || !hasClip || time < clipStart || time >= clipEnd) setClipMode(null);
    if (video.readyState === 0 && pendingSeekRef.current !== null) pendingSeekRef.current = time;
    video.currentTime = time;
    setCurrentTime(time);
  };

  const playClip = (mode: "once" | "loop") => {
    const video = videoRef.current;
    if (!video || !hasClip) return;
    if (mode === "loop" && clipMode === "loop") {
      setClipMode(null);
      return;
    }
    handleSeek(clipStart);
    setClipMode(mode);
    play(video);
  };

  const handleTimeUpdate = () => {
    const video = videoRef.current;
    if (!video) return;
    if (hasClip && clipMode && video.currentTime >= clipEnd) {
      if (clipMode === "loop") {
        const atEnd = video.ended;
        video.currentTime = clipStart;
        if (atEnd) play(video);
      } else {
        video.pause();
        video.currentTime = clipEnd;
        setClipMode(null);
      }
    }
    setCurrentTime(video.currentTime);
  };

  const frameRate = Number.isFinite(fps) && fps > 0 ? fps : 25;
  const handleStepFrame = (frames: number) => {
    const video = videoRef.current;
    if (!video) return;
    video.pause();
    handleSeek(Math.max(0, Math.min(duration, video.currentTime + frames / frameRate)));
  };

  // Follow the shortcut guide without stealing keystrokes from forms or dialogs.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      const target = event.target instanceof HTMLElement ? event.target : document.activeElement;
      if (target?.closest('input, textarea, select, [contenteditable="true"], [role="textbox"], [role="slider"]') ||
          document.querySelector('[role="dialog"], [role="alertdialog"], dialog[open]')) return;
      const key = event.key.toLowerCase();
      if (key === " " && target?.closest('button, a, [role="button"], [role="tab"]')) return;
      switch (key) {
        case " ": if (!event.repeat) togglePlay(); break;
        case "j": handleSeek(Math.max(0, currentTime - 5)); break;
        case "k": videoRef.current?.pause(); break;
        case "l": handleSeek(Math.min(duration, currentTime + 5)); break;
        case ",": handleStepFrame(-1); break;
        case ".": handleStepFrame(1); break;
        case "r":
          if (!hasClip) return;
          if (!event.repeat) playClip("loop");
          break;
        default: return;
      }
      event.preventDefault();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const formatTime = (secs: number) => {
    const safe = Math.max(0, Number.isFinite(secs) ? secs : 0);
    const m = Math.floor(safe / 60);
    const s = Math.floor(safe % 60);
    return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
  };

  const handleExportCurrentClip = async () => {
    if (!videoMetadata?.id) return;
    setIsExportingCurrent(true);
    setExportFailed(false);

    const tStart = highlightInterval ? highlightInterval[0] : Math.max(0, currentTime - 3);
    const tEnd = highlightInterval ? highlightInterval[1] : Math.min(duration, currentTime + 3);

    try {
      const res = await apiClient.exportClip(videoMetadata.id, tStart, tEnd);
      if (!res?.download_url) {
        setExportFailed(true);
      } else {
        const a = document.createElement("a");
        a.href = apiClient.getDownloadUrl(res.download_url);
        a.download = res.clip_filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      }
    } catch {
      setExportFailed(true);
    } finally {
      setIsExportingCurrent(false);
    }
  };

  // Detect category from filename
  const getCategoryLabel = () => {
    const name = (videoMetadata?.filename || "").toLowerCase();
    if (name.includes("street") || name.includes("ถนน") || name.includes("traffic")) return t("sidebar.cat.street");
    if (name.includes("gate") || name.includes("ประตู")) return t("sidebar.cat.gate");
    if (name.includes("parking") || name.includes("จอดรถ")) return t("sidebar.cat.parking");
    if (name.includes("class") || name.includes("ห้องเรียน") || name.includes("people")) return t("sidebar.cat.classroom");
    return language === "th" ? "กล้องวงจรปิด" : "CCTV Stream";
  };

  const playLabel = isPlaying ? (isThai ? "หยุดชั่วคราว" : "Pause") : (isThai ? "เล่น" : "Play");
  const speedLabel = isThai ? "ความเร็ว" : "Speed";
  const control = "flex h-11 w-11 shrink-0 items-center justify-center rounded-xl text-[var(--text-muted)] hover:bg-[var(--line)] hover:text-[var(--text)] transition-colors";
  const action = "flex min-h-11 items-center justify-center gap-1.5 rounded-xl border px-2.5 text-xs font-semibold transition-colors";

  return (
    <div className="app-panel flex w-full min-w-0 flex-col gap-3 rounded-2xl p-4 sm:p-5">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 max-w-full">
          <h2 className="truncate text-base font-bold tracking-tight text-[var(--text)]" title={videoMetadata?.filename}>
            {videoMetadata?.filename || (isThai ? "วิดีโอ" : "Video")}
          </h2>
          <div className="flex flex-wrap items-center gap-1.5 text-xs text-[var(--muted)] font-mono">
            {videoMetadata?.resolution && <span>{videoMetadata.resolution} ·</span>}
            <span>{frameRate} fps</span>
            <span>·</span>
            <span>{formatTime(duration)}</span>
            <span>·</span>
            <span className="font-sans font-medium">{getCategoryLabel()}</span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex min-h-11 items-center gap-1.5 rounded-xl border border-[var(--line)] pl-2.5 pr-1 text-xs font-semibold text-[var(--text)]">
            <Gauge className="h-4 w-4 text-[var(--muted)]" aria-hidden="true" />
            {speedLabel}
            <select
              aria-label={speedLabel}
              value={playbackSpeed}
              onChange={(event) => setPlaybackSpeed(Number(event.target.value))}
              className="h-11 cursor-pointer rounded-lg bg-[var(--panel)] font-mono text-[var(--accent)]"
            >
              {[0.5, 1, 1.5, 2, 4].map((rate) => <option key={rate} value={rate}>{rate}×</option>)}
            </select>
          </label>
          {(heatmapData.length > 0 || hasClip || keyframeRecords.length > 0) && (
            <button
              type="button"
              onClick={() => setShowHeatmap(!showHeatmap)}
              aria-pressed={showHeatmap}
              className={`${action} ${showHeatmap
                ? "border-[var(--accent)] bg-[var(--accent-subtle)] text-[var(--accent)]"
                : "border-[var(--line)] text-[var(--muted)] hover:text-[var(--text)]"}`}
            >
              <ChartSpline className="h-4 w-4" aria-hidden="true" />
              {heatmapData.length > 0 ? (isThai ? "กราฟ" : "Heatmap") : (isThai ? "ไทม์ไลน์" : "Timeline")}
            </button>
          )}
        </div>
      </div>

      {/* 16:9 Video Canvas Viewport */}
      <div className="relative aspect-video rounded-xl overflow-hidden bg-black border border-[var(--line)] group shadow-inner">
        <video
          ref={videoRef}
          src={streamUrl}
          muted={isMuted}
          onLoadedMetadata={handleLoadedMetadata}
          onTimeUpdate={handleTimeUpdate}
          playsInline
          onPlay={() => { setPlaybackBlocked(false); setIsPlaying(true); }}
          onPause={() => setIsPlaying(false)}
          className="w-full h-full object-contain"
        />

        <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none" aria-hidden="true" />

        <div className="pointer-events-none absolute right-2 top-2 rounded-md bg-black/70 px-2 py-1 font-mono text-[11px] text-white" aria-hidden="true">
          {formatTime(currentTime)} / {formatTime(duration)}
        </div>

        {/* SAM Mask Toggle Button */}
        {groundingEvidence.length > 0 && (
          <button
            type="button"
            onClick={() => setMaskEnabled((value) => !value)}
            className="absolute bottom-3 left-3 z-10 min-h-11 rounded-lg border border-white/20 bg-black/75 px-2.5 py-1 text-[10px] font-mono text-white hover:bg-black"
          >
            {maskEnabled ? t("player.hideMask") : t("player.showMask")}
          </button>
        )}

        <button
          type="button"
          onClick={togglePlay}
          aria-label={isThai ? `${playLabel}วิดีโอ` : `${playLabel} video`}
          className="absolute inset-0 flex items-center justify-center bg-black/10 opacity-0 transition-opacity hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-offset-[-3px]"
        >
          <span className="flex h-14 w-14 items-center justify-center rounded-full bg-black/70 text-white shadow-lg">
            {isPlaying ? <Pause className="h-6 w-6 fill-current" /> : <Play className="ml-0.5 h-6 w-6 fill-current" />}
          </span>
        </button>
      </div>

      {playbackBlocked && (
        <p role="status" className="text-xs text-[var(--text)]">
          {isThai ? "เริ่มเล่นไม่ได้ กดปุ่มเล่นเพื่อลองอีกครั้ง" : "Playback didn’t start. Press Play to retry."}
        </p>
      )}

      <div className="flex flex-wrap items-center justify-between gap-y-1 text-xs">
        <button
          type="button"
          onClick={togglePlay}
          className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-[var(--accent)] text-[var(--accent-text)] hover:bg-[var(--accent-hover)]"
          aria-label={playLabel}
          title={`${playLabel} (Space)`}
        >
          {isPlaying ? <Pause className="h-4 w-4 fill-current" /> : <Play className="ml-0.5 h-4 w-4 fill-current" />}
        </button>
        <span className="whitespace-nowrap px-1 font-mono text-[11px] font-semibold text-[var(--text)] sm:px-3 sm:text-xs">
          {formatTime(currentTime)}<span className="text-[var(--muted)]"> / {formatTime(duration)}</span>
        </span>
        <div className="mr-auto hidden items-center rounded-xl bg-[var(--bg)] sm:flex">
          <button type="button" onClick={() => handleStepFrame(-1)} title={t("player.stepBack")} className={control}>
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="font-mono text-[11px] text-[var(--muted)]">F:{Math.floor(currentTime * frameRate)}</span>
          <button type="button" onClick={() => handleStepFrame(1)} title={t("player.stepForward")} className={control}>
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
        <button type="button" onClick={() => handleSeek(Math.max(0, currentTime - 5))} title={t("player.rewind")} className={control}>
          <RotateCcw className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => setIsMuted(!isMuted)}
          title={isMuted ? t("player.unmute") : t("player.mute")}
          className={control}
        >
          {isMuted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
        </button>
        <button
          type="button"
          onClick={() => {
            const video = videoRef.current as (HTMLVideoElement & { webkitEnterFullscreen?: () => void }) | null;
            if (document.fullscreenElement) void document.exitFullscreen();
            else if (video?.requestFullscreen) void video.requestFullscreen();
            else video?.webkitEnterFullscreen?.();
          }}
          title={t("player.fullscreen")}
          className={control}
        >
          <Maximize className="h-4 w-4" />
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-1.5">
        {hasClip && (
          <>
            <button
              type="button"
              onClick={() => playClip("once")}
              className={`${action} border-[var(--line)] bg-[var(--accent-subtle)] text-[var(--accent)] hover:border-[var(--accent)]`}
            >
              <ListRestart className="h-4 w-4" aria-hidden="true" />
              {isThai ? "เล่นช่วงนี้" : "Play clip"}
            </button>
            <button
              type="button"
              onClick={() => playClip("loop")}
              aria-pressed={clipMode === "loop"}
              title={t("player.loop")}
              className={`${action} ${clipMode === "loop"
                ? "border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-text)]"
                : "border-[var(--line)] text-[var(--text)] hover:border-[var(--accent)]"}`}
            >
              <Repeat className="h-4 w-4" aria-hidden="true" />
              {isThai ? "วนซ้ำ" : "Loop"}
            </button>
          </>
        )}
        <button
          type="button"
          onClick={handleExportCurrentClip}
          disabled={isExportingCurrent || !videoMetadata?.id}
          aria-label={isExportingCurrent ? t("player.exporting") : t("player.exportClip")}
          className={`${action} ml-auto border-[var(--line)] text-[var(--text)] hover:border-[var(--accent)] disabled:opacity-50`}
        >
          {isExportingCurrent ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
          <span className="sm:hidden">{isThai ? "ส่งออก" : "Export"}</span>
          <span className="hidden sm:inline">{isExportingCurrent ? t("player.exporting") : t("player.exportClip")}</span>
        </button>
      </div>
      {exportFailed && (
        <p role="alert" className="text-xs text-[var(--danger)]">
          {isThai ? "ส่งออกคลิปไม่สำเร็จ ลองส่งออกอีกครั้ง" : "Could not export the clip. Try exporting again."}
        </p>
      )}

        <TimelineHeatmap
          key={streamUrl}
          showChart={showHeatmap && (heatmapData.length > 0 || hasClip || keyframeRecords.length > 0 || moments.length > 0)}
          heatmapData={heatmapData}
          heatmapLabel={heatmapLabel}
          heatmapTone={heatmapTone}
          duration={duration}
          currentTime={currentTime}
          highlightInterval={highlightInterval}
          moments={moments}
          keyframeRecords={keyframeRecords}
          onSeek={handleSeek}
          onBoundaryChange={onBoundaryChange}
        />

      {/* Boundary Adjusted / Context Info */}
      {highlightInterval && (boundaryAdjusted || contextExpanded) && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-xs text-[var(--text)]">
          <span>{contextExpanded ? (language === "th" ? "กำลังดูช่วงบริบทขยาย" : "Viewing Expanded Context") : t("player.customBoundary")}</span>
          {onResetBoundary && (
            <button
              type="button"
              onClick={onResetBoundary}
              className="min-h-11 rounded-lg border border-[var(--line)] px-2 py-0.5 text-[11px] font-semibold hover:border-[var(--accent)] transition-colors"
            >
              {t("player.resetBoundary")}
            </button>
          )}
        </div>
      )}
    </div>
  );
};
