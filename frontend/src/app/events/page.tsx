"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Download,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  WifiOff,
  X,
} from "lucide-react";
import { apiClient } from "@/lib/api";
import type {
  AlertReviewDecision,
  AlertReviewEntry,
  AlertScope,
  TriageAlertItem,
  TriageAlertsResponse,
} from "@/lib/types";
import {
  alertKey,
  buildRiskHeatmap,
  computeTriageSummary,
  getAlertFocusInterval,
} from "@/lib/hallwayLabels";
import { buildIncidentReportCsv, downloadIncidentCsv } from "@/lib/incidentExport";
import { useCaptionStatus, useVideoWorkspace } from "@/lib/useVideoWorkspace";
import { AppHeader } from "@/components/layout/AppHeader";
import { VideoSidebar } from "@/components/sidebar/VideoSidebar";
import { VideoPlayer } from "@/components/player/VideoPlayer";
import { Dropzone } from "@/components/upload/Dropzone";
import { DeleteVideoModal } from "@/components/library/DeleteVideoModal";
import { DevPanel } from "@/components/dev/DevPanel";
import { ShortcutModal } from "@/components/ui/ShortcutModal";
import { AnomalyAlertsSidebar } from "@/components/anomaly/AnomalyAlertsSidebar";
import { AnomalyEvidenceCard } from "@/components/anomaly/AnomalyEvidenceCard";
import { useLanguage } from "@/lib/language";

export default function EventsPage() {
  const { language } = useLanguage();
  const isTh = language === "th";

  const [scope, setScope] = useState<AlertScope>("video");
  const scopeRef = useRef<AlertScope>("video");
  scopeRef.current = scope;

  const [alertsData, setAlertsData] = useState<TriageAlertsResponse | null>(null);
  const [isLoadingAlerts, setIsLoadingAlerts] = useState(false);
  const [alertsError, setAlertsError] = useState<string | null>(null);
  const [selectedAlertKey, setSelectedAlertKey] = useState<string | null>(null);

  // Filters
  const [onlyHighRisk, setOnlyHighRisk] = useState(true);
  const [confirmedOnly, setConfirmedOnly] = useState(false);
  const [showRefuted, setShowRefuted] = useState(false);
  const [pendingOnly, setPendingOnly] = useState(false);
  const [activeTag, setActiveTag] = useState("all");

  // Server-backed operator reviews keyed by "${video_id}:${scene_id}"
  const [reviews, setReviews] = useState<Record<string, AlertReviewEntry>>({});
  const [savingReviewKey, setSavingReviewKey] = useState<string | null>(null);
  const [reviewError, setReviewError] = useState<string | null>(null);

  // Player state
  const [seekTime, setSeekTime] = useState<number | null>(null);
  const [seekSeq, setSeekSeq] = useState(0);
  const [highlightInterval, setHighlightInterval] = useState<[number, number] | null>(null);

  // Header modals
  const [isCinemaMode, setIsCinemaMode] = useState(false);
  const [showDevPanel, setShowDevPanel] = useState(false);
  const [showShortcutModal, setShowShortcutModal] = useState(false);

  const alertsReqIdRef = useRef(0);
  const alertsAbortRef = useRef<AbortController | null>(null);

  const fetchAlertsForScope = useCallback(
    async (targetScope: AlertScope, videoId?: string, opts?: { silent?: boolean }) => {
      if (targetScope === "video" && !videoId) return;
      alertsAbortRef.current?.abort();
      const ctrl = new AbortController();
      alertsAbortRef.current = ctrl;
      const reqId = ++alertsReqIdRef.current;
      if (!opts?.silent) {
        setIsLoadingAlerts(true);
      }
      setAlertsError(null);
      try {
        const res =
          targetScope === "all"
            ? await apiClient.getAllTriageAlerts({ minRisk: 0.0 }, ctrl.signal)
            : await apiClient.getTriageAlerts(videoId as string, { minRisk: 0.0 }, ctrl.signal);
        if (reqId !== alertsReqIdRef.current || ctrl.signal.aborted) return;
        setAlertsData(res);
        setReviews((prev) => {
          const next = targetScope === "all" ? {} : { ...prev };
          for (const item of res.alerts || []) {
            if (item.review) {
              next[alertKey(item, videoId)] = item.review;
            }
          }
          return next;
        });
      } catch (err: any) {
        if (
          reqId !== alertsReqIdRef.current ||
          ctrl.signal.aborted ||
          err?.name === "CanceledError" ||
          err?.code === "ERR_CANCELED"
        ) {
          return;
        }
        const detail = err?.response?.data?.detail;
        setAlertsError(typeof detail === "string" ? detail : "โหลดรายการแจ้งเตือนไม่สำเร็จ");
      } finally {
        if (reqId === alertsReqIdRef.current && !ctrl.signal.aborted && !opts?.silent) {
          setIsLoadingAlerts(false);
        }
      }
    },
    []
  );

  const workspace = useVideoWorkspace({
    onVideoChanged: (_video, selectOpts) => {
      if (selectOpts?.preserveSearch) return;
      setScope("video");
      setAlertsData(null);
      setAlertsError(null);
      setSelectedAlertKey(null);
      setSeekTime(null);
      setHighlightInterval(null);
      setActiveTag("all");
      setReviewError(null);
    },
    onVideoDeleted: (deletedId) => {
      if (scopeRef.current !== "all") return;
      setAlertsData((prev) =>
        prev
          ? {
              ...prev,
              alerts: (prev.alerts || []).filter((a) => a.video_id !== deletedId),
            }
          : prev
      );
      setReviews((prev) => {
        const next: Record<string, AlertReviewEntry> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (!k.startsWith(`${deletedId}:`)) next[k] = v;
        }
        return next;
      });
      void fetchAlertsForScope("all", undefined, { silent: true });
    },
  });

  const activeVideoId = workspace.selectedVideo?.id;
  const activeVideoIdRef = useRef<string | undefined>(activeVideoId);
  activeVideoIdRef.current = activeVideoId;

  const {
    captionStatus,
    isRunning: isScanning,
    isSubmitting: isStartingScan,
    isCancelling,
    triggerRebuild,
    triggerCancel,
    pokePolling,
  } = useCaptionStatus(activeVideoId, {
    onRunningTick: () => {
      void fetchAlertsForScope(scopeRef.current, activeVideoIdRef.current, { silent: true });
    },
    onTransitionToTerminal: () => {
      // Guaranteed final fetch after Phase 2 flushes VLM confirmed/refuted verdicts to d1_triage_v2
      void fetchAlertsForScope(scopeRef.current, activeVideoIdRef.current, { silent: true });
    },
  });

  useEffect(() => {
    if (scope !== "all") return;
    void fetchAlertsForScope("all", activeVideoIdRef.current);
    return () => {
      alertsAbortRef.current?.abort();
    };
  }, [scope, fetchAlertsForScope]);

  useEffect(() => {
    if (scope !== "video") return;
    if (!activeVideoId) {
      setAlertsData(null);
      setReviews({});
      return;
    }
    void fetchAlertsForScope("video", activeVideoId);
    return () => {
      alertsAbortRef.current?.abort();
    };
  }, [scope, activeVideoId, fetchAlertsForScope]);

  const allAlerts = alertsData?.alerts || [];
  const riskThreshold = alertsData?.risk_threshold ?? 0.38;

  // Derived KPI counts over FULL unfiltered scene list for the active scope
  const summary = useMemo(
    () => computeTriageSummary(allAlerts, riskThreshold),
    [allAlerts, riskThreshold]
  );

  // Derived Risk Heatmap scoped strictly to the video currently loaded in VideoPlayer
  const activeVideoAlerts = useMemo(
    () =>
      scope === "all"
        ? allAlerts.filter((a) => a.video_id === activeVideoId)
        : allAlerts.filter((a) => !a.video_id || a.video_id === activeVideoId),
    [allAlerts, scope, activeVideoId]
  );

  const riskHeatmap = useMemo(
    () => buildRiskHeatmap(activeVideoAlerts, workspace.selectedVideo?.duration_sec || 0, 600),
    [activeVideoAlerts, workspace.selectedVideo?.duration_sec]
  );

  // Client-side filtered alert queue (0ms toggle latency)
  const filteredAlerts = useMemo(() => {
    return allAlerts.filter((item) => {
      const risk = item.fused_risk_score ?? item.d1_risk_score ?? 0;
      if (!showRefuted && item.vlm_status === "refuted") return false;
      if (onlyHighRisk && risk < riskThreshold) return false;
      if (confirmedOnly && !(item.vlm_status === "confirmed" || item.vlm_confirmed)) return false;
      if (pendingOnly) {
        const rev = reviews[alertKey(item, activeVideoId)] || item.review;
        if (rev && rev.status !== "pending") return false;
      }
      if (activeTag !== "all") {
        const wanted = activeTag.toLowerCase();
        const hasTag = (item.action_tags || []).some((t) => t.toLowerCase() === wanted);
        const matchesBehavior = (item.behavior_label || "").toLowerCase() === wanted;
        if (!hasTag && !matchesBehavior) return false;
      }
      return true;
    });
  }, [allAlerts, onlyHighRisk, confirmedOnly, showRefuted, pendingOnly, reviews, activeVideoId, activeTag, riskThreshold]);

  // Keep selectedAlert synced with visible queue using composite key
  const selectedAlert = useMemo(() => {
    if (!selectedAlertKey) return filteredAlerts[0] || null;
    return (
      filteredAlerts.find((a) => alertKey(a, activeVideoId) === selectedAlertKey) ||
      allAlerts.find((a) => alertKey(a, activeVideoId) === selectedAlertKey) ||
      filteredAlerts[0] ||
      null
    );
  }, [selectedAlertKey, filteredAlerts, allAlerts, activeVideoId]);

  const effectiveSelectedKey = selectedAlert ? alertKey(selectedAlert, activeVideoId) : null;
  const selectedReview = selectedAlert
    ? reviews[alertKey(selectedAlert, activeVideoId)] || selectedAlert.review || undefined
    : undefined;

  const effectiveHighlightInterval = useMemo<[number, number] | null>(() => {
    if (!selectedAlert) return null;
    if (selectedAlert.video_id && selectedAlert.video_id !== activeVideoId) return null;
    if (highlightInterval) return highlightInterval;
    const risk = selectedAlert.fused_risk_score ?? selectedAlert.d1_risk_score ?? 0;
    if (risk >= riskThreshold || selectedAlert.vlm_confirmed) {
      return getAlertFocusInterval(selectedAlert);
    }
    return null;
  }, [highlightInterval, selectedAlert, activeVideoId, riskThreshold]);

  const triggerSeek = useCallback((time: number, interval?: [number, number]) => {
    setSeekTime(time);
    setSeekSeq((n) => n + 1);
    if (interval) setHighlightInterval(interval);
  }, []);

  const navigateAndSeek = useCallback(
    async (time: number, interval?: [number, number], targetVideoId?: string) => {
      if (targetVideoId && targetVideoId !== activeVideoIdRef.current) {
        let targetVideo = workspace.videos.find((v) => v.id === targetVideoId);
        if (!targetVideo) {
          const refreshed = await workspace.fetchVideos(targetVideoId);
          targetVideo = refreshed.find((v) => v.id === targetVideoId);
        }
        if (!targetVideo) return;
        workspace.selectVideo(targetVideo, { preserveSearch: true });
      }
      triggerSeek(time, interval);
    },
    [workspace, triggerSeek]
  );

  const handleSelectAlert = useCallback(
    (alert: TriageAlertItem) => {
      setSelectedAlertKey(alertKey(alert, activeVideoIdRef.current));
      setReviewError(null);
      const [start, end] = getAlertFocusInterval(alert);
      void navigateAndSeek(start, [start, end], alert.video_id);
    },
    [navigateAndSeek]
  );

  const handleSaveReview = useCallback(
    async (targetVideoId: string, sceneId: string, decision: AlertReviewDecision, note: string) => {
      if (!targetVideoId || !sceneId) return;
      const key = `${targetVideoId}:${sceneId}`;
      const cleanNote = note.trim();
      const prevEntry = reviews[key];
      const optimistic: AlertReviewEntry = {
        status: decision,
        note: cleanNote,
        updatedAt: new Date().toISOString(),
      };
      setSavingReviewKey(key);
      setReviewError(null);
      setReviews((prev) => ({ ...prev, [key]: optimistic }));
      try {
        const saved = await apiClient.saveTriageReview(targetVideoId, sceneId, decision, cleanNote);
        setReviews((prev) => ({ ...prev, [key]: saved }));
      } catch (err: any) {
        setReviews((prev) => {
          const next = { ...prev };
          if (prevEntry) {
            next[key] = prevEntry;
          } else {
            delete next[key];
          }
          return next;
        });
        const detail = err?.response?.data?.detail;
        setReviewError(
          typeof detail === "string"
            ? detail
            : isTh
            ? "บันทึกผลตรวจสอบลงเซิร์ฟเวอร์ไม่สำเร็จ"
            : "Failed to save triage review to server"
        );
      } finally {
        setSavingReviewKey((curr) => (curr === key ? null : curr));
      }
    },
    [reviews, isTh]
  );

  const handleExportCsv = useCallback(() => {
    if (filteredAlerts.length === 0) return;
    const csv = buildIncidentReportCsv(filteredAlerts, reviews, {
      fallbackVideoId: activeVideoId,
      fallbackVideoFilename: workspace.selectedVideo?.filename,
      language: isTh ? "th" : "en",
    });
    const stamp = new Date().toISOString().slice(0, 10);
    const label = scope === "all" ? "all-cameras" : activeVideoId || "video";
    downloadIncidentCsv(csv, `anomaly-report-${label}-${stamp}.csv`);
  }, [filteredAlerts, reviews, activeVideoId, workspace.selectedVideo?.filename, isTh, scope]);

  const workerOffline = Boolean(captionStatus?.worker && captionStatus.worker.status !== "healthy");
  const isInterrupted = captionStatus?.status === "interrupted";

  return (
    <div className="min-h-screen bg-[var(--bg)] flex flex-col font-sans transition-colors duration-200">
      <AppHeader
        isCinemaMode={isCinemaMode}
        onToggleCinemaMode={() => setIsCinemaMode((v) => !v)}
        onOpenHotkeys={() => setShowShortcutModal(true)}
        onOpenSettings={() => setShowDevPanel(true)}
        activeVideoId={activeVideoId}
      />

      <main className="flex-1 w-full max-w-[1680px] mx-auto p-3 sm:p-4 md:p-5 flex flex-col lg:flex-row gap-4 items-start">
        {/* Left Column: Shared Uploaded Video Library */}
        {!isCinemaMode && (
          <VideoSidebar
            videos={workspace.videos}
            selectedVideo={workspace.selectedVideo}
            onSelectVideo={(vid) => workspace.selectVideo(vid)}
            onOpenUpload={() => workspace.setShowUploadModal(true)}
            onRequestDelete={workspace.handleRequestDelete}
          />
        )}

        {/* Center Column: Screening Controls + KPIs + Shared VideoPlayer + Evidence Card */}
        <div className="flex-1 flex flex-col gap-4 min-w-0 w-full">
          {/* Top Screening Toolbar */}
          <section className="app-panel rounded-2xl border border-[var(--line)] p-4 space-y-3 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold text-[var(--text)] flex items-center gap-2">
                  <ShieldAlert className="w-5 h-5 text-amber-500" />
                  <span>
                    {isTh
                      ? "ตรวจจับสิ่งผิดปกติในโถงทางเดิน (Hallway Anomaly Screening)"
                      : "Hallway Anomaly Screening"}
                  </span>
                </h2>
                <p className="text-xs text-[var(--text-muted)] mt-0.5">
                  {isTh
                    ? "YOLO26n 4 FPS Kinematics → LiquidAI d1-3B 2-Tier → Qwen3-VL-8B ยืนยันเหตุการณ์จริง"
                    : "YOLO26n 4 FPS Kinematics → LiquidAI d1-3B 2-Tier → Qwen3-VL-8B Confirm/Refute"}
                </p>
              </div>

              {/* Action Controls */}
              <div className="flex flex-wrap items-center gap-2">
                {/* Scope Switcher: This Video vs All Videos Inbox */}
                <div className="inline-flex items-center rounded-xl border border-[var(--line)] bg-[var(--bg)] p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => setScope("video")}
                    aria-pressed={scope === "video"}
                    className={`px-2.5 py-1.5 rounded-lg font-medium transition-colors cursor-pointer ${
                      scope === "video"
                        ? "bg-[var(--panel)] text-[var(--accent)] font-semibold shadow-sm"
                        : "text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    {isTh ? "วิดีโอนี้" : "This Video"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setScope("all")}
                    aria-pressed={scope === "all"}
                    className={`px-2.5 py-1.5 rounded-lg font-medium transition-colors cursor-pointer ${
                      scope === "all"
                        ? "bg-[var(--panel)] text-[var(--accent)] font-semibold shadow-sm"
                        : "text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    {isTh ? `ทุกวิดีโอ (${workspace.videos.length})` : `All Videos (${workspace.videos.length})`}
                  </button>
                </div>

                <button
                  type="button"
                  disabled={filteredAlerts.length === 0}
                  onClick={handleExportCsv}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-[var(--line)] bg-[var(--bg)] hover:border-[var(--accent)] text-xs font-semibold text-[var(--text)] transition-colors disabled:opacity-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
                  <span>{isTh ? "ส่งออก CSV" : "Export CSV"}</span>
                </button>

                {workerOffline && (
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border border-rose-500/40 bg-rose-500/10 text-xs font-semibold text-rose-600 dark:text-rose-300">
                    <WifiOff className="w-3.5 h-3.5" />
                    <span>{isTh ? "Inference Worker :8011 ออฟไลน์" : "Worker :8011 Offline"}</span>
                  </span>
                )}

                {isInterrupted && (
                  <button
                    type="button"
                    disabled={isStartingScan || !activeVideoId}
                    onClick={() => void triggerRebuild(8, false)}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300 hover:bg-amber-500/25 text-xs font-semibold transition-colors disabled:opacity-50 cursor-pointer"
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>{isTh ? "ทำต่อจากเดิม" : "Resume Scan"}</span>
                  </button>
                )}

                <button
                  type="button"
                  disabled={isScanning || isStartingScan || !activeVideoId}
                  onClick={() => void triggerRebuild(8, true)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[var(--accent)] text-white hover:opacity-95 text-xs font-semibold shadow-sm transition-opacity disabled:opacity-50 cursor-pointer"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isScanning || isStartingScan ? "animate-spin" : ""}`} />
                  <span>
                    {isScanning || isStartingScan
                      ? isTh
                        ? "กำลังสแกน..."
                        : "Scanning..."
                      : isTh
                      ? "สแกนหาสิ่งผิดปกติ"
                      : "Scan for Anomalies"}
                  </span>
                </button>

                {isScanning && (
                  <button
                    type="button"
                    disabled={isCancelling}
                    onClick={() => void triggerCancel()}
                    className="px-3 py-2 rounded-xl border border-rose-500/40 bg-rose-500/10 text-rose-600 dark:text-rose-300 hover:bg-rose-500/20 text-xs font-semibold transition-colors disabled:opacity-50 cursor-pointer"
                  >
                    {isTh ? "ยกเลิก" : "Cancel"}
                  </button>
                )}
              </div>
            </div>

            {/* Live Phase 2 Progress Bar */}
            {isScanning && (
              <div className="rounded-xl border border-[var(--accent)]/30 bg-[var(--accent-subtle)] px-3 py-2 space-y-1.5 text-xs">
                <div className="flex items-center justify-between text-[var(--accent)] font-medium">
                  <span className="flex items-center gap-1.5">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    {isTh ? "กำลังคัดกรองด้วย d1-3B และยืนยันด้วย Qwen3-VL-8B" : "Running d1-3B triage & Qwen3-VL-8B confirmation"}
                  </span>
                  <span className="font-mono font-bold">
                    {captionStatus?.completed_count || 0}/{captionStatus?.expected_count || 0} ({captionStatus?.progress_percent || 0}%)
                  </span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-[var(--line)] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                    style={{ width: `${Math.max(5, captionStatus?.progress_percent || 0)}%` }}
                  />
                </div>
              </div>
            )}

            {/* KPI Summary Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-1">
              <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2">
                <div className="text-[11px] text-[var(--text-muted)]">
                  {isTh ? "ฉากที่วิเคราะห์" : "Triaged Scenes"}
                </div>
                <div className="text-lg font-mono font-bold text-[var(--text)]">{summary.totalTriaged}</div>
              </div>
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2">
                <div className="text-[11px] text-amber-700 dark:text-amber-300">
                  {isTh ? "แจ้งเตือนเสี่ยงสูง" : "High-Risk Alerts"}
                </div>
                <div className="flex items-baseline gap-2">
                  <span className="text-lg font-mono font-bold text-amber-700 dark:text-amber-300">
                    {summary.highRisk}
                  </span>
                  {summary.needsReviewVlm > 0 && (
                    <span className="text-[11px] font-semibold text-amber-700 dark:text-amber-300">
                      {isTh ? `(${summary.needsReviewVlm} รอตรวจสอบ)` : `(${summary.needsReviewVlm} review)`}
                    </span>
                  )}
                </div>
              </div>
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2">
                <div className="text-[11px] text-rose-700 dark:text-rose-300">
                  {isTh ? "VLM ยืนยันผิดปกติ" : "VLM Confirmed"}
                </div>
                <div className="text-lg font-mono font-bold text-rose-700 dark:text-rose-300">
                  {summary.confirmedVlm}
                </div>
              </div>
              <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2">
                <div className="text-[11px] text-[var(--text-muted)]">
                  {isTh ? "VLM ปฏิเสธ (ปกติ)" : "VLM Refuted"}
                </div>
                <div className="text-lg font-mono font-bold text-[var(--text)]">{summary.refutedVlm}</div>
              </div>
            </div>
          </section>

          {alertsError && (
            <div
              role="alert"
              className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-600 dark:text-red-300 flex items-center gap-2"
            >
              <AlertTriangle className="w-4 h-4 flex-shrink-0" />
              <span>{alertsError}</span>
            </div>
          )}

          {/* Shared Video Studio Player with Anomaly Risk Heatmap */}
          {workspace.selectedVideo ? (
            <>
              <VideoPlayer
                streamUrl={apiClient.getVideoStreamUrl(workspace.selectedVideo.id)}
                duration={workspace.selectedVideo.duration_sec}
                seekTime={seekTime}
                seekSeq={seekSeq}
                highlightInterval={effectiveHighlightInterval}
                heatmapData={riskHeatmap}
                heatmapTone="risk"
                heatmapLabel={
                  isTh ? "กราฟความเสี่ยงสิ่งผิดปกติ (Anomaly Risk Timeline)" : "Anomaly Risk Timeline"
                }
                keyframeRecords={workspace.keyframeRecords}
                fps={workspace.selectedVideo.fps || 25}
                isCinemaMode={isCinemaMode}
                onToggleCinemaMode={() => setIsCinemaMode((v) => !v)}
                videoMetadata={workspace.selectedVideo}
              />

              {/* Selected Alert Evidence Inspector */}
              <AnomalyEvidenceCard
                videoId={workspace.selectedVideo.id}
                scope={scope}
                alert={selectedAlert}
                review={selectedReview}
                isSavingReview={Boolean(effectiveSelectedKey && savingReviewKey === effectiveSelectedKey)}
                reviewError={reviewError}
                onSaveReview={(vid, sid, dec, note) => void handleSaveReview(vid, sid, dec, note)}
                onSeekTo={(time, interval, targetVid) => void navigateAndSeek(time, interval, targetVid)}
              />
            </>
          ) : (
            <div className="aspect-video app-panel rounded-2xl flex items-center justify-center text-[var(--muted)] border border-[var(--line)]">
              <div className="text-center space-y-2 p-6">
                <p className="text-sm font-semibold text-[var(--text)]">
                  {isTh ? "ยังไม่ได้เลือกวิดีโอ" : "No video selected"}
                </p>
                <p className="text-xs">
                  {isTh
                    ? 'เลือกวิดีโอจากคลังทางซ้าย หรือคลิก "+ นำเข้าวิดีโอ" เพื่อเริ่มตรวจจับสิ่งผิดปกติ'
                    : 'Select a video on the left or click "+ Import Video" to start anomaly screening.'}
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Filterable Anomaly Alert Queue */}
        {!isCinemaMode && (
          <AnomalyAlertsSidebar
            alerts={filteredAlerts}
            totalTriaged={summary.totalTriaged}
            riskThreshold={riskThreshold}
            scope={scope}
            activeVideoId={activeVideoId}
            selectedAlertKey={effectiveSelectedKey}
            keyframes={workspace.keyframeRecords}
            reviews={reviews}
            isLoading={isLoadingAlerts}
            isScanning={isScanning}
            onlyHighRisk={onlyHighRisk}
            onToggleOnlyHighRisk={setOnlyHighRisk}
            confirmedOnly={confirmedOnly}
            onToggleConfirmedOnly={setConfirmedOnly}
            showRefuted={showRefuted}
            onToggleShowRefuted={setShowRefuted}
            pendingOnly={pendingOnly}
            onTogglePendingOnly={setPendingOnly}
            activeTag={activeTag}
            onSelectTag={setActiveTag}
            tagCounts={summary.byTag}
            onSelectAlert={handleSelectAlert}
          />
        )}
      </main>

      {/* Shared Upload Modal */}
      {workspace.showUploadModal && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="app-panel border border-[var(--line)] rounded-2xl max-w-2xl w-full p-6 shadow-2xl space-y-4 animate-in fade-in zoom-in-95 duration-200">
            <div className="flex items-center justify-between pb-2 border-b border-[var(--line)]">
              <h3 className="text-base font-bold text-[var(--text)]">
                {isTh ? "นำเข้าวิดีโอเพื่อตรวจจับสิ่งผิดปกติ" : "Upload Video for Anomaly Screening"}
              </h3>
              <button
                type="button"
                onClick={() => workspace.setShowUploadModal(false)}
                className="p-1.5 rounded-lg text-[var(--muted)] hover:text-[var(--text)] hover:bg-[var(--line)]/50 transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <Dropzone
              onUploadSuccess={(vid) => {
                void workspace.handleUploadSuccess(vid);
                pokePolling(12000);
              }}
            />
          </div>
        </div>
      )}

      {/* Shared Delete Confirmation Modal */}
      {workspace.showDeleteConfirm && (
        <DeleteVideoModal
          video={workspace.videoToDelete || workspace.selectedVideo}
          isDeleting={workspace.isDeleting}
          deleteError={workspace.deleteError}
          onCancel={workspace.handleCancelDelete}
          onConfirm={() => void workspace.handleConfirmDelete()}
        />
      )}

      <DevPanel isOpen={showDevPanel} onClose={() => setShowDevPanel(false)} />
      <ShortcutModal isOpen={showShortcutModal} onClose={() => setShowShortcutModal(false)} />
    </div>
  );
}
