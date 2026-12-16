"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ListFilter,
  Download,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  WifiOff,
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
import { UploadModal } from "@/components/upload/UploadModal";
import { DeleteVideoModal } from "@/components/library/DeleteVideoModal";
import { DevPanel } from "@/components/dev/DevPanel";
import { ShortcutModal } from "@/components/ui/ShortcutModal";
import { AnomalyAlertsSidebar } from "@/components/anomaly/AnomalyAlertsSidebar";
import { AnomalyEvidenceCard } from "@/components/anomaly/AnomalyEvidenceCard";
import { useLanguage } from "@/lib/language";
import { AlertNavigator } from "./AlertNavigator";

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
  const [reviewError, setReviewError] = useState<{ key: string; message: string } | null>(null);

  // Player state
  const [seekTime, setSeekTime] = useState<number | null>(null);
  const [seekSeq, setSeekSeq] = useState(0);
  const [highlight, setHighlight] = useState<{ key: string; interval: [number, number] } | null>(null);
  const [unavailableVideo, setUnavailableVideo] = useState<string | null>(null);
  const navigationId = useRef(0);
  const playerRef = useRef<HTMLDivElement>(null);

  // Header modals
  const [isCinemaMode, setIsCinemaMode] = useState(false);
  const [showDevPanel, setShowDevPanel] = useState(false);
  const [showShortcutModal, setShowShortcutModal] = useState(false);

  const alertsReqIdRef = useRef(0);
  const alertsAbortRef = useRef<AbortController | null>(null);
  const isForegroundRequestRef = useRef(false);

  const fetchAlertsForScope = useCallback(
    async (targetScope: AlertScope, videoId?: string, opts?: { silent?: boolean }) => {
      if (targetScope === "video" && !videoId) return;
      if (opts?.silent && alertsAbortRef.current && isForegroundRequestRef.current) return;
      alertsAbortRef.current?.abort();
      const ctrl = new AbortController();
      alertsAbortRef.current = ctrl;
      const reqId = ++alertsReqIdRef.current;
      isForegroundRequestRef.current = !opts?.silent;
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
        setAlertsError(typeof detail === "string" ? detail : "");
      } finally {
        if (reqId === alertsReqIdRef.current) {
          alertsAbortRef.current = null;
          isForegroundRequestRef.current = false;
          if (!opts?.silent) setIsLoadingAlerts(false);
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
      setHighlight(null);
      navigationId.current++;
      setUnavailableVideo(null);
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
      setIsLoadingAlerts(false);
      setReviews({});
      return;
    }
    void fetchAlertsForScope("video", activeVideoId);
    return () => {
      alertsAbortRef.current?.abort();
    };
  }, [scope, activeVideoId, fetchAlertsForScope]);

  const changeScope = (next: AlertScope) => {
    if (scope === next) return;
    alertsAbortRef.current?.abort();
    setScope(next);
    setAlertsData(null);
    setAlertsError(null);
    setSelectedAlertKey(null);
    setActiveTag("all");
    setSeekTime(null);
    setHighlight(null);
    navigationId.current++;
    setUnavailableVideo(null);
    setReviewError(null);
  };

  const filtersChanged = !onlyHighRisk || confirmedOnly || showRefuted || pendingOnly || activeTag !== "all";
  const resetFilters = () => {
    setOnlyHighRisk(true);
    setConfirmedOnly(false);
    setShowRefuted(false);
    setPendingOnly(false);
    setActiveTag("all");
  };
  const scanProgress = Math.max(0, Math.min(100, captionStatus?.progress_percent ?? 0));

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

  // Never offer a decision on an alert hidden by a filter or removed from the inbox.
  const selectedIndex = selectedAlertKey
    ? filteredAlerts.findIndex((a) => alertKey(a, activeVideoId) === selectedAlertKey)
    : -1;
  const visibleIndex = Math.max(0, selectedIndex);
  const selectedAlert = filteredAlerts[visibleIndex] ?? null;
  const effectiveSelectedKey = selectedAlert ? alertKey(selectedAlert, activeVideoId) : null;
  const needsVideoSwitch = Boolean(selectedAlert?.video_id && selectedAlert.video_id !== activeVideoId);

  useEffect(() => {
    if (!selectedAlertKey || selectedIndex >= 0) return;
    navigationId.current++;
    setSelectedAlertKey(null);
    setHighlight(null);
    setSeekTime(null);
    setUnavailableVideo(null);
    setReviewError(null);
  }, [selectedAlertKey, selectedIndex]);

  const selectedReview = selectedAlert
    ? reviews[alertKey(selectedAlert, activeVideoId)] || selectedAlert.review || undefined
    : undefined;

  const effectiveHighlightInterval = useMemo<[number, number] | null>(() => {
    if (!selectedAlert) return null;
    if (selectedAlert.video_id && selectedAlert.video_id !== activeVideoId) return null;
    if (highlight && highlight.key === effectiveSelectedKey) return highlight.interval;
    const risk = selectedAlert.fused_risk_score ?? selectedAlert.d1_risk_score ?? 0;
    if (risk >= riskThreshold || selectedAlert.vlm_confirmed) {
      return getAlertFocusInterval(selectedAlert);
    }
    return null;
  }, [highlight, effectiveSelectedKey, selectedAlert, activeVideoId, riskThreshold]);

  const navigateAndSeek = useCallback(
    async (alert: TriageAlertItem, time: number, interval?: [number, number]) => {
      const requestId = ++navigationId.current;
      const key = alertKey(alert, activeVideoIdRef.current);
      const targetVideoId = alert.video_id;
      setSelectedAlertKey(key);
      setReviewError(null);
      setUnavailableVideo(null);
      if (targetVideoId && targetVideoId !== activeVideoIdRef.current) {
        let targetVideo = workspace.videos.find((v) => v.id === targetVideoId);
        if (!targetVideo) {
          // Refresh without changing the current scope or overriding a newer selection.
          const refreshed = await apiClient.getVideos().catch(() => []);
          if (requestId !== navigationId.current) return;
          targetVideo = refreshed.find((v) => v.id === targetVideoId);
        }
        if (!targetVideo) {
          setUnavailableVideo(targetVideoId);
          return;
        }
        workspace.selectVideo(targetVideo, { preserveSearch: true });
      }
      setSeekTime(time);
      setSeekSeq((n) => n + 1);
      setHighlight(interval ? { key, interval } : null);
    },
    [workspace]
  );

  const handleSelectAlert = (alert: TriageAlertItem) => {
    const interval = getAlertFocusInterval(alert);
    void navigateAndSeek(alert, interval[0], interval);
  };

  const selectFromQueue = (alert: TriageAlertItem) => {
    handleSelectAlert(alert);
    // In stacked layouts the queue is below the evidence and the player is offscreen.
    if (window.matchMedia?.("(max-width: 1279px)")?.matches) {
      playerRef.current?.focus({ preventScroll: true });
      playerRef.current?.scrollIntoView?.({ block: "start" });
    }
  };

  const handleSaveReview = useCallback(
    async (targetVideoId: string, sceneId: string, decision: AlertReviewDecision, note: string) => {
      if (!targetVideoId || !sceneId) return;
      const key = `${targetVideoId}:${sceneId}`;
      const cleanNote = note.trim();
      // Do not drop a pending item (and its draft note) until the server accepts the decision.
      setSavingReviewKey(key);
      setReviewError(null);
      try {
        const saved = await apiClient.saveTriageReview(targetVideoId, sceneId, decision, cleanNote);
        setReviews((prev) => ({ ...prev, [key]: saved }));
      } catch (err: any) {
        const detail = err?.response?.data?.detail;
        setReviewError({
          key,
          message: typeof detail === "string"
            ? detail
            : isTh
            ? "บันทึกผลตรวจสอบไม่สำเร็จ กรุณาลองใหม่"
            : "Could not save your review. Please try again.",
        });
      } finally {
        setSavingReviewKey((curr) => (curr === key ? null : curr));
      }
    },
    [isTh]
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

      <main className="flex-1 w-full max-w-[1680px] mx-auto p-3 sm:p-4 md:p-5 flex flex-col xl:flex-row gap-4 items-start">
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
                  <ShieldAlert aria-hidden="true" className="w-5 h-5 shrink-0 text-amber-500" />
                  {isTh ? "ตรวจจับสิ่งผิดปกติในโถงทางเดิน" : "Hallway Anomaly Screening"}
                </h2>
                <p className="text-xs text-[var(--text-muted)] mt-0.5">
                  {isTh
                    ? "เลือกเหตุการณ์เพื่อดูคลิป ตรวจหลักฐาน และบันทึกผล"
                    : "Select an alert to view the footage, check the evidence and record a decision."}
                </p>
              </div>

              {/* Action Controls */}
              <div className="flex flex-wrap items-center gap-2">
                {/* Scope Switcher: This Video vs All Videos Inbox */}
                <div role="group" aria-label={isTh ? "ขอบเขตการแจ้งเตือน" : "Alert scope"} className="inline-flex flex-wrap items-center rounded-xl border border-[var(--line)] bg-[var(--bg)] p-0.5 text-xs">
                  <button
                    type="button"
                    onClick={() => changeScope("video")}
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
                    onClick={() => changeScope("all")}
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

                {!isCinemaMode && (
                  <a href="#alert-queue" className="inline-flex min-h-11 items-center gap-1.5 rounded-xl bg-[var(--accent-subtle)] px-3 text-xs font-semibold text-[var(--accent)] xl:hidden">
                    <ListFilter aria-hidden="true" className="h-4 w-4" />
                    {isTh ? "ดูรายการและตัวกรอง" : "View alerts & filters"} ({filteredAlerts.length})
                  </a>
                )}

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
                  <RefreshCw className={`w-3.5 h-3.5 ${isScanning || isStartingScan ? "motion-safe:animate-spin" : ""}`} />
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

            <div className="min-w-0 space-y-1 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-xs">
              <p className="break-words text-[var(--text)]">
                {isTh ? "วิดีโอสำหรับสแกน: " : "Scan target: "}
                <strong>{workspace.selectedVideo?.filename ?? (isTh ? "ยังไม่ได้เลือก" : "No video selected")}</strong>
              </p>
              {scope === "all" && <p className="text-[var(--text-muted)]">
                {isTh ? "รายการรวมแสดงทุกวิดีโอ แต่ปุ่มสแกนใช้กับวิดีโอที่เลือกเท่านั้น" : "The inbox shows all videos. Scan only runs on the selected video."}
              </p>}
            </div>

            {/* Live Phase 2 Progress Bar */}
            {isScanning && (
              <div className="rounded-xl border border-[var(--accent)]/30 bg-[var(--accent-subtle)] px-3 py-2 space-y-1.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[var(--accent)] font-medium">
                  <span className="flex items-center gap-1.5">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    {isTh ? "กำลังคัดกรองด้วย d1-3B และยืนยันด้วย Qwen3-VL-8B" : "Running d1-3B triage & Qwen3-VL-8B confirmation"}
                  </span>
                  <span className="font-mono font-bold">
                    {captionStatus?.completed_count || 0}/{captionStatus?.expected_count || 0} ({scanProgress}%)
                  </span>
                </div>
                <div role="progressbar" aria-label={isTh ? "ความคืบหน้าการสแกน" : "Scan progress"} aria-valuenow={scanProgress} aria-valuemin={0} aria-valuemax={100} className="w-full h-1.5 rounded-full bg-[var(--line)] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                    style={{ width: `${scanProgress}%` }}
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

          {alertsError !== null && (
            <div
              role="alert"
              className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-600 dark:text-red-300 flex items-center gap-2"
            >
              <AlertTriangle className="w-4 h-4 flex-shrink-0" />
              <span className="min-w-0 flex-1 break-words">{alertsError || (isTh ? "โหลดรายการแจ้งเตือนไม่สำเร็จ" : "Could not load alerts.")}</span>
              <button type="button" disabled={isLoadingAlerts} onClick={() => void fetchAlertsForScope(scope, activeVideoId)} className="min-h-11 shrink-0 rounded-lg border border-current px-3 font-semibold disabled:opacity-50">
                {isTh ? "ลองใหม่" : "Retry"}
              </button>
            </div>
          )}

          {/* Shared Video Studio Player with Anomaly Risk Heatmap */}
          {workspace.selectedVideo ? (
            <>
              <div
                ref={playerRef}
                role="region"
                tabIndex={-1}
                aria-label={isTh ? "วิดีโอเหตุการณ์" : "Alert video"}
                className="min-w-0 scroll-mt-4"
              >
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
              </div>

              <AlertNavigator alerts={filteredAlerts} index={visibleIndex} onSelect={handleSelectAlert} />
              {selectedAlert && needsVideoSwitch ? (
                <div className="app-panel rounded-2xl p-4 text-sm text-[var(--text)]">
                  <p role={unavailableVideo === selectedAlert.video_id ? "alert" : "status"} className="break-words">
                    {unavailableVideo === selectedAlert.video_id
                      ? isTh ? "เปิดวิดีโอนี้ไม่ได้ กรุณาลองใหม่" : "Could not open this video. Please try again."
                      : isTh ? "เหตุการณ์นี้อยู่ในวิดีโออื่น" : "This alert is in a different video."}
                    {" "}<strong>{selectedAlert.video_filename || selectedAlert.video_id}</strong>
                  </p>
                  <button type="button" onClick={() => handleSelectAlert(selectedAlert)} className="mt-2 min-h-11 rounded-xl bg-[var(--accent-subtle)] px-3 text-xs font-semibold text-[var(--accent)]">
                    {isTh ? "เปิดวิดีโอของเหตุการณ์นี้" : "Open alert video"}
                  </button>
                </div>
              ) : selectedAlert ? (
                <AnomalyEvidenceCard
                  videoId={workspace.selectedVideo.id}
                  scope={scope}
                  alert={selectedAlert}
                  review={selectedReview}
                  isSavingReview={savingReviewKey !== null}
                  reviewError={reviewError?.key === effectiveSelectedKey ? reviewError.message : null}
                  onSaveReview={(vid, sid, dec, note) => void handleSaveReview(vid, sid, dec, note)}
                  onSeekTo={(time, interval) => void navigateAndSeek(selectedAlert, time, interval)}
                />
              ) : !isLoadingAlerts && allAlerts.length > 0 ? (
                <div className="app-panel flex flex-wrap items-center justify-between gap-2 rounded-2xl p-3 text-xs text-[var(--text)]">
                  <p role="status">{isTh ? "ไม่มีเหตุการณ์ตรงกับตัวกรอง" : "No matching alerts."}</p>
                  <button
                    type="button"
                    onClick={() => { resetFilters(); setOnlyHighRisk(false); setShowRefuted(true); }}
                    className="min-h-11 rounded-xl bg-[var(--accent-subtle)] px-3 font-semibold text-[var(--accent)]"
                  >
                    {isTh ? "ดูฉากทั้งหมด" : "Show all scenes"} ({allAlerts.length})
                  </button>
                </div>
              ) : null}
            </>
          ) : (
            <div className="aspect-video app-panel rounded-2xl flex items-center justify-center text-[var(--muted)] border border-[var(--line)]">
              <div className="text-center space-y-2 p-6">
                <p className="text-sm font-semibold text-[var(--text)]">
                  {isTh ? "ยังไม่ได้เลือกวิดีโอ" : "No video selected"}
                </p>
                <p className="text-xs">
                  {isTh ? "เลือกวิดีโอจากคลังหรือนำเข้าไฟล์เพื่อเริ่มตรวจสอบ" : "Choose a video from the library or import a file to start screening."}
                </p>
                <button type="button" onClick={() => workspace.setShowUploadModal(true)} className="min-h-11 rounded-xl bg-[var(--accent-subtle)] px-4 text-xs font-semibold text-[var(--accent)]">
                  {isTh ? "นำเข้าเพื่อเริ่มตรวจสอบ" : "Import to start screening"}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Filterable Anomaly Alert Queue */}
        {!isCinemaMode && (
          <div id="alert-queue" tabIndex={-1} role="region" aria-label={isTh ? "รายการและตัวกรอง" : "Alerts and filters"} className="w-full min-w-0 scroll-mt-4 space-y-2 xl:w-auto xl:shrink-0 max-xl:[&>aside]:w-full">
            {filtersChanged && (
              <button type="button" onClick={resetFilters} className="min-h-11 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-3 text-xs font-semibold text-[var(--text)]">
                {isTh ? "คืนค่าตัวกรองเริ่มต้น" : "Reset filters"}
              </button>
            )}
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
              onSelectAlert={selectFromQueue}
            />
          </div>
        )}
      </main>

      {/* Shared Upload Modal */}
      {workspace.showUploadModal && (
        <UploadModal
          title={isTh ? "นำเข้าวิดีโอเพื่อตรวจจับสิ่งผิดปกติ" : "Import video for anomaly screening"}
          onClose={() => workspace.setShowUploadModal(false)}
          onUploadSuccess={(vid) => {
            void workspace.handleUploadSuccess(vid);
            pokePolling(12000);
          }}
        />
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
