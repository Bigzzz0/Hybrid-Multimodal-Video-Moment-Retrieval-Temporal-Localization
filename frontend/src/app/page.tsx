"use client";

import React, { useState, useEffect, useRef, useMemo } from "react";
import { ArrowDown, Film, Loader2, Plus } from "lucide-react";
import { MomentItem, SearchResponse } from "@/lib/types";
import { apiClient } from "@/lib/api";
import { AppHeader } from "@/components/layout/AppHeader";
import { VideoSidebar } from "@/components/sidebar/VideoSidebar";
import { SearchSection } from "@/components/search/SearchSection";
import { SearchWarningBanner } from "@/components/search/SearchWarningBanner";
import { VideoPlayer } from "@/components/player/VideoPlayer";
import { ResultsPanel } from "@/components/results/ResultsPanel";
import { UploadModal } from "@/components/upload/UploadModal";
import { DeleteVideoModal } from "@/components/library/DeleteVideoModal";
import { DevPanel } from "@/components/dev/DevPanel";
import { ShortcutModal } from "@/components/ui/ShortcutModal";
import { useLanguage } from "@/lib/language";
import { momentIdentity, uniqueWarnings } from "@/lib/ui";
import { useCaptionStatus, useVideoWorkspace } from "@/lib/useVideoWorkspace";

const RECENT_QUERIES_KEY = "videomoment_recent_queries";

export default function DashboardPage() {
  const { language } = useLanguage();
  const isThai = language === "th";
  const [searchQuery, setSearchQuery] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [searchProfile, setSearchProfile] = useState<"fast" | "accurate">("fast");
  const [searchScope, setSearchScope] = useState<"video" | "all">("video");
  const [isSearching, setIsSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [didCancelSearch, setDidCancelSearch] = useState(false);
  const [recentQueries, setRecentQueries] = useState<string[]>([]);
  const [seekTime, setSeekTime] = useState<number | null>(null);
  const [seekSeq, setSeekSeq] = useState(0);
  const [highlightInterval, setHighlightInterval] = useState<[number, number] | null>(null);
  const [activeMoment, setActiveMoment] = useState<MomentItem | null>(null);
  const [activeMomentKey, setActiveMomentKey] = useState<string | null>(null);

  // Modals & Panels
  const [showDevPanel, setShowDevPanel] = useState(false);
  const [showShortcutModal, setShowShortcutModal] = useState(false);

  // Player enhancements
  const [isCinemaMode, setIsCinemaMode] = useState(false);
  const [isBoundaryAdjusted, setIsBoundaryAdjusted] = useState(false);
  const [isContextExpanded, setIsContextExpanded] = useState(false);

  const searchAbortRef = useRef<AbortController | null>(null);
  const searchRequestIdRef = useRef(0);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const clearSearchState = () => {
    searchAbortRef.current?.abort();
    searchRequestIdRef.current += 1;
    setIsSearching(false);
    setDidCancelSearch(false);
    setSubmittedQuery("");
    setSearchResult(null);
    setSearchError(null);
    setHighlightInterval(null);
    setActiveMoment(null);
    setActiveMomentKey(null);
    setSeekTime(null);
    setIsBoundaryAdjusted(false);
    setIsContextExpanded(false);
  };

  const workspace = useVideoWorkspace({
    onVideoChanged: (_video, opts) => {
      if (!opts?.preserveSearch) {
        clearSearchState();
      }
    },
  });

  const {
    captionStatus,
    isRunning: isCaptionRunning,
    isSubmitting: isCaptionSubmitting,
    isCancelling: isCaptionCancelling,
    triggerRebuild,
    triggerCancel,
    pokePolling,
  } = useCaptionStatus(workspace.selectedVideo?.id);

  // Load real recent queries once on mount
  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(RECENT_QUERIES_KEY) || "[]");
      if (Array.isArray(saved)) {
        setRecentQueries(saved.filter((x): x is string => typeof x === "string" && x.trim().length > 0).slice(0, 8));
      }
    } catch {}
  }, []);

  const persistRecentQuery = (q: string) => {
    const clean = q.trim();
    if (!clean) return;
    setRecentQueries((prev) => {
      const next = [clean, ...prev.filter((item) => item !== clean)].slice(0, 8);
      try {
        localStorage.setItem(RECENT_QUERIES_KEY, JSON.stringify(next));
      } catch {}
      return next;
    });
  };

  const triggerSeek = (t: number) => {
    setSeekTime(t);
    setSeekSeq((n) => n + 1);
  };

  // Global Keyboard Shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || e.keyCode === 229) return;
      const activeEl = document.activeElement;
      if (activeEl?.closest('[role="dialog"], dialog[open]')) return;
      const isInput =
        activeEl?.tagName === "INPUT" ||
        activeEl?.tagName === "TEXTAREA" ||
        activeEl?.tagName === "SELECT" ||
        (activeEl as HTMLElement)?.isContentEditable;
      const isSearchShortcut =
        (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k";

      if (isSearchShortcut || (e.key === "/" && !isInput && !e.ctrlKey && !e.metaKey && !e.altKey)) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (!isInput && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "t" || e.key === "T") {
          e.preventDefault();
          setIsCinemaMode((prev) => !prev);
        } else if (e.key === "?") {
          e.preventDefault();
          setShowShortcutModal((prev) => !prev);
        } else if (e.key === "[" && activeMoment) {
          e.preventDefault();
          triggerSeek(activeMoment.t_start);
        } else if (e.key === "]" && activeMoment) {
          e.preventDefault();
          triggerSeek(activeMoment.t_end);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [activeMoment]);

  const switchVideoForMoment = (m: MomentItem) => {
    if (!m.video_id || m.video_id === workspace.selectedVideo?.id) {
      return workspace.selectedVideo;
    }
    const target = workspace.videos.find((v) => v.id === m.video_id) || null;
    if (target) {
      workspace.selectVideo(target, { preserveSearch: true });
    }
    return target;
  };

  const handleSearch = async (queryToSearch?: string) => {
    const q = (queryToSearch !== undefined ? queryToSearch : searchQuery).trim();
    if (!q) return;

    if (queryToSearch !== undefined) {
      setSearchQuery(queryToSearch);
    }

    const videoId = workspace.selectedVideo?.id || "";
    if (searchScope === "video" && !videoId) {
      setSearchError(isThai ? "กรุณาเลือกวิดีโอก่อนค้นหา" : "Select a video before searching.");
      return;
    }
    if (searchScope === "all" && workspace.videos.length === 0) {
      setSearchError(isThai ? "กรุณานำเข้าวิดีโอก่อนค้นหา" : "Import a video before searching.");
      return;
    }

    persistRecentQuery(q);
    searchAbortRef.current?.abort();
    const requestId = ++searchRequestIdRef.current;
    const controller = new AbortController();
    searchAbortRef.current = controller;
    setSubmittedQuery(q);
    setDidCancelSearch(false);
    setIsSearching(true);
    setSearchError(null);
    setSearchResult(null);
    setActiveMoment(null);
    setActiveMomentKey(null);
    setHighlightInterval(null);
    setSeekTime(null);
    setIsBoundaryAdjusted(false);
    setIsContextExpanded(false);

    try {
      const topK = searchScope === "all" ? 8 : 5;
      const res = await apiClient.searchMoments(
        q,
        videoId,
        topK,
        searchProfile,
        controller.signal,
        searchScope
      );
      if (requestId !== searchRequestIdRef.current) return;
      setSearchResult(res);

      if (res.moments && res.moments.length > 0) {
        const first = res.moments[0];
        switchVideoForMoment(first);
        setActiveMoment(first);
        setActiveMomentKey(momentIdentity(first));
        triggerSeek(first.t_start);
        setHighlightInterval([first.t_start, first.t_end]);
      }
    } catch (err: any) {
      if (err?.code === "ERR_CANCELED" || err?.name === "CanceledError" || controller.signal.aborted) return;
      console.error("Search failed:", err);
      const detail = err?.response?.data?.detail;
      const message = typeof detail === "string" ? detail : detail?.message;
      setSearchError(message || (isThai ? "ค้นหาไม่สำเร็จ กรุณาลองใหม่อีกครั้ง" : "Search failed. Try again."));
    } finally {
      if (requestId === searchRequestIdRef.current) setIsSearching(false);
    }
  };

  const handleCancelSearch = () => {
    clearSearchState();
    setDidCancelSearch(true);
    searchInputRef.current?.focus();
  };

  const handleSelectMoment = (m: MomentItem) => {
    switchVideoForMoment(m);
    setActiveMoment(m);
    setActiveMomentKey(momentIdentity(m));
    triggerSeek(m.t_start);
    setHighlightInterval([m.t_start, m.t_end]);
    setIsContextExpanded(false);
    setIsBoundaryAdjusted(false);
  };

  const handleExpandContext = (m: MomentItem) => {
    const targetVideo = switchVideoForMoment(m);
    setActiveMoment(m);
    setActiveMomentKey(momentIdentity(m));
    const start = m.context_t_start ?? Math.max(0, m.t_start - 2);
    const maxDur = targetVideo?.duration_sec || workspace.selectedVideo?.duration_sec || m.t_end + 2;
    const end = m.context_t_end ?? Math.min(maxDur, m.t_end + 2);
    triggerSeek(start);
    setHighlightInterval([start, end]);
    setIsContextExpanded(true);
    setIsBoundaryAdjusted(false);
  };

  const handleResetBoundary = () => {
    if (!activeMoment || !searchResult) return;
    const original = searchResult.moments.find((m) => momentIdentity(m) === activeMomentKey);
    if (!original) return;
    setActiveMoment(original);
    setHighlightInterval([original.t_start, original.t_end]);
    setIsContextExpanded(false);
    setIsBoundaryAdjusted(false);
  };

  const handleBoundaryChange = (newStart: number, newEnd: number) => {
    setHighlightInterval([newStart, newEnd]);
    setIsBoundaryAdjusted(true);
  };

  const handleSeekFromQA = (time: number) => {
    setActiveMoment(null);
    setActiveMomentKey(null);
    setIsContextExpanded(false);
    setIsBoundaryAdjusted(false);
    triggerSeek(time);
    setHighlightInterval([time, Math.min(workspace.selectedVideo?.duration_sec || time + 4, time + 4.0)]);
  };

  const activeVideoId = workspace.selectedVideo?.id;
  const activeHeatmap = useMemo(() => {
    if (searchResult?.scope === "all" && activeVideoId) {
      return searchResult.heatmaps_by_video?.[activeVideoId] ?? [];
    }
    return searchResult?.timeline_heatmap || [];
  }, [searchResult, activeVideoId]);

  const activeVideoMoments = useMemo(() => {
    if (searchResult?.scope === "all" && activeVideoId) {
      return (searchResult.moments || []).filter((m) => m.video_id === activeVideoId);
    }
    return searchResult?.moments || [];
  }, [searchResult, activeVideoId]);

  const mappedWarnings = useMemo(
    () => uniqueWarnings(searchResult?.warnings || []),
    [searchResult?.warnings]
  );

  return (
    <div className="min-h-screen bg-[var(--bg)] flex flex-col font-sans transition-colors duration-200">
      {/* 1. App Header */}
      <AppHeader
        isCinemaMode={isCinemaMode}
        onToggleCinemaMode={() => setIsCinemaMode((prev) => !prev)}
        onOpenHotkeys={() => setShowShortcutModal(true)}
        onOpenSettings={() => setShowDevPanel(true)}
        activeVideoId={workspace.selectedVideo?.id}
      />

      {/* Search spans the player and results; the library remains a separate rail. */}
      <main className="flex-1 w-full max-w-[1680px] mx-auto p-3 sm:p-4 md:p-5 flex flex-col xl:flex-row gap-4 items-start">
        {/* Left Column: Video Library Sidebar */}
        {!isCinemaMode && (
          <VideoSidebar
            videos={workspace.videos}
            selectedVideo={workspace.selectedVideo}
            onSelectVideo={(vid) => workspace.selectVideo(vid)}
            onOpenUpload={() => workspace.setShowUploadModal(true)}
            onRequestDelete={workspace.handleRequestDelete}
          />
        )}

        {/* Center Column: Search Section + Video Studio Player */}
        <div className="flex-1 flex flex-col gap-4 min-w-0 w-full">
          {/* Natural Language Search Suite */}
          <SearchSection
            searchQuery={searchQuery}
            onSearchQueryChange={setSearchQuery}
            onSearch={handleSearch}
            isSearching={isSearching}
            searchProfile={searchProfile}
            onSearchProfileChange={setSearchProfile}
            searchScope={searchScope}
            onSearchScopeChange={setSearchScope}
            videoCount={workspace.videos.length}
            videoId={workspace.selectedVideo?.id}
            searchInputRef={searchInputRef}
            recentQueries={recentQueries}
            captionStatus={captionStatus}
            isCaptionRunning={isCaptionRunning}
            isCaptionSubmitting={isCaptionSubmitting}
            isCaptionCancelling={isCaptionCancelling}
            onRebuildCaptions={(density, force) => void triggerRebuild(density, force)}
            onCancelCaptions={() => void triggerCancel()}
          />

          {isSearching && (
            <div className="app-panel flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--line)] px-4 py-2">
              <div role="status" className="flex min-w-0 items-center gap-2 text-sm text-[var(--text-muted)]">
                <Loader2 aria-hidden="true" className="h-4 w-4 shrink-0 text-[var(--accent)] motion-safe:animate-spin" />
                <span className="break-words">{isThai ? "กำลังค้นหาช่วงวิดีโอ…" : "Finding matching moments…"}</span>
              </div>
              <button type="button" onClick={handleCancelSearch} className="min-h-10 rounded-lg border border-[var(--line)] px-3 text-sm font-semibold text-[var(--text)] hover:bg-[var(--accent-subtle)]">
                {isThai ? "ยกเลิกการค้นหา" : "Cancel search"}
              </button>
            </div>
          )}
          {didCancelSearch && (
            <p role="status" className="px-1 text-sm text-[var(--text-muted)]">
              {isThai ? "ยกเลิกแล้ว แก้คำค้นแล้วลองใหม่ได้" : "Search canceled. Edit the query and try again."}
            </p>
          )}

          {searchError && (
            <div role="alert" className="text-sm text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-700/40 rounded-xl px-4 py-3">
              {searchError}
            </div>
          )}

          {!isCinemaMode && searchResult && !searchResult.moments?.length && (
            <div className="app-panel flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--line)] px-4 py-2 min-[1360px]:hidden">
              <span role="status" className="text-sm text-[var(--text-muted)]">
                {isThai ? "ไม่พบช่วงที่ตรงกับคำค้นนี้" : "No close matches for this query."}
              </span>
              <button type="button" onClick={() => searchInputRef.current?.focus()} className="min-h-10 rounded-lg border border-[var(--line)] px-3 text-sm font-semibold text-[var(--accent)] hover:bg-[var(--accent-subtle)]">
                {isThai ? "แก้คำค้น" : "Edit query"}
              </button>
            </div>
          )}

          {!isCinemaMode && !!searchResult?.moments?.length && (
            <a
              href="#search-results"
              className="inline-flex min-h-11 items-center justify-between gap-3 rounded-xl border border-[var(--line)] bg-[var(--panel)] px-4 text-sm font-semibold text-[var(--accent)] hover:bg-[var(--accent-subtle)] min-[1360px]:hidden"
            >
              <span>{isThai ? `ดูผลการค้นหา ${searchResult.moments.length} ช่วง` : `View results (${searchResult.moments.length})`}</span>
              <ArrowDown aria-hidden="true" className="h-4 w-4 shrink-0" />
            </a>
          )}

          {mappedWarnings.length > 0 && (
            <SearchWarningBanner
              warnings={mappedWarnings}
              onReindex={() => workspace.setShowUploadModal(true)}
            />
          )}

          <div className={isCinemaMode ? "min-w-0" : "grid min-w-0 items-start gap-4 min-[1360px]:grid-cols-[minmax(0,1fr)_minmax(20rem,24rem)]"}>
            <div id="clip-player" tabIndex={-1} className="min-w-0 scroll-mt-4">
              {workspace.selectedVideo ? (
                <VideoPlayer
                  streamUrl={apiClient.getVideoStreamUrl(workspace.selectedVideo.id)}
                  duration={workspace.selectedVideo.duration_sec}
                  seekTime={seekTime}
                  seekSeq={seekSeq}
                  highlightInterval={highlightInterval}
                  heatmapData={activeHeatmap}
                  moments={activeVideoMoments}
                  keyframeRecords={workspace.keyframeRecords}
                  fps={workspace.selectedVideo.fps || 25}
                  isCinemaMode={isCinemaMode}
                  onToggleCinemaMode={() => setIsCinemaMode(!isCinemaMode)}
                  onBoundaryChange={handleBoundaryChange}
                  boundaryAdjusted={isBoundaryAdjusted}
                  contextExpanded={isContextExpanded}
                  onResetBoundary={handleResetBoundary}
                  groundingEvidence={activeMoment?.grounding_evidence || []}
                  videoMetadata={workspace.selectedVideo}
                  activeMoment={activeMoment}
                  searchQuery={submittedQuery}
                />
              ) : (
                <section className="app-panel flex min-h-60 items-center justify-center rounded-2xl border border-dashed border-[var(--line-strong)] px-5 py-8 text-center lg:min-h-80">
                  <div className="max-w-sm space-y-3">
                    <Film aria-hidden="true" className="mx-auto h-9 w-9 text-[var(--accent)]" />
                    <h2 className="text-lg font-semibold text-[var(--text)]">
                      {isThai ? "เลือกวิดีโอเพื่อเริ่มค้นหา" : "Choose a video to get started"}
                    </h2>
                    <p className="text-sm text-[var(--text-muted)]">
                      {isThai ? "เลือกจากคลังวิดีโอ หรือนำเข้าไฟล์ใหม่เพื่อค้นหาช่วงที่ต้องการ" : "Pick a video from the library or import a file to search for a moment."}
                    </p>
                    <button type="button" onClick={() => workspace.setShowUploadModal(true)} className="inline-flex min-h-11 items-center gap-2 rounded-xl border border-[var(--accent)] bg-[var(--accent-subtle)] px-4 text-sm font-semibold text-[var(--accent)]">
                      <Plus aria-hidden="true" className="h-4 w-4" />
                      {isThai ? "นำเข้าวิดีโอ" : "Import video"}
                    </button>
                  </div>
                </section>
              )}
            </div>

            {/* Right Column: Results Panel (Moments Cards, Scene Captions & Video-RAG AI) */}
            {!isCinemaMode && (
              <ResultsPanel
                moments={searchResult?.moments || []}
                selectedVideo={workspace.selectedVideo}
                searchQuery={submittedQuery}
                isSearching={isSearching}
                searchError={searchError}
                hasSearched={searchResult !== null}
                searchScope={searchResult?.scope ?? searchScope}
                searchedVideosCount={searchResult?.searched_videos_count}
                activeMoment={activeMoment}
                onSelectMoment={handleSelectMoment}
                onExpandContext={handleExpandContext}
                onSeekToTimestamp={handleSeekFromQA}
                onSearchWithQuery={(q) => {
                  setSearchQuery(q);
                  void handleSearch(q);
                }}
              />
            )}
          </div>
        </div>
      </main>

      {workspace.showUploadModal && (
        <UploadModal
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

      {/* Developer & System Telemetry Panel Modal */}
      <DevPanel isOpen={showDevPanel} onClose={() => setShowDevPanel(false)} />

      {/* Keyboard Shortcuts Modal */}
      <ShortcutModal isOpen={showShortcutModal} onClose={() => setShowShortcutModal(false)} />
    </div>
  );
}
