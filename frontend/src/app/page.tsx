"use client";

import React, { useState, useEffect, useRef, useMemo } from "react";
import { X } from "lucide-react";
import { MomentItem, SearchResponse } from "@/lib/types";
import { apiClient } from "@/lib/api";
import { AppHeader } from "@/components/layout/AppHeader";
import { VideoSidebar } from "@/components/sidebar/VideoSidebar";
import { SearchSection } from "@/components/search/SearchSection";
import { SearchWarningBanner } from "@/components/search/SearchWarningBanner";
import { VideoPlayer } from "@/components/player/VideoPlayer";
import { ResultsPanel } from "@/components/results/ResultsPanel";
import { Dropzone } from "@/components/upload/Dropzone";
import { DeleteVideoModal } from "@/components/library/DeleteVideoModal";
import { DevPanel } from "@/components/dev/DevPanel";
import { ShortcutModal } from "@/components/ui/ShortcutModal";
import { momentIdentity, uniqueWarnings } from "@/lib/ui";
import { useCaptionStatus, useVideoWorkspace } from "@/lib/useVideoWorkspace";

const RECENT_QUERIES_KEY = "videomoment_recent_queries";

export default function DashboardPage() {
  const [searchQuery, setSearchQuery] = useState("");
  const [searchProfile, setSearchProfile] = useState<"fast" | "accurate">("fast");
  const [searchScope, setSearchScope] = useState<"video" | "all">("video");
  const [isSearching, setIsSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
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
      const activeEl = document.activeElement;
      const isInput =
        activeEl?.tagName === "INPUT" ||
        activeEl?.tagName === "TEXTAREA" ||
        (activeEl as HTMLElement)?.isContentEditable;

      if ((e.ctrlKey && e.key === "k") || (e.key === "/" && !isInput)) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (!isInput) {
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
      setSearchError("กรุณาเลือกวิดีโอก่อนค้นหา");
      return;
    }
    if (searchScope === "all" && workspace.videos.length === 0) {
      setSearchError("กรุณานำเข้าวิดีโอก่อนค้นหา");
      return;
    }

    persistRecentQuery(q);
    searchAbortRef.current?.abort();
    const requestId = ++searchRequestIdRef.current;
    const controller = new AbortController();
    searchAbortRef.current = controller;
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
      setSearchError(message || "ค้นหาไม่สำเร็จ กรุณาลองใหม่อีกครั้ง");
    } finally {
      if (requestId === searchRequestIdRef.current) setIsSearching(false);
    }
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

      {/* 2. Main 3-Column Responsive Layout */}
      <main className="flex-1 w-full max-w-[1680px] mx-auto p-3 sm:p-4 md:p-5 flex flex-col lg:flex-row gap-4 items-start">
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

          {searchError && (
            <div className="text-xs text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-700/40 rounded-xl px-4 py-3">
              {searchError}
            </div>
          )}

          {mappedWarnings.length > 0 && (
            <SearchWarningBanner
              warnings={mappedWarnings}
              onReindex={() => workspace.setShowUploadModal(true)}
            />
          )}

          {/* Video Studio Player */}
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
              searchQuery={searchQuery}
            />
          ) : (
            <div className="aspect-video app-panel rounded-2xl flex items-center justify-center text-[var(--muted)] border border-[var(--line)]">
              <div className="text-center space-y-2 p-6">
                <p className="text-sm font-semibold text-[var(--text)]">ยังไม่ได้เลือกวิดีโอ</p>
                <p className="text-xs">เลือกวิดีโอจากคลังทางซ้าย หรือคลิก &quot;+ นำเข้าวิดีโอ&quot; เพื่อเริ่มต้น</p>
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Results Panel (Moments Cards, Scene Captions & Video-RAG AI) */}
        {!isCinemaMode && (
          <ResultsPanel
            moments={searchResult?.moments || []}
            selectedVideo={workspace.selectedVideo}
            searchQuery={searchQuery}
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
      </main>

      {/* Video Upload Modal */}
      {workspace.showUploadModal && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="app-panel border border-[var(--line)] rounded-2xl max-w-2xl w-full p-6 shadow-2xl space-y-4 animate-in fade-in zoom-in-95 duration-200">
            <div className="flex items-center justify-between pb-2 border-b border-[var(--line)]">
              <h3 className="text-base font-bold text-[var(--text)]">นำเข้าวิดีโอเข้าสู่คลัง</h3>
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

      {/* Developer & System Telemetry Panel Modal */}
      <DevPanel isOpen={showDevPanel} onClose={() => setShowDevPanel(false)} />

      {/* Keyboard Shortcuts Modal */}
      <ShortcutModal isOpen={showShortcutModal} onClose={() => setShowShortcutModal(false)} />
    </div>
  );
}
