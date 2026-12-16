"use client";
import React, { useState, useEffect } from "react";
import {
  ListFilter,
  MessageSquare,
  Sparkles,
  Download,
  Bookmark,
  BookmarkCheck,
  Check,
  Copy,
  Loader2,
  Trash2,
  ChevronDown,
  ChevronUp,
  Maximize2,
  Film,
  Layers,
  ArrowRight,
} from "lucide-react";
import { MomentItem, VideoMetadata, SceneCaptionItem } from "@/lib/types";
import { apiClient } from "@/lib/api";
import { VideoQAPanel } from "@/components/rag/VideoQAPanel";
import { SearchEmptyState } from "@/components/search/SearchEmptyState";
import { SceneCaptionsList } from "./SceneCaptionsList";
import { useClipExports } from "./useClipExports";
import { useLanguage } from "@/lib/language";
import { momentIdentity } from "@/lib/ui";
interface ResultsPanelProps {
  moments: MomentItem[];
  selectedVideo: VideoMetadata | null;
  searchQuery: string;
  hasSearched?: boolean;
  isSearching?: boolean;
  searchError?: string | null;
  searchScope?: "video" | "all";
  searchedVideosCount?: number;
  activeMoment: MomentItem | null;
  onSelectMoment: (moment: MomentItem) => void;
  onExpandContext?: (moment: MomentItem) => void;
  onSeekToTimestamp: (time: number) => void;
  onSearchWithQuery?: (query: string) => void;
}
interface SavedSearch {
  id: string;
  query: string;
  tag?: string;
  date: string;
}

const STORAGE_KEY = "videomoment_saved_searches";
const formatSeconds = (seconds: number) => {
  const ticks = Math.max(0, Math.round((Number.isFinite(seconds) ? seconds : 0) * 10));
  const whole = Math.floor(ticks / 10);
  const parts = [Math.floor(whole / 60) % 60, whole % 60];
  if (whole >= 3600) parts.unshift(Math.floor(whole / 3600));
  return `${parts.map((part) => String(part).padStart(2, "0")).join(":")}.${ticks % 10}`;
};

export const ResultsPanel: React.FC<ResultsPanelProps> = ({
  moments,
  selectedVideo,
  searchQuery,
  hasSearched = false,
  isSearching = false,
  searchError,
  searchScope = "video",
  searchedVideosCount,
  activeMoment,
  onSelectMoment,
  onExpandContext,
  onSeekToTimestamp,
  onSearchWithQuery,
}) => {
  const { language, t } = useLanguage();
  const [activeTab, setActiveTab] = useState<"moments" | "scenes" | "rag">("moments");
  const [savedSearches, setSavedSearches] = useState<SavedSearch[]>([]);
  const [copy, setCopy] = useState<{ index: number; fallback?: string } | null>(null);
  const copyAttempt = React.useRef(0);
  const isSavedCurrent = savedSearches.some(({ query }) => query === searchQuery.trim());
  const [announcement, setAnnouncement] = useState("");
  const tabsId = React.useId();
  const [drawer, setDrawer] = useState<{ id: string; type: "context" | "details" } | null>(null);
  const [notice, setNotice] = useState("");
  const [sceneData, setSceneData] = useState<{ id: string; items: SceneCaptionItem[] } | null>(null);
  const [scenesLoading, setScenesLoading] = useState(false);
  const [targetSceneId, setTargetSceneId] = useState<string | null>(null);
  const [sceneVersion, refreshScenes] = React.useReducer((value) => value + 1, 0);
  const videoId = selectedVideo?.id;
  const resultsKey = JSON.stringify([searchQuery, moments.map((m) => [m.video_id || videoId, momentIdentity(m)])]);
  const { currentJob, exportBusy, failedCount, ready, handleExport } = useClipExports(moments, videoId, resultsKey);
  const scenes = sceneData && sceneData.id === videoId ? sceneData.items : [];
  const th = language === "th";
  const listRef = React.useRef<HTMLDivElement>(null);
  const copyTimer = React.useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    let cancelled = false;
    setTargetSceneId(null);
    setScenesLoading(Boolean(videoId));
    if (!videoId) return;
    apiClient.getVideoScenes(videoId)
      .then((items) => { if (!cancelled) setSceneData({ id: videoId, items: items || [] }); })
      .catch(() => { if (!cancelled) setSceneData(null); })
      .finally(() => { if (!cancelled) setScenesLoading(false); });
    return () => { cancelled = true; };
  }, [videoId, sceneVersion]);

  useEffect(() => {
    if (isSearching) {
      setActiveTab("moments");
      setDrawer(null);
      setNotice("");
      setAnnouncement("");
      if (listRef.current) listRef.current.scrollTop = 0;
    }
  }, [isSearching]);

  useEffect(() => {
    setCopy(null);
    return () => {
      copyAttempt.current++;
      if (copyTimer.current) clearTimeout(copyTimer.current);
    };
  }, [resultsKey]);

  const findMatchingScene = (m: MomentItem): SceneCaptionItem | null => {
    if (m.video_id && m.video_id !== videoId) return null;
    const mid = (m.t_start + m.t_end) / 2;
    return scenes.find((s) => s.t_start <= mid && mid < s.t_end)
      ?? scenes.find((s) => s.t_start < m.t_end && s.t_end > m.t_start)
      ?? null;
  };

  const toggleDrawer = (m: MomentItem, type: "context" | "details") => {
    const id = momentIdentity(m);
    const isOpen = drawer?.id === id && drawer.type === type;
    setDrawer(isOpen ? null : { id, type });
    if (type === "context" && !isOpen) onExpandContext?.(m);
    else if (drawer?.type === "context" && activeMoment && momentIdentity(activeMoment) === drawer.id) {
      onSelectMoment(activeMoment);
    }
  };

  const handleJumpToScene = (e: React.MouseEvent, sceneId: string) => {
    e.stopPropagation();
    setTargetSceneId(sceneId);
    setActiveTab("scenes");
  };

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
      if (Array.isArray(saved)) setSavedSearches(saved.filter((s) => typeof s?.query === "string" && typeof s.id === "string"));
    } catch {
      // An unavailable or malformed browser store must not block search.
    }
  }, []);

  const updateSaved = (entries: SavedSearch[]) => {
    setSavedSearches(entries);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
      setNotice("");
    } catch {
      setNotice(th ? "เบราว์เซอร์ไม่อนุญาตให้บันทึก ใช้ได้เฉพาะครั้งนี้" : "Storage unavailable. Changes apply to this session only.");
    }
  };
  const saveCurrentSearch = () => {
    const query = searchQuery.trim();
    if (!query) return;
    const entry = { id: Date.now().toString(), query, date: new Date().toISOString() };
    updateSaved([entry, ...savedSearches.filter((s) => s.query !== query)].slice(0, 10));
    setAnnouncement(t("results.savedSearch"));
  };

  const handleCopyTime = async (m: MomentItem, index: number) => {
    const attempt = ++copyAttempt.current;
    const value = `${formatSeconds(m.t_start)} - ${formatSeconds(m.t_end)}`;
    if (copyTimer.current) clearTimeout(copyTimer.current);
    setCopy(null);
    setAnnouncement("");
    try {
      await navigator.clipboard.writeText(value);
      if (copyAttempt.current !== attempt) return;
      setCopy({ index });
      setAnnouncement(`${t("results.copied")} ${value}`);
      copyTimer.current = setTimeout(() => setCopy(null), 2000);
    } catch {
      if (copyAttempt.current === attempt) setCopy({ index, fallback: value });
    }
  };

  const tabs = [
    { key: "moments", Icon: ListFilter, label: th ? "ผลลัพธ์" : "Matches" },
    { key: "scenes", Icon: Film, label: th ? "ฉาก" : "Scenes" },
    { key: "rag", Icon: MessageSquare, label: th ? "ถาม AI" : "Ask AI" },
  ] as const;
  const actionClass = "inline-flex min-h-10 items-center justify-center gap-1 rounded-lg px-1.5 text-xs font-medium text-[var(--muted)] hover:bg-[var(--accent-subtle)] hover:text-[var(--accent)] focus-visible:outline-2 focus-visible:outline-[var(--accent)] disabled:opacity-50";
  return (
    <aside id="search-results" tabIndex={-1} aria-label={t("results.foundMoments")} className="w-full min-w-0 scroll-mt-4 flex-shrink-0 flex flex-col gap-3">
      <div role="tablist" aria-label={th ? "มุมมองวิดีโอ" : "Video views"} className="app-panel grid grid-cols-3 gap-1 rounded-2xl border border-[var(--line)] p-1">
        {tabs.map(({ key, Icon, label }, index) => (
          <button
            key={key}
            type="button"
            id={`${tabsId}-${key}`}
            role="tab"
            aria-selected={activeTab === key}
            aria-controls={`${tabsId}-${key}-panel`}
            tabIndex={activeTab === key ? 0 : -1}
            onKeyDown={(event) => {
              const next = event.key === "ArrowRight" ? (index + 1) % tabs.length
                : event.key === "ArrowLeft" ? (index + tabs.length - 1) % tabs.length
                : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : null;
              if (next === null) return;
              event.preventDefault();
              const target = tabs[next].key;
              setActiveTab(target);
              document.getElementById(`${tabsId}-${target}`)?.focus();
            }}
            onClick={() => setActiveTab(key)}
            className={`flex min-h-10 items-center justify-center gap-1.5 rounded-xl text-xs font-semibold transition-colors ${activeTab === key ? "bg-[var(--accent)] text-white" : "text-[var(--muted)] hover:bg-[var(--accent-subtle)] hover:text-[var(--text)]"}`}
          >
            <Icon className="h-4 w-4" aria-hidden />{label}
          </button>
        ))}
      </div>
      {selectedVideo && activeTab !== "moments" && (
        <p role="status" className="flex min-w-0 items-center gap-1.5 px-1 text-xs text-[var(--muted)]">
          <Film aria-hidden className="size-3.5 shrink-0" />
          <span className="shrink-0">{th ? "วิดีโอที่เลือก:" : "Selected video:"}</span>
          <span className="truncate font-medium text-[var(--text)]" title={selectedVideo.filename}>{selectedVideo.filename}</span>
        </p>
      )}
      {activeMoment && activeTab === "moments" && (
        <a href="#clip-player" className="self-start rounded-lg px-2 py-1.5 text-xs font-medium text-[var(--accent)] underline underline-offset-4 min-[1360px]:hidden">
          {th ? "กลับไปที่เครื่องเล่น" : "Back to player"}
        </a>
      )}
      <div role="status" aria-live="polite" className="sr-only">{announcement}</div>
      {tabs.map(({ key }) => key !== activeTab && (
        <div key={key} id={`${tabsId}-${key}-panel`} role="tabpanel" aria-labelledby={`${tabsId}-${key}`} hidden />
      ))}
      <div id={`${tabsId}-${activeTab}-panel`} role="tabpanel" aria-labelledby={`${tabsId}-${activeTab}`} tabIndex={0}>
      {activeTab === "moments" ? (
        <div className="flex min-w-0 flex-col gap-3">
          {isSearching ? (
            <div role="status" className="app-panel flex items-center justify-center gap-2 rounded-2xl border border-[var(--line)] p-6 text-sm">
              <Loader2 aria-hidden className="size-4 animate-spin text-[var(--accent)]" />
              {th ? "กำลังค้นหาช่วงเวลา…" : "Finding moments…"}
            </div>
          ) : searchError ? (
            <div className="app-panel rounded-2xl border border-[var(--line)] p-4 text-sm">
              <p>{th ? "ค้นหาไม่สำเร็จ" : "Search failed"}</p>
              {onSearchWithQuery && searchQuery.trim() && (
                <button type="button" className={actionClass} onClick={() => onSearchWithQuery(searchQuery)}>
                  {th ? "ลองค้นหาอีกครั้ง" : "Retry search"}
                </button>
              )}
            </div>
          ) : moments.length === 0 ? (
            <SearchEmptyState state={hasSearched ? "no_match" : "initial"} />
          ) : (
            <>
              <div className="px-1">
                <div className="flex flex-wrap items-baseline justify-between gap-1">
                  <h3 role="status" className="text-sm font-semibold text-[var(--text)]">
                    {t("results.found")} {moments.length} {t("results.momentsCount")}
                  </h3>
                  <span className="text-xs text-[var(--muted)]">{t("results.rankedBy")}</span>
                </div>
                <p className="mt-1 line-clamp-2 break-words text-xs text-[var(--muted)]">
                  “{searchQuery}” · {searchScope === "all"
                    ? th ? `${searchedVideosCount ?? 0} วิดีโอ` : `${searchedVideosCount ?? 0} videos`
                    : selectedVideo?.filename || t("results.videoFallback")}
                </p>
              </div>
              {exportBusy && !currentJob && (
                <p role="status" className="text-xs text-[var(--muted)]">
                  {th ? "กำลังส่งออกคลิปจากการค้นหาก่อนหน้า…" : "Exporting clips from the previous search…"}
                </p>
              )}
              <div ref={listRef} className="flex min-w-0 flex-col gap-2.5 lg:max-h-[min(64vh,660px)] lg:overflow-y-auto lg:pr-1">
                {moments.map((m, idx) => {
                  const id = momentIdentity(m);
                  const isActive = activeMoment !== null && momentIdentity(activeMoment) === id;
                  const isExpanded = drawer?.id === id && drawer.type === "details";
                  const isContextExpanded = drawer?.id === id && drawer.type === "context";
                  const matchedScene = findMatchingScene(m);
                  const copied = copy?.index === idx && !copy.fallback;
                  const clip = currentJob?.clips[idx];
                  const exporting = currentJob?.current === idx;
                  const range = `${formatSeconds(m.t_start)} – ${formatSeconds(m.t_end)}`;
                  const showVideoBadge = Boolean(m.video_filename && (searchScope === "all" || (m.video_id && m.video_id !== videoId)));
                  return (
                    <article
                      key={`${id}-${idx}`}
                      className={`app-panel rounded-2xl border p-2.5 transition-colors ${isActive ? "border-[var(--accent)] ring-1 ring-inset ring-[var(--accent)]" : "border-[var(--line)] hover:border-[var(--accent)]/60"}`}
                    >
                      <button
                        type="button"
                        aria-current={isActive ? "true" : undefined}
                        onClick={() => { setDrawer(null); onSelectMoment(m); }}
                        className="group flex w-full min-w-0 items-start gap-2.5 rounded-lg text-left focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
                      >
                        <span className="relative flex aspect-video w-[35%] max-w-36 shrink-0 items-center justify-center overflow-hidden rounded-lg bg-slate-900 text-white">
                          <Film className="absolute size-5 opacity-50" aria-hidden />
                          {m.preview_frame_path && (
                            <img alt="" loading="lazy" src={apiClient.getFramePreviewUrl(m.preview_frame_path)}
                              onError={(event) => { event.currentTarget.hidden = true; }}
                              className="absolute inset-0 h-full w-full object-cover" />
                          )}
                          <span className="absolute bottom-1 right-1 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[11px]">
                            {Math.max(0, m.t_end - m.t_start).toFixed(1)}s
                          </span>
                        </span>
                        <span className="flex min-w-0 flex-1 flex-col gap-1">
                          <span className="flex flex-wrap items-center gap-x-2 text-xs">
                            <span className="font-semibold text-[var(--accent)]">#{idx + 1}</span>
                            <span className="font-mono font-semibold tabular-nums text-[var(--text)] group-hover:underline"><span className="sr-only">{th ? "ช่วงผลลัพธ์ " : "Match range "}</span>{range}</span>
                          </span>
                          {showVideoBadge && <span title={m.video_filename ?? undefined} className="truncate text-xs text-[var(--muted)]">{m.video_filename}</span>}
                          <span className="line-clamp-2 break-words text-[13px] leading-5 text-[var(--text)]">
                            {m.caption_preview || matchedScene?.summary || m.caption_full || t("results.detectedMoment")}
                          </span>
                          <span className="flex flex-wrap gap-x-2 text-xs text-[var(--muted)]">
                            {Number.isFinite(m.score) && <span>{th ? "คะแนน" : "Score"} {m.score.toFixed(2)}</span>}
                            {isActive && <span className="font-medium text-[var(--accent)]">{th ? "เลือกอยู่" : "Selected"}</span>}
                          </span>
                        </span>
                      </button>
                      <div className="mt-2 flex flex-wrap justify-between gap-x-0.5 border-t border-[var(--line)] pt-1">
                        <button type="button" className={actionClass} title={t("results.copyTooltip")} onClick={() => void handleCopyTime(m, idx)}>
                          {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
                          <span>{t(copied ? "results.copied" : "results.copy")}</span>
                        </button>
                        <button type="button" aria-expanded={isContextExpanded} className={actionClass} title={t("results.contextTooltip")} onClick={() => toggleDrawer(m, "context")}>
                          <Maximize2 className="size-3.5" />{t("results.context")}
                        </button>
                        {(m.caption_full || m.verifier_evidence || matchedScene?.summary) && (
                          <button type="button" aria-expanded={isExpanded} className={actionClass} onClick={() => toggleDrawer(m, "details")}>
                            {t("results.details")}{isExpanded ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
                          </button>
                        )}
                        <button type="button" className={actionClass} title={th ? "ตัดและดาวน์โหลดคลิปช่วงนี้" : "Export clip"} disabled={exportBusy} onClick={() => void handleExport(idx)}>
                          {exporting ? <Loader2 className="size-3.5 animate-spin" /> : <Download className="size-3.5" />}
                          {exporting ? t("results.exporting") : clip === "failed" ? (th ? "ลองใหม่" : "Retry") : t("results.export")}
                        </button>
                      </div>
                      {copy?.index === idx && copy.fallback && (
                        <label className="mt-1 block rounded-lg bg-[var(--bg)] p-2 text-xs text-[var(--text)]">
                          <span role="alert">{th ? "คัดลอกอัตโนมัติไม่ได้ แตะเพื่อเลือกแล้วคัดลอกเอง" : "Clipboard unavailable. Select and copy the time range below."}</span>
                          <input readOnly value={copy.fallback}
                            onFocus={(e) => e.currentTarget.select()} onClick={(e) => e.currentTarget.select()}
                            className="mt-1 min-h-10 w-full rounded-md border border-[var(--line)] bg-[var(--panel)] px-2 font-mono text-sm" />
                        </label>
                      )}
                      {clip === "failed" ? (
                        <p role="alert" className="mt-1 rounded-lg bg-[var(--bg)] p-2 text-xs text-[var(--text)]">
                          {th ? `ส่งออกคลิป #${idx + 1} ไม่สำเร็จ` : `Could not export clip #${idx + 1}.`}
                        </p>
                      ) : clip && (
                        <div className="mt-1 flex flex-wrap items-center justify-between gap-x-2 rounded-lg bg-[var(--accent-subtle)] px-2 text-xs">
                          <span role={currentJob?.batch ? undefined : "status"} className="flex items-center gap-1">
                            <Check aria-hidden className="size-3.5" />{th ? "คลิปพร้อมแล้ว" : "Clip ready"}
                          </span>
                          <a download={clip.filename} href={clip.url} className="inline-flex min-h-10 items-center font-semibold text-[var(--accent)] underline underline-offset-4">
                            {th ? "ดาวน์โหลด" : "Download"}<span className="sr-only"> #{idx + 1}</span>
                          </a>
                        </div>
                      )}
                      {/* Expandable Context & Scene Drawer */}
                      {isContextExpanded && (
                        <div
                          className="p-3 rounded-xl bg-[var(--bg)] border border-[var(--line)] text-xs space-y-2 mt-1 text-[var(--text)] animate-in fade-in duration-150 shadow-xs"
                        >
                          {/* Context Window Header */}
                          <div className="flex flex-wrap gap-y-1 items-center justify-between border-b border-[var(--line)]/60 pb-1.5">
                            <div className="flex items-center gap-1.5 text-[var(--accent)] font-semibold text-xs">
                              <Layers className="w-3.5 h-3.5" />
                              <span>{t("results.contextWindow")}</span>
                            </div>
                            <span className="font-mono text-xs text-[var(--text)] bg-[var(--panel)] px-2 py-0.5 rounded-md border border-[var(--line)] font-medium">
                              {formatSeconds(m.context_t_start ?? Math.max(0, m.t_start - 2))} –{" "}
                              {formatSeconds(
                                m.context_t_end ??
                                  (m.video_id && m.video_id !== selectedVideo?.id
                                    ? m.t_end + 2
                                    : Math.min(selectedVideo?.duration_sec || m.t_end + 2, m.t_end + 2))
                              )}
                            </span>
                          </div>

                          {/* Matched Scene Card */}
                          {matchedScene ? (
                            <div className="space-y-2">
                              <div className="flex flex-wrap gap-y-1 items-center justify-between gap-2">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <Film className="w-3.5 h-3.5 text-[var(--accent)]" />
                                  <span className="font-bold text-[var(--text)] text-xs">
                                    {language === "th" ? `ฉากที่ ${matchedScene.scene_index + 1}` : `Scene ${matchedScene.scene_index + 1}`}
                                  </span>
                                  <span className="text-xs font-mono text-[var(--muted)]">
                                    ({formatSeconds(matchedScene.t_start)} - {formatSeconds(matchedScene.t_end)} · {matchedScene.duration_sec.toFixed(1)}s)
                                  </span>
                                </div>

                                <button
                                  type="button"
                                  onClick={(e) => handleJumpToScene(e, matchedScene.scene_id)}
                                  className="flex items-center gap-1 text-xs text-[var(--accent)] hover:underline font-semibold bg-[var(--accent)]/10 hover:bg-[var(--accent)]/20 px-2 py-0.5 rounded-md transition-colors"
                                  title={language === "th" ? "เปิดดูฉากนี้ในแท็บฉาก & แคปชัน" : "Open in Scenes & Captions tab"}
                                >
                                  <span>{t("results.openInScenes")}</span>
                                  <ArrowRight className="w-3 h-3" />
                                </button>
                              </div>

                              {/* Scene Summary / Caption */}
                              <div className="p-2 rounded-lg bg-[var(--panel)] border border-[var(--line)] space-y-1">
                                <div className="text-xs uppercase font-semibold text-[var(--muted)] flex items-center gap-1">
                                  <Sparkles className="w-3 h-3 text-[var(--accent)]" />
                                  <span>{t("results.sceneCaption")}</span>
                                </div>
                                <p className="text-xs leading-relaxed text-[var(--text)] font-normal">
                                  {matchedScene.summary || m.caption_full || (
                                    <span className="text-[var(--muted)] italic">
                                      {t("results.noSceneCaption")}
                                    </span>
                                  )}
                                </p>
                              </div>

                              {/* Action & Object Tags */}
                              {((matchedScene.structured?.actions && matchedScene.structured.actions.length > 0) ||
                                (matchedScene.structured?.objects && matchedScene.structured.objects.length > 0)) && (
                                <div className="flex flex-wrap items-center gap-1 pt-0.5">
                                  {matchedScene.structured?.actions?.map((act, i) => (
                                    <span
                                      key={`act-${i}`}
                                      className="px-1.5 py-0.5 rounded text-xs bg-[var(--accent)]/15 text-[var(--accent)] border border-[var(--accent)]/30 font-medium"
                                    >
                                      {act}
                                    </span>
                                  ))}
                                  {matchedScene.structured?.objects?.map((obj, i) => (
                                    <span
                                      key={`obj-${i}`}
                                      className="px-1.5 py-0.5 rounded text-xs bg-[var(--line)]/50 text-[var(--text)] border border-[var(--line)]"
                                    >
                                      {obj}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          ) : (
                            <div className="text-xs text-[var(--muted)] italic py-1">
                              {scenesLoading ? t("results.loadingContext") : (m.caption_full || t("results.noSceneCaption"))}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Expandable Caption / Evidence Drawer */}
                      {isExpanded && !isContextExpanded && (
                        <div
                          className="p-2.5 rounded-xl bg-[var(--bg)] border border-[var(--line)] text-xs space-y-2 mt-1 text-[var(--text)] animate-in fade-in duration-150"
                        >
                          {(m.caption_full || matchedScene?.summary) && (
                            <div>
                              <div className="font-semibold text-xs uppercase tracking-wider text-[var(--muted)] mb-0.5">
                                {language === "th" ? "คำบรรยาย" : "Generated Caption"}
                              </div>
                              <p className="text-xs leading-relaxed break-words whitespace-pre-wrap text-[var(--muted)]">
                                {m.caption_full || matchedScene?.summary}
                              </p>
                            </div>
                          )}
                          {m.verifier_evidence && (
                            <div>
                              <div className="font-semibold text-xs uppercase tracking-wider text-[var(--accent)] mb-0.5">
                                Accurate Verifier
                              </div>
                              <div className="flex flex-wrap gap-2 text-xs font-mono text-[var(--muted)]">
                                <span>{th ? "พบเหตุการณ์" : "Event"}: {m.verifier_evidence.event_present ? (th ? "ใช่" : "Yes") : (th ? "ไม่" : "No")}</span>
                                <span>{th ? "ความมั่นใจ" : "Confidence"}: {m.verifier_evidence.confidence.toFixed(2)}</span>
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="button" disabled={exportBusy} onClick={() => void handleExport("all")}
                  className={actionClass + " flex-auto border border-[var(--line)] bg-[var(--panel)]"}>
                  {exportBusy && currentJob?.batch ? <Loader2 className="size-4 animate-spin" /> : <Download className="size-4" />}
                  {t(exportBusy && currentJob?.batch ? "results.exportingAll" : "results.exportAll")}
                </button>
                <button type="button" onClick={saveCurrentSearch} disabled={!searchQuery.trim() || isSavedCurrent}
                  className={actionClass + " flex-auto border border-[var(--line)] bg-[var(--panel)]"}>
                  {isSavedCurrent ? <BookmarkCheck className="size-4" /> : <Bookmark className="size-4" />}
                  {t(isSavedCurrent ? "results.savedSearch" : "results.saveSearch")}
                </button>
              </div>
              {currentJob?.batch && (
                <div className="flex flex-wrap items-center justify-between gap-x-2 rounded-xl bg-[var(--accent-subtle)] px-3 py-1 text-xs text-[var(--text)]">
                  <p role="status" className="py-2">
                    {th ? `พร้อมดาวน์โหลด ${ready}/${moments.length} คลิป` : `Clips ready: ${ready}/${moments.length}`}
                    {currentJob.current !== undefined && (th ? ` · กำลังส่งออก #${currentJob.current + 1}` : ` · Exporting #${currentJob.current + 1}`)}
                  </p>
                  {!exportBusy && failedCount > 0 && (
                    <button type="button" className={actionClass + " !text-[var(--accent)] underline underline-offset-4"} onClick={() => void handleExport("failed")}>
                      {th ? `ลองใหม่เฉพาะที่ไม่สำเร็จ (${failedCount})` : `Retry failed (${failedCount})`}
                    </button>
                  )}
                </div>
              )}
            </>
          )}
          {notice && <p role="alert" className="px-1 text-xs text-[var(--text)]">{notice}</p>}
          {savedSearches.length > 0 && (
            <div className="space-y-1 border-t border-[var(--line)] pt-3">
              <h4 className="px-1 text-xs font-semibold text-[var(--muted)]">{t("results.savedSearches")}</h4>
              {savedSearches.map((item) => (
                <div key={item.id} className="flex min-w-0 gap-1">
                  <button type="button" disabled={!onSearchWithQuery || isSearching} onClick={() => onSearchWithQuery?.(item.query)}
                    className={actionClass + " min-w-0 flex-1 !justify-start text-left"}>
                    <Bookmark className="size-3.5 shrink-0" /><span className="truncate">{item.query}</span>
                  </button>
                  <button type="button" className={actionClass + " w-10 shrink-0"} title={t("results.deleteSearchTooltip")}
                    aria-label={`${t("results.deleteSearchTooltip")}: ${item.query}`}
                    onClick={() => {
                      updateSaved(savedSearches.filter((s) => s.id !== item.id));
                      setAnnouncement(th ? "ลบคำค้นที่บันทึกแล้ว" : "Saved search removed");
                    }}>
                    <Trash2 className="size-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : activeTab === "scenes" ? (
        /* Scene Captions Explorer Tab */
        <div className="app-panel p-3.5 rounded-2xl border border-[var(--line)] min-h-[500px]">
          <SceneCaptionsList
            key={videoId}
            videoId={selectedVideo?.id}
            onSeekToTimestamp={onSeekToTimestamp}
            scenes={scenes}
            loading={scenesLoading}
            onRefreshScenes={refreshScenes}
            initialSelectedSceneId={targetSceneId}
          />
        </div>
      ) : (
        /* Video-RAG AI Tab */
        <div className="app-panel p-3.5 rounded-2xl border border-[var(--line)] min-h-[500px]">
          <VideoQAPanel
            key={videoId}
            videoId={selectedVideo?.id}
            onSeekToTimestamp={onSeekToTimestamp}
          />
        </div>
      )}

      </div>
    </aside>
  );
};
