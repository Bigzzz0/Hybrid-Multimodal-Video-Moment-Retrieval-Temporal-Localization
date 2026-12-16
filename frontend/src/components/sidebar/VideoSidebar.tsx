"use client";

import React, { useState, useMemo, useRef, useId, useEffect } from "react";
import { Plus, Search, Folder, Video, Trash2, ChevronDown, CheckCircle2 } from "lucide-react";
import type { VideoMetadata } from "@/lib/types";
import { videoDetails } from "@/components/library/videoDetails";
import { useLanguage } from "@/lib/language";

interface VideoSidebarProps {
  videos: VideoMetadata[];
  selectedVideo: VideoMetadata | null;
  onSelectVideo: (video: VideoMetadata) => void;
  onOpenUpload: () => void;
  onRequestDelete: (video: VideoMetadata) => void;
}

type CategoryType = "all" | "gate" | "street" | "parking" | "classroom";

const CATEGORIES: { id: CategoryType; label: string; keywords: string[] }[] = [
  { id: "all", label: "ทั้งหมด", keywords: [] },
  { id: "gate", label: "ประตู / ทางเข้า", keywords: ["ประตู", "ทางเข้า", "gate", "door", "entrance", "cửa"] },
  { id: "street", label: "ถนน / ทางแยก", keywords: ["ถนน", "ทางแยก", "street", "road", "intersection", "traffic", "cctv", "ฝ่าน้ำท่วม"] },
  { id: "parking", label: "ลานจอดรถ", keywords: ["ลานจอด", "จอดรถ", "parking", "garage"] },
  { id: "classroom", label: "ห้องเรียน", keywords: ["ห้องเรียน", "ห้อง", "classroom", "class", "people-detection", "room", "hub"] },
];

const READY_PHASES = new Set(["phase1_ready", "phase2_ready", "phase2_complete", "phase3_complete", "caption_ready", "complete", "ready", "indexed"]);

function getStatus(phase: string) {
  if (READY_PHASES.has(phase)) return "ready";
  if (["processing", "pending", "indexing"].includes(phase)) return "processing";
  if (["error", "failed"].includes(phase)) return "error";
  return "unknown";
}

export const VideoSidebar: React.FC<VideoSidebarProps> = ({
  videos,
  selectedVideo,
  onSelectVideo,
  onOpenUpload,
  onRequestDelete,
}) => {
  const [filterQuery, setFilterQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<CategoryType>("all");
  const { language, t } = useLanguage();
  const th = language === "th";
  const [expanded, setExpanded] = useState(false);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const filterRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const activeRef = useRef<HTMLButtonElement>(null);
  const panelId = useId();
  const filterActive = !!filterQuery || selectedCategory !== "all";

  const chooseVideo = (video: VideoMetadata) => {
    if (video.id !== selectedVideo?.id) onSelectVideo(video);
    if (toggleRef.current?.getClientRects().length) {
      setExpanded(false);
      toggleRef.current.focus();
    }
  };

  const clearFilters = () => {
    setFilterQuery("");
    setSelectedCategory("all");
    filterRef.current?.focus({ preventScroll: true });
  };

  useEffect(() => {
    if (videos.length === 0) {
      setFilterQuery("");
      setSelectedCategory("all");
    }
  }, [videos.length]);

  // Count only files matching the text query so the category menu predicts
  // how many videos each option would actually show.
  const { filteredVideos, categoryCounts, nameCounts } = useMemo(() => {
    const query = filterQuery.trim().toLowerCase();
    const categoryCounts: Record<CategoryType, number> = {
      all: 0, gate: 0, street: 0, parking: 0, classroom: 0,
    };
    const nameCounts = new Map<string, number>();
    const filteredVideos = videos.filter((video) => {
      const name = (video.filename || "").toLowerCase();
      if (!name.includes(query)) return false;
      nameCounts.set(name, (nameCounts.get(name) || 0) + 1);
      let matches = false;
      for (const { id, keywords } of CATEGORIES) {
        if (id !== "all" && !keywords.some((keyword) => name.includes(keyword))) continue;
        categoryCounts[id] += 1;
        if (id === selectedCategory) matches = true;
      }
      return matches;
    });
    return { filteredVideos, categoryCounts, nameCounts };
  }, [videos, filterQuery, selectedCategory]);

  const indexedCount = filteredVideos.filter((v) => getStatus(v.ingestion_phase) === "ready").length;
  const processingCount = filteredVideos.filter((v) => getStatus(v.ingestion_phase) === "processing").length;
  const selectionHidden = filterActive && selectedVideo && !filteredVideos.some((v) => v.id === selectedVideo.id);

  useEffect(() => {
    if (filterActive && listRef.current) listRef.current.scrollTop = 0;
  }, [filterActive, filterQuery, selectedCategory]);

  useEffect(() => {
    // Reveal a selection made elsewhere without scrolling the entire page.
    const list = listRef.current;
    const active = activeRef.current;
    if (!list || !active) return;
    const bounds = list.getBoundingClientRect();
    const row = active.getBoundingClientRect();
    if (row.top < bounds.top) list.scrollTop -= bounds.top - row.top + 4;
    else if (row.bottom > bounds.bottom) list.scrollTop += row.bottom - bounds.bottom + 4;
  }, [selectedVideo?.id, expanded, filterActive]);

  return (
    <aside aria-label={t("sidebar.title")} className="w-full min-w-0 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-3 text-[var(--text)] shadow-sm xl:w-[280px] xl:shrink-0">
      <div className="flex items-center justify-between gap-2">
        <h2 className="hidden items-center gap-2 text-sm font-bold xl:flex">
          {t("sidebar.title")}
          <span className="font-mono text-xs font-medium text-[var(--text-muted)]">{videos.length}</span>
        </h2>
        <button
          ref={toggleRef}
          type="button"
          aria-expanded={expanded}
          aria-controls={panelId}
          onClick={() => setExpanded(!expanded)}
          className="flex min-h-11 min-w-0 flex-1 items-center gap-2 rounded-lg text-left xl:hidden"
        >
          <ChevronDown aria-hidden="true" className={`h-4 w-4 shrink-0 transition-transform ${expanded ? "rotate-180" : ""}`} />
          <span className="min-w-0">
            <span className="block text-sm font-semibold">{t("sidebar.title")} ({videos.length})</span>
            {selectedVideo && <span className="block truncate text-xs text-[var(--text-muted)]">{selectedVideo.filename}</span>}
          </span>
        </button>
        <button
          type="button"
          onClick={onOpenUpload}
          className="inline-flex min-h-11 shrink-0 items-center justify-center gap-1 rounded-lg bg-[var(--accent)] px-3 text-xs font-semibold text-[var(--accent-text)] hover:bg-[var(--accent-hover)] xl:min-h-9 xl:px-2.5"
        >
          <Plus aria-hidden="true" className="h-4 w-4" />
          {t("sidebar.import")}
        </button>
      </div>

      <div id={panelId} className={`${expanded ? "flex" : "hidden"} mt-3 min-w-0 flex-col gap-3 xl:flex`}>
        {videos.length === 0 ? (
          <p className="rounded-xl border border-dashed border-[var(--line-strong)] p-4 text-center text-sm leading-relaxed text-[var(--text-muted)]">
            {th ? "นำเข้าวิดีโอแรกเพื่อเริ่มค้นหาช่วงเวลา" : "Import your first video to start finding moments."}
          </p>
        ) : (
          <>
            <div className="relative">
              <input
                ref={filterRef}
                id="sidebar-filter-input"
                type="search"
                aria-label={th ? "กรองตามชื่อไฟล์" : "Filter by filename"}
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
                onKeyDown={(event) => {
                  if (event.key !== "Escape" || event.nativeEvent.isComposing || !filterActive) return;
                  event.preventDefault();
                  event.stopPropagation();
                  clearFilters();
                }}
                placeholder={t("sidebar.searchPlaceholder")}
                className="min-h-11 w-full rounded-lg border border-[var(--line-strong)] bg-[var(--bg)] pl-9 pr-2.5 text-base placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] xl:min-h-10 xl:text-sm"
              />
              <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            </div>
            <div className="flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--panel-elevated)] px-2.5">
              <Folder aria-hidden="true" className="h-4 w-4 shrink-0 text-[var(--text-muted)]" />
              <select
                value={selectedCategory}
                aria-label={th ? "หมวดหมู่จากชื่อไฟล์" : "Category based on filename"}
                onChange={(e) => setSelectedCategory(e.target.value as CategoryType)}
                className="min-h-11 w-full min-w-0 bg-[var(--panel-elevated)] text-base font-medium xl:min-h-10 xl:text-sm"
              >
                {CATEGORIES.map((cat) => (
                  <option key={cat.id} value={cat.id}>
                    {t(`sidebar.cat.${cat.id}`, cat.label)} ({categoryCounts[cat.id]})
                  </option>
                ))}
              </select>
            </div>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--text-muted)]">
              <span>{th ? "ค้นหาได้" : "Indexed"} {indexedCount}</span>
              {processingCount > 0 && <span>{t("sidebar.processing")} {processingCount}</span>}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-1 border-t border-[var(--line)] pt-2 text-xs">
              <span role="status" className="font-medium">
                {t("sidebar.videos")} ({filteredVideos.length}{filterActive ? ` / ${videos.length}` : ""})
              </span>
              {filterActive && (
                <button
                  type="button"
                  className="min-h-9 rounded-lg px-1.5 font-medium text-[var(--accent)] hover:underline"
                  onClick={clearFilters}
                >
                  {th ? "ล้างตัวกรอง" : "Clear filters"}
                </button>
              )}
            </div>

            {selectionHidden && (
              <p className="rounded-lg bg-[var(--accent-subtle)] px-3 py-2 text-xs leading-relaxed">
                {th ? "วิดีโอที่เลือกอยู่นอกตัวกรอง" : "Selected video is outside these filters"}
                <bdi className="block truncate font-semibold" title={selectedVideo.filename}>{selectedVideo.filename}</bdi>
              </p>
            )}

            <div ref={listRef} className="max-h-[42dvh] space-y-1.5 overflow-y-auto overscroll-contain p-1 xl:max-h-[max(16rem,calc(100dvh-22rem))]">
              {filteredVideos.length === 0 && (
                <p className="rounded-xl border border-dashed border-[var(--line)] p-4 text-center text-sm text-[var(--text-muted)]">{t("sidebar.noVideos")}</p>
              )}
              {filteredVideos.map((vid) => {
                const isSelected = selectedVideo?.id === vid.id;
                const status = getStatus(vid.ingestion_phase);
                const metadata = videoDetails(vid);
                const duplicate = (nameCounts.get((vid.filename || "").toLowerCase()) || 0) > 1;
                const label = duplicate ? `${vid.filename} · ID: ${vid.id}` : vid.filename;
                return (
                  <div
                    key={vid.id}
                    className={`flex items-center rounded-xl border transition-colors ${isSelected
                      ? "border-[var(--accent)] bg-[var(--accent-subtle)]"
                      : "border-[var(--line)] bg-[var(--card-bg)] hover:bg-[var(--card-hover)]"}`}
                  >
                    <button
                      type="button"
                      ref={isSelected ? activeRef : undefined}
                      aria-current={isSelected ? "true" : undefined}
                      onClick={() => chooseVideo(vid)}
                      title={label}
                      className="flex min-w-0 flex-1 items-start gap-2 rounded-lg py-2.5 pl-2.5 text-left"
                    >
                      {isSelected
                        ? <CheckCircle2 aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
                        : <Video aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-muted)]" />}
                      <span className="min-w-0 flex-1">
                        <span className={`block truncate text-sm font-semibold ${isSelected ? "text-[var(--accent)]" : ""}`}>{vid.filename}</span>
                        {duplicate && <span className="block truncate font-mono text-[11px] text-[var(--text-muted)]">ID: {vid.id}</span>}
                        {metadata && <span className="block text-pretty text-[11px] tabular-nums leading-5 text-[var(--text-muted)] [overflow-wrap:anywhere]">{metadata}</span>}
                        <span className="flex items-center gap-1.5 text-xs text-[var(--text-muted)]">
                          <span aria-hidden="true" className={`h-1.5 w-1.5 shrink-0 rounded-full ${status === "ready" ? "bg-[var(--success)]" : status === "processing" ? "bg-[var(--warning)]" : status === "error" ? "bg-[var(--danger)]" : "bg-[var(--text-muted)]"}`} />
                          {status === "ready" ? (th ? "ค้นหาได้" : t("sidebar.indexed"))
                            : status === "processing" ? t("sidebar.processing")
                            : status === "error" ? (th ? "ประมวลผลไม่สำเร็จ" : "Processing failed")
                            : (th ? "ไม่ทราบสถานะ" : "Status unknown")}
                        </span>
                      </span>
                    </button>
                    <button
                      type="button"
                      aria-haspopup="dialog"
                      onClick={(event) => {
                        // Safari doesn’t focus buttons on pointer clicks by default.
                        event.currentTarget.focus({ preventScroll: true });
                        onRequestDelete(vid);
                      }}
                      className="mx-0.5 grid h-11 w-11 shrink-0 place-items-center rounded-lg text-[var(--text-muted)] transition-colors hover:bg-rose-500/10 hover:text-[var(--danger)] xl:h-9 xl:w-9"
                      aria-label={`${t("sidebar.delete")} ${label}`}
                      title={`${t("sidebar.delete")} ${label}`}
                    >
                      <Trash2 aria-hidden="true" className="h-4 w-4" />
                    </button>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
