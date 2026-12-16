"use client";

import React, { useState } from "react";
import {
  Search,
  ChevronDown,
  BookOpen,
  SlidersHorizontal,
  X,
  AlertTriangle,
  Loader2,
  RefreshCw,
  Play,
  ShieldCheck,
} from "lucide-react";
import { CaptionStatus } from "@/lib/types";
import { useLanguage, Language } from "@/lib/language";

interface SearchSectionProps {
  searchQuery: string;
  onSearchQueryChange: (q: string) => void;
  onSearch: (q?: string) => void;
  isSearching: boolean;
  searchProfile: "fast" | "accurate";
  onSearchProfileChange: (p: "fast" | "accurate") => void;
  searchScope?: "video" | "all";
  onSearchScopeChange?: (s: "video" | "all") => void;
  videoCount?: number;
  videoId?: string;
  searchInputRef: React.RefObject<HTMLInputElement>;
  recentQueries: string[];
  captionStatus: CaptionStatus | null;
  isCaptionRunning: boolean;
  isCaptionSubmitting: boolean;
  isCaptionCancelling: boolean;
  onRebuildCaptions: (density: number, force: boolean) => void;
  onCancelCaptions: () => void;
}

type ExampleCategory = "hallway" | "transit" | "classroom" | "vehicle" | "action";

const EXAMPLE_TABS_CONFIG: Record<Language, { id: ExampleCategory; label: string; queries: string[] }[]> = {
  th: [
    {
      id: "hallway",
      label: "โถงทางเดิน",
      queries: [
        "คนเดินวนน่าสงสัย",
        "คนก้มเก็บของ",
        "คนวิ่งในโถงทางเดิน",
        "วางกระเป๋าทิ้งไว้",
        "แอบส่องประตู",
        "คนล้มลงพื้น",
      ],
    },
    {
      id: "transit",
      label: "การสัญจร",
      queries: ["คนปั่นจักรยาน", "คนเดินริมถนน", "รถยนต์ขับผ่าน", "คนข้ามถนน"],
    },
    {
      id: "classroom",
      label: "ห้องเรียน",
      queries: ["อาจารย์ยืนหน้าห้อง", "นักเรียนนั่งในห้องเรียน", "ครูเขียนกระดาน", "นักเรียนลุกขึ้น"],
    },
    {
      id: "vehicle",
      label: "ยานพาหนะ",
      queries: ["รถยนต์วิ่งผ่าน", "รถเลี้ยวซ้าย", "มอเตอร์ไซค์ขับเร็ว", "รถจอดริมทาง"],
    },
    {
      id: "action",
      label: "ท่าทาง",
      queries: ["คนกำลังวิ่ง", "คนถือกระเป๋า", "คนยืนคุยกัน", "คนใส่หมวก"],
    },
  ],
  en: [
    {
      id: "hallway",
      label: "Hallway",
      queries: [
        "person pacing in a hallway",
        "person bending down to pick something up",
        "person running in hallway",
        "unattended backpack left on floor",
        "peering into doorway",
        "person collapsed on floor",
      ],
    },
    {
      id: "transit",
      label: "Transit",
      queries: ["cyclist riding", "pedestrian walking", "car driving by", "crossing the street"],
    },
    {
      id: "classroom",
      label: "Classroom",
      queries: ["teacher standing at the front", "students sitting at desks", "writing on whiteboard", "standing up"],
    },
    {
      id: "vehicle",
      label: "Vehicles",
      queries: ["car driving past", "car turning left", "speeding motorcycle", "car parking"],
    },
    {
      id: "action",
      label: "Actions",
      queries: ["person running", "carrying a backpack", "people talking", "person wearing hat"],
    },
  ],
};

export const SearchSection: React.FC<SearchSectionProps> = ({
  searchQuery,
  onSearchQueryChange,
  onSearch,
  isSearching,
  searchProfile,
  onSearchProfileChange,
  searchScope = "video",
  onSearchScopeChange,
  videoCount = 0,
  videoId,
  searchInputRef,
  recentQueries,
  captionStatus,
  isCaptionRunning,
  isCaptionSubmitting,
  isCaptionCancelling,
  onRebuildCaptions,
  onCancelCaptions,
}) => {
  const { language, t } = useLanguage();
  const currentExampleTabs = EXAMPLE_TABS_CONFIG[language] || EXAMPLE_TABS_CONFIG.th;
  const [activeTab, setActiveTab] = useState<ExampleCategory>("hallway");
  const [selectedDensity, setSelectedDensity] = useState<number>(8);

  const workerStatus = captionStatus?.worker?.status;
  const workerOffline = Boolean(captionStatus?.worker && workerStatus !== "healthy");
  const isInterrupted = captionStatus?.status === "interrupted";
  const isErrorOrUnavailable =
    captionStatus?.status === "error" ||
    captionStatus?.status === "unavailable" ||
    captionStatus?.status === "cancelled";

  const th = language === "th";
  const [panel, setPanel] = useState<"examples" | "settings" | null>(null);
  const id = React.useId();
  const composingRef = React.useRef(false);
  const canSearch = searchScope === "all" ? videoCount > 0 : Boolean(videoId);
  const hasQuery = Boolean(searchQuery.trim());
  const canSubmit = canSearch && !isSearching && hasQuery;
  const opener = React.useRef<HTMLButtonElement | null>(null);
  const scopeHint = searchScope === "all"
    ? (th ? "ค้นหาทั้งคลัง" : "All videos")
    : (th ? "ค้นหาในวิดีโอนี้" : "This video");
  const profileHint = searchProfile === "accurate"
    ? (th ? "Accurate ตรวจฉากละเอียดขึ้น อาจใช้เวลานานขึ้น" : "Accurate checks scenes more closely and may take longer.")
    : hasQuery
      ? (th ? "Fast เหมาะกับการค้นรอบแรก" : "Fast is best for a first pass.")
      : (th ? "ลองระบุว่าใครทำอะไร เช่น “คนวิ่ง”" : "Describe an action, like “a person running”.");
  const captionBusy = isCaptionRunning || isCaptionSubmitting || isCaptionCancelling;
  const expandedSettings = panel === "settings" && Boolean(videoId);
  const availableExamples = currentExampleTabs.find(tab => tab.id === activeTab)?.queries ?? [];
  const runSuggestion = (query: string) => {
    if (isSearching) return;
    onSearchQueryChange(query);
    setPanel(null);
    searchInputRef.current?.focus();
    if (canSearch) onSearch(query);
  };
  const segment = (active: boolean) =>
    "min-h-9 rounded-lg px-2.5 text-xs font-medium transition-colors disabled:opacity-50 " +
    (active
      ? "bg-[var(--accent-subtle)] text-[var(--accent)]"
      : "text-[var(--text-muted)] hover:bg-[var(--card-hover)] hover:text-[var(--text)]");
  const chip = "min-h-9 max-w-full rounded-lg border border-[var(--line)] px-3 py-1.5 text-left text-xs text-[var(--text)] [overflow-wrap:anywhere] hover:border-[var(--accent)] hover:bg-[var(--accent-subtle)] disabled:opacity-50";
  const disclosure = (open: boolean) =>
    "inline-flex min-h-9 items-center gap-1.5 rounded-lg px-2 text-xs font-medium hover:bg-[var(--card-hover)] " +
    (open ? "text-[var(--accent)]" : "text-[var(--text-muted)] hover:text-[var(--text)]");

  return (
    <section
      aria-label={t("search.button")}
      className="min-w-0 space-y-2.5 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-3 shadow-sm sm:p-4"
      onKeyDown={e => {
        if (e.key !== "Escape" || !panel || composingRef.current || e.nativeEvent.isComposing || e.target instanceof HTMLSelectElement) return;
        e.preventDefault();
        setPanel(null);
        opener.current?.focus();
      }}
    >
      <form
        role="search"
        onSubmit={e => {
          e.preventDefault();
          if (canSubmit && !composingRef.current) {
            setPanel(null);
            onSearch();
          }
        }}
        className="flex min-w-0 items-center gap-2"
      >
        <div className="relative min-w-0 flex-1">
          <input
            ref={searchInputRef}
            id="moment-query"
            aria-keyshortcuts="Control+K Meta+K /"
            type="text"
            enterKeyHint="search"
            autoComplete="off"
            aria-label={th ? "อธิบายฉากที่ต้องการค้นหา" : "Describe the scene to find"}
            aria-describedby={id + "-hint"}
            value={searchQuery}
            onChange={e => onSearchQueryChange(e.target.value)}
            onCompositionStart={() => { composingRef.current = true; }}
            onCompositionEnd={() => { composingRef.current = false; }}
            onKeyDown={e => {
              if (e.key === "Enter" && (composingRef.current || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229)) {
                e.preventDefault();
              }
            }}
            placeholder={th ? "เช่น คนกำลังปั่นจักรยาน" : "E.g. a person riding a bike"}
            className={"h-12 w-full min-w-0 scroll-mt-6 rounded-xl border border-[var(--line)] bg-[var(--bg)] pl-3 pr-10 text-base text-[var(--text)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)] sm:pl-10 sm:text-sm lg:scroll-mt-24 " + (searchQuery ? "sm:pr-12" : "sm:pr-16")}
          />
          <Search aria-hidden="true" className="pointer-events-none absolute left-3.5 top-4 hidden h-4 w-4 text-[var(--text-muted)] sm:block" />
          <div className="absolute inset-y-0 right-1.5 flex items-center gap-1">
            {searchQuery && (
              <button
                type="button"
                onClick={() => {
                  onSearchQueryChange("");
                  searchInputRef.current?.focus();
                }}
                className="grid h-9 w-9 place-items-center rounded-lg text-[var(--text-muted)] hover:bg-[var(--card-hover)] hover:text-[var(--text)]"
                aria-label={t("search.clearTooltip")}
                title={t("search.clearTooltip")}
              >
                <X aria-hidden="true" className="h-4 w-4" />
              </button>
            )}
            {!searchQuery && <kbd aria-hidden="true" className="mr-1 hidden rounded border border-[var(--line)] bg-[var(--panel)] px-1.5 py-1 font-mono text-[10px] text-[var(--text-muted)] sm:block">Ctrl K</kbd>}
          </div>
        </div>
        <button
          type="submit"
          disabled={!canSubmit}
          aria-label={isSearching ? t("search.searching") : t("search.button")}
          className="inline-flex h-12 shrink-0 items-center justify-center gap-2 rounded-xl bg-[var(--accent)] px-3.5 text-sm font-semibold text-[var(--accent-text)] shadow-sm transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50 sm:px-5"
        >
          {isSearching ? <Loader2 aria-hidden="true" className="h-4 w-4 motion-safe:animate-spin" /> : <Search aria-hidden="true" className="h-4 w-4" />}
          <span className="hidden sm:inline">{isSearching ? t("search.searching") : t("search.button")}</span>
        </button>
      </form>

      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1.5">
        {onSearchScopeChange && (
          <div role="group" aria-label={t("search.scope")} className="inline-flex max-w-full flex-wrap rounded-xl border border-[var(--line)] bg-[var(--bg)] p-0.5">
            {(["video", "all"] as const).map(scope => (
              <button
                key={scope}
                type="button"
                onClick={() => onSearchScopeChange(scope)}
                disabled={isSearching || (scope === "all" && !videoCount)}
                aria-pressed={searchScope === scope}
                className={segment(searchScope === scope)}
              >
                {scope === "video" ? t("search.scope.video") : <>{t("search.scope.all")} ({videoCount})</>}
              </button>
            ))}
          </div>
        )}
        <div role="group" aria-label={t("search.mode")} className="inline-flex rounded-xl border border-[var(--line)] bg-[var(--bg)] p-0.5">
          {(["fast", "accurate"] as const).map(profile => (
            <button
              key={profile}
              type="button"
              disabled={isSearching}
              onClick={() => onSearchProfileChange(profile)}
              aria-pressed={searchProfile === profile}
              className={segment(searchProfile === profile)}
            >
              {profile === "fast" ? "Fast" : "Accurate"}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-1 sm:ml-auto">
          <button type="button" aria-expanded={panel === "examples"} aria-controls={id + "-examples"}
            onClick={e => { opener.current = e.currentTarget; setPanel(panel === "examples" ? null : "examples"); }} className={disclosure(panel === "examples")}>
            <BookOpen aria-hidden="true" className="h-3.5 w-3.5" />
            {t("search.examples")}
            <ChevronDown aria-hidden="true" className={"h-3.5 w-3.5 " + (panel === "examples" ? "rotate-180" : "")} />
          </button>
          {videoId && (
            <button type="button" aria-expanded={expandedSettings} aria-controls={id + "-settings"}
              onClick={e => { opener.current = e.currentTarget; setPanel(expandedSettings ? null : "settings"); }} className={disclosure(expandedSettings)}>
              <SlidersHorizontal aria-hidden="true" className="h-3.5 w-3.5" />
              {th ? "ตั้งค่าฉาก" : "Scene settings"}
            </button>
          )}
        </div>
      </div>
      <div id={id + "-hint"} role="status" className="text-xs leading-relaxed text-[var(--text-muted)]">
        {isSearching ? t("search.searching") : !canSearch
          ? (videoCount ? (th ? "เลือกวิดีโอในคลัง หรือค้นหาทุกวิดีโอ" : "Select a video or search all videos.")
            : (th ? "นำเข้าวิดีโอก่อนเพื่อเริ่มค้นหา" : "Import a video to start searching."))
          : <>{onSearchScopeChange && <>{scopeHint} · </>}{profileHint}</>}
      </div>

      <div id={id + "-examples"} hidden={panel !== "examples"}>
        <div className="space-y-2 border-t border-[var(--line)] pt-2">
          {recentQueries.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs text-[var(--text-muted)]">{t("search.recent")}</span>
              {recentQueries.map(query => (
                <button key={query} type="button" disabled={isSearching} onClick={() => runSuggestion(query)} className={chip}>
                  <span className="line-clamp-2" title={query}>{query}</span>
                </button>
              ))}
            </div>
          )}
          <div role="group" aria-label={t("search.examples")} className="flex flex-wrap gap-1">
            {currentExampleTabs.map(tab => (
              <button key={tab.id} type="button" aria-pressed={activeTab === tab.id}
                onClick={() => setActiveTab(tab.id)} className={segment(activeTab === tab.id)}>
                {tab.label}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {availableExamples.map(query => (
              <button key={query} type="button" disabled={isSearching} onClick={() => runSuggestion(query)} className={chip}>
                {query}
              </button>
            ))}
          </div>
        </div>
      </div>
      {videoId && (
        <>
          <div hidden={!expandedSettings} id={id + "-settings"}>
            <div className="flex flex-wrap items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 text-xs">
              <span className="w-full leading-relaxed text-[var(--text-muted)]">
                {th ? "สร้างคำบรรยายฉากสำหรับวิดีโอที่เลือกเท่านั้น" : "Build scene descriptions for the selected video only."}
              </span>
              <label htmlFor={id + "-density"} className="text-[var(--text-muted)]">{t("search.density")}</label>
              <select
                id={id + "-density"}
                value={selectedDensity}
                onChange={e => setSelectedDensity(Number(e.target.value))}
                disabled={captionBusy}
                className="min-h-9 min-w-0 max-w-full rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 text-[var(--text)] disabled:opacity-50"
              >
                <option value={4}>{t("search.density.4")}</option>
                <option value={8}>{t("search.density.8")}</option>
                <option value={12}>{t("search.density.12")}</option>
                <option value={16}>{t("search.density.16")}</option>
              </select>
              <button type="button" onClick={() => onRebuildCaptions(selectedDensity, true)}
                disabled={captionBusy} title={t("search.rebuildTooltip")}
                className={"inline-flex items-center gap-1.5 " + chip}>
                <RefreshCw aria-hidden="true" className={"h-3.5 w-3.5 " + (captionBusy ? "motion-safe:animate-spin" : "")} />
                {captionBusy ? t("search.rebuilding") : t("search.rebuildCaptions")}
              </button>
              {captionStatus?.status === "ready" && (
                <span className="inline-flex items-center gap-1.5 text-[var(--text-muted)]">
                  <ShieldCheck aria-hidden="true" className="h-4 w-4" />
                  {th ? "พร้อมค้นหา " + captionStatus.completed_count + " ฉาก" : captionStatus.completed_count + " scenes ready"}
                </span>
              )}
            </div>
          </div>
          {captionBusy ? (
            <div className="flex flex-wrap items-center gap-2 rounded-xl bg-[var(--accent-subtle)] px-3 py-2 text-xs text-[var(--text)]">
              <Loader2 aria-hidden="true" className="h-4 w-4 motion-safe:animate-spin" />
              <span role="status" className="flex-1 leading-relaxed">
                {isCaptionCancelling ? t("search.cancelling") : (th ? "กำลังวิเคราะห์ฉาก" : "Analyzing scenes")}
                {!isCaptionCancelling && !!captionStatus?.expected_count && (
                  <> · {captionStatus.completed_count || 0}/{captionStatus.expected_count}</>
                )}
              </span>
              {isCaptionRunning && (
                <button type="button" onClick={onCancelCaptions} disabled={isCaptionCancelling}
                  className={chip} title={t("search.cancelTooltip")}>
                  {isCaptionCancelling ? t("search.cancelling") : t("search.cancel")}
                </button>
              )}
            </div>
          ) : (isInterrupted || isErrorOrUnavailable || workerOffline) && (
            <div className="flex flex-wrap items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-[var(--text)]">
              <AlertTriangle aria-hidden="true" className="h-4 w-4 shrink-0" />
              <span role="status" className="min-w-0 flex-1 leading-relaxed">
                {isInterrupted
                  ? (th ? "การวิเคราะห์ฉากหยุดชั่วคราว กดทำต่อหรือค้นหาแบบ Fast ได้" : "Scene analysis paused. Resume or search with Fast.")
                  : workerOffline
                    ? (th ? "ตัวช่วยวิเคราะห์ฉากออฟไลน์ ยังค้นหาแบบ Fast ได้" : "Scene analysis is offline. Fast search is still available.")
                    : captionStatus?.status === "cancelled" ? t("search.captionCancelled") : t("search.captionWarning")}
              </span>
              {isInterrupted && (
                <button type="button" onClick={() => onRebuildCaptions(selectedDensity, false)} className={"inline-flex items-center gap-1 " + chip}>
                  <Play aria-hidden="true" className="h-3.5 w-3.5" />
                  {th ? "ทำต่อ" : "Resume"}
                </button>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
};
