"use client";

import React, { useState } from "react";
import {
  Search,
  Sparkles,
  X,
  AlertTriangle,
  Loader2,
  RefreshCw,
  Play,
  ShieldCheck,
  WifiOff,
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
      label: "โถงทางเดิน / ผิดปกติ",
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
      label: "Hallway / Anomalies",
      queries: [
        "person loitering pacing",
        "person bending down picking up",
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
      queries: ["instructor standing front", "students sitting at desks", "writing on whiteboard", "standing up"],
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

  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-4 shadow-sm transition-colors">
      {/* 1. Main Search Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          onSearch();
        }}
        className="flex items-center gap-2.5"
      >
        <div className="relative flex-1">
          <input
            ref={searchInputRef}
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchQueryChange(e.target.value)}
            placeholder={t("search.placeholder")}
            className="w-full rounded-xl border border-[var(--line)] bg-[var(--bg)] py-3 pl-10 pr-24 text-sm text-[var(--text)] placeholder-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none focus:ring-1 focus:ring-[var(--accent)]"
          />
          <Search className="absolute left-3.5 top-3.5 h-4 w-4 text-[var(--text-muted)]" />

          {/* Quick Clear and Ctrl K indicator */}
          <div className="absolute right-3 top-2.5 flex items-center gap-1.5">
            {searchQuery && (
              <button
                type="button"
                onClick={() => onSearchQueryChange("")}
                className="p-1 text-[var(--text-muted)] hover:text-[var(--text)]"
                title={t("search.clearTooltip")}
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
            <kbd className="hidden rounded border border-[var(--line-strong)] bg-[var(--panel)] px-2 py-0.5 font-mono text-[10px] text-[var(--text-muted)] sm:inline-block">
              Ctrl K
            </kbd>
          </div>
        </div>

        {/* Search Submit Button */}
        <button
          type="submit"
          disabled={isSearching || (searchScope === "all" ? videoCount === 0 : !videoId)}
          className="inline-flex flex-shrink-0 items-center gap-2 rounded-xl bg-[var(--accent)] px-5 py-3 text-xs font-semibold text-[var(--accent-text)] shadow-sm transition-opacity hover:opacity-95 disabled:opacity-50 cursor-pointer"
        >
          {isSearching ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>{t("search.searching")}</span>
            </>
          ) : (
            <>
              <Sparkles className="h-4 w-4 fill-current/20" />
              <span>{t("search.button")}</span>
            </>
          )}
        </button>
      </form>

      {/* 2. Controls Row: Search Scope, Search Profile, Frame Density, Rebuild/Resume, Worker Status */}
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {/* Scope Selector */}
          {onSearchScopeChange && (
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] text-[var(--text-muted)]">{t("search.scope")}</span>
              <div className="flex items-center rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
                <button
                  type="button"
                  onClick={() => onSearchScopeChange("video")}
                  className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                    searchScope === "video"
                      ? "bg-[var(--panel)] font-semibold text-[var(--text)] shadow-sm"
                      : "text-[var(--text-muted)] hover:text-[var(--text)]"
                  }`}
                >
                  {t("search.scope.video")}
                </button>
                <button
                  type="button"
                  onClick={() => onSearchScopeChange("all")}
                  disabled={videoCount === 0}
                  className={`rounded-md px-2.5 py-1 text-xs transition-colors disabled:opacity-50 ${
                    searchScope === "all"
                      ? "bg-[var(--panel)] font-semibold text-[var(--text)] shadow-sm"
                      : "text-[var(--text-muted)] hover:text-[var(--text)]"
                  }`}
                >
                  {t("search.scope.all")} ({videoCount})
                </button>
              </div>
            </div>
          )}

          {/* Mode Selector */}
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-[var(--text-muted)]">{t("search.mode")}</span>
            <div className="flex items-center rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
              <button
                type="button"
                onClick={() => onSearchProfileChange("fast")}
                className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                  searchProfile === "fast"
                    ? "bg-[var(--panel)] font-semibold text-[var(--text)] shadow-sm"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                Fast
              </button>
              <button
                type="button"
                onClick={() => onSearchProfileChange("accurate")}
                className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                  searchProfile === "accurate"
                    ? "bg-[var(--panel)] font-semibold text-[var(--text)] shadow-sm"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                Accurate
              </button>
            </div>
          </div>

          {/* Frame Density Selector & Rebuild/Resume Buttons */}
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[11px] text-[var(--text-muted)]">{t("search.density")}</span>
            <select
              value={selectedDensity}
              onChange={(e) => setSelectedDensity(Number(e.target.value))}
              disabled={isCaptionRunning || isCaptionSubmitting}
              className="rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2.5 py-1 text-xs text-[var(--text)] focus:border-[var(--accent)] focus:outline-none disabled:opacity-50"
            >
              <option value={4}>{t("search.density.4")}</option>
              <option value={8}>{t("search.density.8")}</option>
              <option value={12}>{t("search.density.12")}</option>
              <option value={16}>{t("search.density.16")}</option>
            </select>

            {isInterrupted && (
              <button
                type="button"
                onClick={() => onRebuildCaptions(selectedDensity, false)}
                disabled={isCaptionSubmitting || !videoId}
                className="inline-flex items-center gap-1 px-3 py-1 rounded-lg border border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300 hover:bg-amber-500/25 text-xs font-semibold transition-all disabled:opacity-50 cursor-pointer"
              >
                <Play className="w-3 h-3" />
                <span>{language === "th" ? "ทำต่อ" : "Resume"}</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => onRebuildCaptions(selectedDensity, true)}
              disabled={isCaptionRunning || isCaptionSubmitting || !videoId}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-[var(--accent)] text-white hover:opacity-95 text-xs font-semibold shadow-sm transition-all disabled:opacity-50 cursor-pointer"
              title={t("search.rebuildTooltip")}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isCaptionSubmitting || isCaptionRunning ? "animate-spin" : ""}`} />
              <span>{isCaptionSubmitting || isCaptionRunning ? t("search.rebuilding") : t("search.rebuildCaptions")}</span>
            </button>

            {isCaptionRunning && (
              <button
                type="button"
                onClick={onCancelCaptions}
                disabled={isCaptionCancelling}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-600/40 bg-rose-500/10 px-2.5 py-1 text-xs font-semibold text-rose-500 hover:bg-rose-500/20 transition-all disabled:opacity-50 cursor-pointer"
                title={t("search.cancelTooltip")}
              >
                <span>{isCaptionCancelling ? t("search.cancelling") : t("search.cancel")}</span>
              </button>
            )}
          </div>
        </div>

        {/* Right Side: Live Worker / Phase 2 Status Pill */}
        {(videoId || searchScope === "all") && (
          <div
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium ${
              workerOffline
                ? "border-rose-500/40 bg-rose-500/10 text-rose-600 dark:text-rose-300"
                : captionStatus?.status === "ready"
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                : "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)]"
            }`}
          >
            {searchScope === "all" ? (
              <span>
                {language === "th"
                  ? `ค้นหาข้ามวิดีโอ (${videoCount} คลิป)`
                  : `All Videos Scope (${videoCount})`}
              </span>
            ) : workerOffline ? (
              <>
                <WifiOff className="h-3.5 w-3.5" />
                <span>{language === "th" ? "Worker :8011 ออฟไลน์" : "Worker :8011 Offline"}</span>
              </>
            ) : captionStatus?.status === "ready" ? (
              <>
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>
                  {language === "th"
                    ? `วิเคราะห์ครบ ${captionStatus.completed_count} ฉาก`
                    : `${captionStatus.completed_count} scenes ready`}
                </span>
              </>
            ) : (
              <span>
                {language === "th" ? "โหมดค้นหาวิดีโอที่เลือก" : "Selected Video Scope"}
              </span>
            )}
          </div>
        )}
      </div>

      {/* 3. Caption / Triage Status Banner */}
      {isInterrupted && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-800 dark:text-amber-300">
          <AlertTriangle className="h-3.5 w-3.5 flex-shrink-0" />
          <span>
            {language === "th"
              ? `การสร้าง Caption/คัดกรองหยุดกลางคัน (${captionStatus?.completed_count || 0}/${captionStatus?.expected_count || 0} ฉาก) — กด "ทำต่อ" หรือใช้ Fast Search ได้ทันที`
              : `Background triage/captions interrupted (${captionStatus?.completed_count || 0}/${captionStatus?.expected_count || 0} scenes) — click Resume or use Fast Search.`}
          </span>
        </div>
      )}

      {isErrorOrUnavailable && !isInterrupted && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-600/30 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-700 dark:text-amber-300">
          <AlertTriangle className="h-3.5 w-3.5 flex-shrink-0" />
          <span>
            {captionStatus?.status === "cancelled"
              ? t("search.captionCancelled")
              : t("search.captionWarning")}
          </span>
        </div>
      )}

      {isCaptionRunning && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--accent)]/30 bg-[var(--accent-subtle)] px-3 py-1.5 text-xs text-[var(--accent)]">
          <Loader2 className="h-3.5 w-3.5 animate-spin flex-shrink-0" />
          <span>
            {language === "th" ? "กำลังคัดกรองสิ่งผิดปกติและสร้าง Caption" : "Running Triage & Captions"}:{" "}
            {language === "th" ? "ฉากที่" : "Scene"} {captionStatus?.completed_count || 0}/{captionStatus?.expected_count || 1} ({captionStatus?.progress_percent || 0}%)
          </span>
        </div>
      )}

      {/* 4. Example Query Categories & Chips */}
      <div className="space-y-2 border-t border-[var(--line)] pt-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[var(--text-muted)]">{t("search.examples")}</span>
          <div className="flex items-center rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5 overflow-x-auto">
            {currentExampleTabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`rounded-md px-2.5 py-0.5 text-xs whitespace-nowrap transition-colors ${
                  activeTab === tab.id
                    ? "bg-[var(--panel)] font-semibold text-[var(--text)] shadow-sm"
                    : "text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {/* Chips for Active Category */}
        <div className="flex flex-wrap items-center gap-1.5">
          {currentExampleTabs
            .find((tItem) => tItem.id === activeTab)
            ?.queries.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => {
                  onSearchQueryChange(q);
                  onSearch(q);
                }}
                className="rounded-lg border border-[var(--line)] bg-[var(--card-bg)] px-2.5 py-1 text-xs text-[var(--text)] transition-colors hover:border-[var(--line-strong)] hover:bg-[var(--card-hover)] cursor-pointer"
              >
                {q}
              </button>
            ))}
        </div>
      </div>

      {/* 5. Recent Search History Chips (only shown when user has actual searches) */}
      {recentQueries.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pt-1 text-xs">
          <span className="text-[11px] text-[var(--text-muted)]">{t("search.recent")}</span>
          {recentQueries.map((item) => (
            <button
              key={item}
              type="button"
              onClick={() => {
                onSearchQueryChange(item);
                onSearch(item);
              }}
              className="rounded-md border border-[var(--line)] bg-[var(--tag-bg)] px-2 py-0.5 text-[11px] font-mono text-[var(--text-muted)] transition-colors hover:border-[var(--line-strong)] hover:text-[var(--text)] cursor-pointer"
            >
              {item}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};
