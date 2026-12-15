"use client";

import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  XCircle,
  HelpCircle,
  Loader2,
  ShieldCheck,
  Filter,
} from "lucide-react";
import type {
  AlertReviewEntry,
  AlertScope,
  TriageAlertItem,
  VideoKeyframeItem,
} from "@/lib/types";
import { apiClient } from "@/lib/api";
import {
  alertKey,
  FILTERABLE_ANOMALY_TAGS,
  findNearestKeyframeUrl,
  getAlertFocusInterval,
  getHallwayTagMeta,
} from "@/lib/hallwayLabels";
import { useLanguage } from "@/lib/language";

interface AnomalyAlertsSidebarProps {
  alerts: TriageAlertItem[];
  totalTriaged: number;
  riskThreshold: number;
  scope?: AlertScope;
  activeVideoId?: string | null;
  selectedAlertKey: string | null;
  keyframes: VideoKeyframeItem[];
  reviews: Record<string, AlertReviewEntry>;
  isLoading: boolean;
  isScanning: boolean;
  onlyHighRisk: boolean;
  onToggleOnlyHighRisk: (val: boolean) => void;
  confirmedOnly: boolean;
  onToggleConfirmedOnly: (val: boolean) => void;
  showRefuted: boolean;
  onToggleShowRefuted: (val: boolean) => void;
  pendingOnly: boolean;
  onTogglePendingOnly: (val: boolean) => void;
  activeTag: string;
  onSelectTag: (tag: string) => void;
  tagCounts: Record<string, number>;
  onSelectAlert: (alert: TriageAlertItem) => void;
}

function formatClock(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(safe / 60);
  const s = Math.floor(safe % 60);
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
}

export const AnomalyAlertsSidebar: React.FC<AnomalyAlertsSidebarProps> = ({
  alerts,
  totalTriaged,
  riskThreshold,
  scope = "video",
  activeVideoId = null,
  selectedAlertKey,
  keyframes,
  reviews,
  isLoading,
  isScanning,
  onlyHighRisk,
  onToggleOnlyHighRisk,
  confirmedOnly,
  onToggleConfirmedOnly,
  showRefuted,
  onToggleShowRefuted,
  pendingOnly,
  onTogglePendingOnly,
  activeTag,
  onSelectTag,
  tagCounts,
  onSelectAlert,
}) => {
  const { language } = useLanguage();
  const isTh = language === "th";

  const availableTags = FILTERABLE_ANOMALY_TAGS.filter(
    (tag) => (tagCounts[tag] || 0) > 0 || activeTag === tag
  );

  return (
    <aside className="w-full lg:w-[340px] xl:w-[380px] flex-shrink-0 flex flex-col gap-3">
      {/* Filter Controls Card */}
      <div className="app-panel rounded-2xl border border-[var(--line)] p-3.5 space-y-3 shadow-sm">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-[var(--text)]">
            <Filter className="w-3.5 h-3.5 text-[var(--accent)]" />
            <span>{isTh ? `รายการแจ้งเตือน (${alerts.length})` : `Alert Queue (${alerts.length})`}</span>
          </div>
          <span className="text-[10px] font-mono text-[var(--text-muted)]">
            {isTh ? `เกณฑ์ ≥ ${(riskThreshold * 100).toFixed(0)}%` : `Threshold ≥ ${(riskThreshold * 100).toFixed(0)}%`}
          </span>
        </div>

        {/* Toggle Pills */}
        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => onToggleOnlyHighRisk(!onlyHighRisk)}
            aria-pressed={onlyHighRisk}
            className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer ${
              onlyHighRisk
                ? "border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300 font-semibold"
                : "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            {isTh
              ? `เฉพาะเสี่ยงสูง (≥ ${Math.round(riskThreshold * 100)}%)`
              : `High Risk Only (≥ ${Math.round(riskThreshold * 100)}%)`}
          </button>

          <button
            type="button"
            onClick={() => onToggleConfirmedOnly(!confirmedOnly)}
            aria-pressed={confirmedOnly}
            className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer ${
              confirmedOnly
                ? "border-rose-500/50 bg-rose-500/15 text-rose-700 dark:text-rose-300 font-semibold"
                : "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            {isTh ? "เฉพาะที่ VLM ยืนยัน" : "VLM Confirmed Only"}
          </button>

          <button
            type="button"
            onClick={() => onToggleShowRefuted(!showRefuted)}
            aria-pressed={showRefuted}
            className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer ${
              showRefuted
                ? "border-[var(--accent)] bg-[var(--accent-subtle)] text-[var(--accent)] font-semibold"
                : "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            {isTh ? "แสดงเคสที่ VLM ปฏิเสธ" : "Show VLM Refuted"}
          </button>

          <button
            type="button"
            onClick={() => onTogglePendingOnly(!pendingOnly)}
            aria-pressed={pendingOnly}
            className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer ${
              pendingOnly
                ? "border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300 font-semibold"
                : "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            {isTh ? "ยังไม่ตรวจ" : "Pending Only"}
          </button>
        </div>

        {/* Action Tag Filter Chips */}
        {availableTags.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1 border-t border-[var(--line)]">
            <button
              type="button"
              onClick={() => onSelectTag("all")}
              className={`px-2 py-0.5 rounded-md text-[11px] border transition-colors cursor-pointer ${
                activeTag === "all"
                  ? "border-[var(--accent)] bg-[var(--accent)] text-white font-semibold"
                  : "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
            >
              {isTh ? "ทุกพฤติกรรม" : "All Tags"}
            </button>
            {availableTags.map((tag) => {
              const meta = getHallwayTagMeta(tag);
              const isSelected = activeTag === tag;
              return (
                <button
                  key={tag}
                  type="button"
                  onClick={() => onSelectTag(isSelected ? "all" : tag)}
                  className={`px-2 py-0.5 rounded-md text-[11px] border transition-colors cursor-pointer ${
                    isSelected
                      ? "border-[var(--accent)] bg-[var(--accent)] text-white font-semibold"
                      : "border-[var(--line)] bg-[var(--bg)] text-[var(--text)] hover:border-[var(--line-strong)]"
                  }`}
                >
                  {isTh ? meta.labelTh : meta.labelEn}{" "}
                  <span className="opacity-70 font-mono">({tagCounts[tag] || 0})</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Scrollable Alert Queue */}
      <div className="flex flex-col gap-2.5 max-h-[680px] overflow-y-auto pr-1">
        {isLoading ? (
          <div className="app-panel rounded-2xl border border-[var(--line)] p-8 text-center text-xs text-[var(--text-muted)] space-y-2">
            <Loader2 className="w-6 h-6 animate-spin mx-auto text-[var(--accent)]" />
            <p>{isTh ? "กำลังโหลดผลคัดกรองสิ่งผิดปกติ..." : "Loading anomaly triage alerts..."}</p>
          </div>
        ) : totalTriaged === 0 ? (
          <div className="app-panel rounded-2xl border border-[var(--line)] p-6 text-center text-xs text-[var(--text-muted)] space-y-2">
            {isScanning ? (
              <>
                <Loader2 className="w-7 h-7 animate-spin mx-auto text-[var(--accent)]" />
                <p className="font-semibold text-[var(--text)]">
                  {isTh ? "กำลังวิเคราะห์ฉากด้วย d1-3B & Qwen3-VL-8B" : "Scanning with d1-3B & Qwen3-VL-8B"}
                </p>
                <p>
                  {isTh
                    ? "รายการแจ้งเตือนจะแสดงอัตโนมัติทันทีที่วิเคราะห์เสร็จ"
                    : "Detected alerts will appear automatically as soon as triage completes."}
                </p>
              </>
            ) : (
              <>
                <AlertTriangle className="w-7 h-7 mx-auto text-amber-500 opacity-75" />
                <p className="font-semibold text-[var(--text)]">
                  {isTh ? "ยังไม่มีผลคัดกรองสิ่งผิดปกติสำหรับวิดีโอนี้" : "No anomaly triage data yet"}
                </p>
                <p>
                  {isTh
                    ? 'กดปุ่ม "สแกนหาสิ่งผิดปกติ" ด้านบนเพื่อเริ่มวิเคราะห์ด้วย d1-3B + Qwen3-VL-8B'
                    : 'Click "Scan for Anomalies" above to run d1-3B + Qwen3-VL-8B screening.'}
                </p>
              </>
            )}
          </div>
        ) : alerts.length === 0 ? (
          <div className="app-panel rounded-2xl border border-[var(--line)] p-6 text-center text-xs text-[var(--text-muted)] space-y-2">
            <ShieldCheck className="w-8 h-8 mx-auto text-emerald-500 opacity-80" />
            <p className="font-semibold text-[var(--text)]">
              {isTh ? "ไม่พบรายการตามตัวกรองที่เลือก" : "No alerts match current filters"}
            </p>
            <p>
              {isTh
                ? "ลองปิดตัวกรอง 'เฉพาะเสี่ยงสูง' หรือเปิด 'แสดงเคสที่ VLM ปฏิเสธ' เพื่อดูฉากทั้งหมด"
                : 'Disable "High Risk Only" or enable "Show VLM Refuted" to inspect all triaged scenes.'}
            </p>
          </div>
        ) : (
          alerts.map((alert) => {
            const key = alertKey(alert, activeVideoId);
            const isSelected = key === selectedAlertKey;
            const [focusStart, focusEnd] = getAlertFocusInterval(alert);
            const focusMid = (focusStart + focusEnd) / 2;
            const isSameCamera = !alert.video_id || alert.video_id === activeVideoId;
            const rawThumb = isSameCamera
              ? findNearestKeyframeUrl(keyframes, focusMid) || alert.thumbnail_url || null
              : alert.thumbnail_url || null;
            const thumbSrc = rawThumb
              ? rawThumb.startsWith("/api/v1/")
                ? apiClient.getDownloadUrl(rawThumb)
                : apiClient.getFramePreviewUrl(rawThumb)
              : null;

            const riskPct = Math.round((alert.fused_risk_score ?? alert.d1_risk_score ?? 0) * 100);
            const isHigh = (alert.fused_risk_score ?? alert.d1_risk_score ?? 0) >= riskThreshold;
            const displayTags =
              alert.action_tags && alert.action_tags.length > 0
                ? alert.action_tags
                : [alert.behavior_label];
            const review = reviews[key] || alert.review || undefined;

            return (
              <button
                key={key}
                type="button"
                onClick={() => onSelectAlert(alert)}
                className={`w-full text-left app-panel rounded-2xl border p-3 transition-all cursor-pointer flex flex-col gap-2 ${
                  isSelected
                    ? "border-[var(--accent)] ring-1 ring-[var(--accent)]/50 shadow-md"
                    : "border-[var(--line)] hover:border-[var(--accent)]/60 hover:shadow-sm"
                }`}
              >
                {scope === "all" && alert.video_filename && (
                  <div className="flex items-center justify-between gap-2 text-[10px] text-[var(--text-muted)]">
                    <span className="truncate font-mono font-semibold text-[var(--accent)]">
                      {alert.video_filename}
                    </span>
                  </div>
                )}
                <div className="flex items-start gap-2.5">
                  {/* Nearest Keyframe Thumbnail */}
                  <div className="relative w-24 h-16 rounded-xl overflow-hidden bg-black/85 flex-shrink-0 border border-[var(--line)]">
                    {thumbSrc ? (
                      <img
                        src={thumbSrc}
                        alt={`Scene ${formatClock(focusStart)}`}
                        className="w-full h-full object-cover"
                      />
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-[10px] font-mono text-gray-400">
                        {formatClock(focusStart)}
                      </div>
                    )}
                    <span className="absolute bottom-1 right-1 px-1 py-0.5 rounded bg-black/80 text-[9px] font-mono font-bold text-white">
                      {formatClock(focusStart)}
                    </span>
                  </div>

                  {/* Metadata */}
                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <div className="min-w-0 flex items-baseline gap-1.5 flex-wrap">
                        <span className="font-mono text-xs font-bold text-[var(--text)]">
                          {formatClock(focusStart)} – {formatClock(focusEnd)}
                        </span>
                        {(focusStart - alert.t_start > 1.0 || alert.t_end - focusEnd > 1.0) && (
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            ({isTh ? "ฉาก" : "Scene"} {formatClock(alert.t_start)}–{formatClock(alert.t_end)})
                          </span>
                        )}
                      </div>
                      <span
                        className={`font-mono text-xs font-bold px-1.5 py-0.5 rounded-md ${
                          alert.vlm_status === "refuted"
                            ? "bg-slate-500/15 text-[var(--text-muted)]"
                            : alert.vlm_status === "needs_review"
                            ? "bg-amber-500/20 text-amber-700 dark:text-amber-300"
                            : isHigh
                            ? "bg-rose-500/15 text-rose-600 dark:text-rose-300"
                            : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        }`}
                      >
                        {riskPct}%
                      </span>
                    </div>

                    {/* VLM Status + Review Status Row */}
                    <div className="flex flex-wrap items-center gap-1 text-[10px] font-semibold">
                      {alert.vlm_status === "confirmed" || alert.vlm_confirmed ? (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-rose-500/15 text-rose-700 dark:text-rose-300 border border-rose-500/30">
                          <CheckCircle2 className="w-3 h-3" />
                          {isTh ? "VLM ยืนยันผิดปกติ" : "VLM Confirmed"}
                        </span>
                      ) : alert.vlm_status === "needs_review" ? (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-amber-500/20 text-amber-700 dark:text-amber-300 border border-amber-500/40">
                          <AlertTriangle className="w-3 h-3" />
                          {isTh ? "รอตรวจสอบ (d1 สูง / VLM ปฏิเสธ)" : "Needs Review (d1 High)"}
                        </span>
                      ) : alert.vlm_status === "refuted" ? (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-slate-500/15 text-[var(--text-muted)] border border-[var(--line)]">
                          <XCircle className="w-3 h-3" />
                          {isTh ? "VLM ปฏิเสธ (ปกติ)" : "VLM Refuted"}
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-amber-500/10 text-amber-700 dark:text-amber-300 border border-amber-500/30">
                          <HelpCircle className="w-3 h-3" />
                          {isTh ? "รอการยืนยัน" : "Unverified"}
                        </span>
                      )}

                      {review && review.status !== "pending" && (
                        <span
                          className={`px-1.5 py-0.5 rounded-md border ${
                            review.status === "confirmed"
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30"
                              : "bg-slate-500/15 text-[var(--text-muted)] border-[var(--line)]"
                          }`}
                        >
                          {review.status === "confirmed"
                            ? isTh
                              ? "ผู้ดูแล: ยืนยัน"
                              : "Reviewed: Confirmed"
                            : isTh
                            ? "ผู้ดูแล: ปิดงาน"
                            : "Reviewed: Dismissed"}
                        </span>
                      )}
                    </div>

                    {/* Action Tag Pills */}
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {displayTags.slice(0, 3).map((tag) => {
                        const meta = getHallwayTagMeta(tag);
                        return (
                          <span
                            key={tag}
                            className={`px-1.5 py-0.5 rounded text-[10px] font-medium border ${meta.badgeClass}`}
                          >
                            {isTh ? meta.labelTh : meta.labelEn}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* Short summary or VLM reason */}
                {(alert.vlm_reason || alert.caption_summary) && (
                  <p className="text-[11px] text-[var(--text-muted)] line-clamp-2 border-t border-[var(--line)]/60 pt-1.5">
                    {alert.vlm_status === "needs_review" && alert.vlm_reason
                      ? `${isTh ? "VLM ปฏิเสธ แต่ d1 เสี่ยงสูง: " : "VLM Refuted (High d1): "}${alert.vlm_reason}`
                      : alert.vlm_reason || alert.caption_summary}
                  </p>
                )}
              </button>
            );
          })
        )}
      </div>
    </aside>
  );
};
