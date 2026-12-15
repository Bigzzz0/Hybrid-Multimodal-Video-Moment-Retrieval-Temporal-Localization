"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  HelpCircle,
  Loader2,
  Search,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import type {
  AlertReviewDecision,
  AlertReviewEntry,
  AlertScope,
  TriageAlertItem,
} from "@/lib/types";
import { apiClient } from "@/lib/api";
import {
  BASELINE_ORTHOGONAL_FLAGS,
  getAlertFocusInterval,
  getHallwayTagMeta,
  ORTHOGONAL_FLAG_KEYS,
} from "@/lib/hallwayLabels";
import { useLanguage } from "@/lib/language";

interface AnomalyEvidenceCardProps {
  videoId: string;
  scope?: AlertScope;
  alert: TriageAlertItem | null;
  review?: AlertReviewEntry;
  isSavingReview?: boolean;
  reviewError?: string | null;
  onSaveReview: (videoId: string, sceneId: string, decision: AlertReviewDecision, note: string) => void;
  onSeekTo: (time: number, interval?: [number, number], targetVideoId?: string) => void;
}

function formatClock(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(safe / 60);
  const s = Math.floor(safe % 60);
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
}

export const AnomalyEvidenceCard: React.FC<AnomalyEvidenceCardProps> = ({
  videoId,
  scope = "video",
  alert,
  review,
  isSavingReview = false,
  reviewError = null,
  onSaveReview,
  onSeekTo,
}) => {
  const { language } = useLanguage();
  const isTh = language === "th";
  const [note, setNote] = useState(review?.note || "");
  const [isExporting, setIsExporting] = useState(false);

  useEffect(() => {
    setNote(review?.note || "");
  }, [alert?.video_id, alert?.scene_id, review?.note]);

  if (!alert) {
    return (
      <div className="app-panel rounded-2xl border border-[var(--line)] p-5 text-center text-xs text-[var(--text-muted)]">
        {isTh
          ? "คลิกเลือกรายการแจ้งเตือนทางขวาเพื่อดูหลักฐาน Kinematics, ธงความเสี่ยง และเหตุผลจาก Qwen3-VL-8B"
          : "Select an alert card on the right to inspect 4 FPS kinematics, orthogonal risk flags, and Qwen3-VL-8B reasoning."}
      </div>
    );
  }

  const targetVideoId = alert.video_id || videoId;
  const [focusStart, focusEnd] = getAlertFocusInterval(alert);
  const fusedPct = Math.round((alert.fused_risk_score ?? alert.d1_risk_score ?? 0) * 100);
  const d1Pct = Math.round((alert.d1_risk_score ?? 0) * 100);
  const displayTags =
    alert.action_tags && alert.action_tags.length > 0
      ? alert.action_tags
      : [alert.behavior_label];
  const kinEvents = alert.kinematics?.events || [];

  const handleExportClip = async () => {
    setIsExporting(true);
    try {
      const res = await apiClient.exportClip(targetVideoId, focusStart, focusEnd);
      if (res?.download_url) {
        const a = document.createElement("a");
        a.href = apiClient.getDownloadUrl(res.download_url);
        a.download = res.clip_filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      }
    } catch (err) {
      console.error("Failed to export alert clip:", err);
    } finally {
      setIsExporting(false);
    }
  };

  return (
    <section className="app-panel rounded-2xl border border-[var(--line)] p-4 sm:p-5 space-y-4 shadow-sm">
      {/* Header Row */}
      <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-[var(--line)]">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-amber-500" />
            <span className="font-mono text-sm font-bold text-[var(--text)]">
              {formatClock(focusStart)} – {formatClock(focusEnd)}
            </span>
            <span className="text-[11px] font-mono text-[var(--text-muted)]">
              ({isTh ? "ฉาก" : "Scene"} {formatClock(alert.t_start)}–{formatClock(alert.t_end)})
            </span>
            {scope === "all" && alert.video_filename && (
              <span className="px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold border border-[var(--line)] bg-[var(--bg)] text-[var(--accent)]">
                {alert.video_filename}
              </span>
            )}

            {alert.vlm_status === "confirmed" || alert.vlm_confirmed ? (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-rose-500/15 text-rose-700 dark:text-rose-300 border border-rose-500/30">
                <CheckCircle2 className="w-3.5 h-3.5" />
                {isTh ? "Qwen3-VL ยืนยันผิดปกติ" : "Qwen3-VL Confirmed"}
              </span>
            ) : alert.vlm_status === "needs_review" ? (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/20 text-amber-700 dark:text-amber-300 border border-amber-500/40">
                <AlertTriangle className="w-3.5 h-3.5" />
                {isTh ? "รอตรวจสอบ (d1 สูง / VLM ปฏิเสธ)" : "Needs Review (d1 High)"}
              </span>
            ) : alert.vlm_status === "refuted" ? (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-slate-500/15 text-[var(--text-muted)] border border-[var(--line)]">
                <XCircle className="w-3.5 h-3.5" />
                {isTh ? "Qwen3-VL ปฏิเสธ (เหตุการณ์ปกติ)" : "Qwen3-VL Refuted (Routine)"}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/10 text-amber-700 dark:text-amber-300 border border-amber-500/30">
                <HelpCircle className="w-3.5 h-3.5" />
                {isTh ? "ยังไม่ยืนยันด้วย VLM" : "Unverified by VLM"}
              </span>
            )}
          </div>

          {/* Action Tags */}
          <div className="flex flex-wrap gap-1.5">
            {displayTags.map((tag) => {
              const meta = getHallwayTagMeta(tag);
              return (
                <span
                  key={tag}
                  title={isTh ? meta.descTh : meta.descEn}
                  className={`px-2 py-0.5 rounded-md text-xs font-semibold border ${meta.badgeClass}`}
                >
                  {isTh ? meta.labelTh : meta.labelEn}
                </span>
              );
            })}
          </div>
        </div>

        {/* Score + Quick Actions */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="px-2.5 py-1 rounded-xl border border-[var(--line)] bg-[var(--bg)] text-right font-mono">
            <div className="text-[10px] text-[var(--text-muted)]">Fused Risk / d1</div>
            <div className="text-xs font-bold text-[var(--text)]">
              {fusedPct}% <span className="text-[var(--text-muted)] font-normal">/ {d1Pct}%</span>
            </div>
          </div>

          <button
            type="button"
            disabled={isExporting}
            onClick={() => void handleExportClip()}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-[var(--line)] bg-[var(--card-bg)] hover:border-[var(--accent)] text-xs font-semibold text-[var(--text)] transition-colors disabled:opacity-50 cursor-pointer"
          >
            {isExporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
            <span>{isTh ? "ตัดคลิปเหตุการณ์" : "Export Clip"}</span>
          </button>

          <Link
            href={`/?videoId=${encodeURIComponent(targetVideoId)}`}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-[var(--line)] bg-[var(--card-bg)] hover:border-[var(--accent)] text-xs font-semibold text-[var(--text)] transition-colors"
          >
            <Search className="w-3.5 h-3.5 text-[var(--accent)]" />
            <span>{isTh ? "เปิดในหน้าค้นหา" : "Open in Search"}</span>
          </Link>
        </div>
      </div>

      {/* VLM Reasoning & Scene Caption */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
        <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 space-y-1">
          <p className="text-[11px] font-semibold text-[var(--text-muted)]">
            {isTh ? "เหตุผลการยืนยันจาก Qwen3-VL-8B" : "Qwen3-VL-8B Verification Reason"}
          </p>
          <p className="text-[var(--text)] leading-relaxed">
            {alert.vlm_status === "needs_review"
              ? `${
                  isTh
                    ? "VLM ปฏิเสธ แต่ d1-3B ตรวจพบสัญญาณเสี่ยงสูง (กรุณาตรวจสอบ): "
                    : "VLM Refuted (Held for Review due to High d1-3B Consensus): "
                }${alert.vlm_reason || "-"}`
              : alert.vlm_reason ||
                (isTh ? "ยังไม่มีคำอธิบายยืนยันจาก VLM สำหรับฉากนี้" : "No VLM confirmation reason recorded for this scene.")}
          </p>
        </div>
        <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 space-y-1">
          <p className="text-[11px] font-semibold text-[var(--text-muted)]">
            {isTh ? "คำบรรยายเหตุการณ์ในฉาก" : "Scene Visual Summary"}
          </p>
          <p className="text-[var(--text)] leading-relaxed">
            {alert.caption_summary || (isTh ? "ไม่มีคำบรรยายเพิ่มเติม" : "No scene caption available.")}
          </p>
        </div>
      </div>

      {/* 4 FPS Kinematics + 3 Orthogonal Risk Flags */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
        {/* Kinematic Events */}
        <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-muted)]">
            <Activity className="w-3.5 h-3.5 text-[var(--accent)]" />
            <span>{isTh ? "หลักฐานการเคลื่อนไหว (4 FPS ByteTrack)" : "4 FPS ByteTrack Kinematics"}</span>
          </div>
          {kinEvents.length === 0 ? (
            <p className="text-[11px] text-[var(--text-muted)]">
              {isTh ? "ไม่มีเหตุการณ์ Kinematics เด่นในฉากนี้ (คัดกรองจากภาพ d1-3B)" : "No kinematic spike detected (flagged visually by d1-3B)."}
            </p>
          ) : (
            <div className="space-y-1.5">
              {kinEvents.map((ev, idx) => {
                const meta = getHallwayTagMeta(ev.tag);
                const metricBits = Object.entries(ev.metrics || {})
                  .map(([k, v]) => `${k}=${v}`)
                  .join(" · ");
                return (
                  <button
                    key={`${ev.tag}-${ev.track_id}-${idx}`}
                    type="button"
                    onClick={() => onSeekTo(ev.peak_timestamp, [ev.t_start, ev.t_end], targetVideoId)}
                    className="w-full text-left rounded-lg border border-[var(--line)] bg-[var(--panel)] hover:border-[var(--accent)] p-2 transition-colors cursor-pointer space-y-0.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-[var(--text)]">
                        {isTh ? meta.labelTh : meta.labelEn} (Track #{ev.track_id})
                      </span>
                      <span className="font-mono text-[10px] text-[var(--accent)]">
                        peak {formatClock(ev.peak_timestamp)} · {Math.round((ev.confidence || 0) * 100)}%
                      </span>
                    </div>
                    {metricBits && (
                      <div className="font-mono text-[10px] text-[var(--text-muted)]">{metricBits}</div>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Orthogonal d1-3B Risk Flags */}
        <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 space-y-2">
          <p className="text-[11px] font-semibold text-[var(--text-muted)]">
            {isTh ? "ธงความเสี่ยงย่อย (d1-3B Orthogonal Flags)" : "d1-3B Orthogonal Risk Flags"}
          </p>
          <div className="space-y-2">
            {ORTHOGONAL_FLAG_KEYS.filter(
              (key) => BASELINE_ORTHOGONAL_FLAGS.has(key) || typeof alert.flags?.[key] === "number"
            ).map((key) => {
              const prob = Math.min(1, Math.max(0, Number(alert.flags?.[key] ?? 0)));
              const pct = Math.round(prob * 100);
              const meta = getHallwayTagMeta(key);
              return (
                <div key={key} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text)]">{isTh ? meta.labelTh : meta.labelEn}</span>
                    <span className="font-mono font-semibold text-[var(--text)]">{pct}%</span>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-[var(--line)] overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all ${
                        prob >= 0.55 ? "bg-rose-500" : prob >= 0.3 ? "bg-amber-500" : "bg-[var(--accent)]"
                      }`}
                      style={{ width: `${Math.max(3, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Operator Review Controls (persisted to server LanceDB triage_reviews_v1) */}
      <div className="rounded-xl border border-[var(--line)] bg-[var(--bg)] p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-[var(--text)]">
            {isTh ? "บันทึกผลตรวจสอบของผู้ดูแล (บันทึกลงระบบ)" : "Operator Triage Decision (Saved to Server)"}
          </span>
          {review && (
            <span className="text-[10px] font-mono text-[var(--text-muted)]">
              {isTh ? "สถานะปัจจุบัน:" : "Current:"} {review.status}
            </span>
          )}
        </div>

        <input
          type="text"
          value={note}
          onChange={(e) => setNote(e.target.value)}
          disabled={isSavingReview}
          placeholder={isTh ? "หมายเหตุเพิ่มเติม (เช่น แจ้ง รปภ. ชั้น 3 แล้ว)..." : "Optional operator note..."}
          className="w-full rounded-lg border border-[var(--line)] bg-[var(--panel)] px-3 py-1.5 text-xs text-[var(--text)] placeholder-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none disabled:opacity-50"
        />

        {reviewError && (
          <p role="alert" className="text-[11px] text-rose-600 dark:text-rose-300">
            {reviewError}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={isSavingReview}
            onClick={() => onSaveReview(targetVideoId, alert.scene_id, "confirmed", note)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors cursor-pointer disabled:opacity-50 ${
              review?.status === "confirmed"
                ? "bg-rose-600 text-white border-rose-600"
                : "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300 hover:bg-rose-500/20"
            }`}
          >
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>{isTh ? "ยืนยันเหตุผิดปกติ" : "Confirm Anomaly"}</span>
          </button>

          <button
            type="button"
            disabled={isSavingReview}
            onClick={() => onSaveReview(targetVideoId, alert.scene_id, "dismissed", note)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors cursor-pointer disabled:opacity-50 ${
              review?.status === "dismissed"
                ? "bg-emerald-600 text-white border-emerald-600"
                : "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/20"
            }`}
          >
            <XCircle className="w-3.5 h-3.5" />
            <span>{isTh ? "ปกติ / ปิดงาน" : "Dismiss (Normal)"}</span>
          </button>

          <button
            type="button"
            disabled={isSavingReview}
            onClick={() => onSaveReview(targetVideoId, alert.scene_id, "pending", note)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-[var(--line)] bg-[var(--panel)] text-[var(--text-muted)] hover:text-[var(--text)] transition-colors cursor-pointer disabled:opacity-50"
          >
            <span>{isTh ? "รีเซ็ตเป็นรอตรวจ" : "Reset Pending"}</span>
          </button>
        </div>
      </div>
    </section>
  );
};
