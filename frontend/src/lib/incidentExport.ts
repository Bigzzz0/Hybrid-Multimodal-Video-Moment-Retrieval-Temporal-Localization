import type { AlertReviewEntry, TriageAlertItem } from "./types";
import { alertKey, getAlertFocusInterval } from "./hallwayLabels";

function formatClock(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(safe / 60);
  const s = Math.floor(safe % 60);
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
}

/** Escape a spreadsheet cell cleanly against CSV/DDE formula injection and RFC-4180 quoting. */
export function escapeCsvCell(val: unknown): string {
  let str = String(val ?? "");
  if (/^[\s\t\r]*[=+\-@]|^[\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export interface IncidentExportOptions {
  fallbackVideoId?: string;
  fallbackVideoFilename?: string;
  language: "th" | "en";
}

export function buildIncidentReportCsv(
  alerts: TriageAlertItem[],
  reviews: Record<string, AlertReviewEntry>,
  options: IncidentExportOptions
): string {
  const isTh = options.language === "th";
  const headers = isTh
    ? [
        "กล้อง / วิดีโอ",
        "เวลาเริ่ม",
        "เวลาสิ้นสุด",
        "ความเสี่ยงรวม (%)",
        "คะแนน d1 (%)",
        "สถานะ VLM",
        "แท็กพฤติกรรม",
        "เหตุผล VLM",
        "สถานะผู้ดูแล",
        "หมายเหตุผู้ดูแล",
        "อัปเดตล่าสุด",
      ]
    : [
        "Camera / Video",
        "Start",
        "End",
        "Fused Risk (%)",
        "d1 Risk (%)",
        "VLM Status",
        "Action Tags",
        "VLM Reason",
        "Operator Status",
        "Operator Note",
        "Updated At",
      ];

  const rows: string[][] = [headers];
  for (const alert of alerts) {
    const [focusStart, focusEnd] = getAlertFocusInterval(alert);
    const key = alertKey(alert, options.fallbackVideoId);
    const rev = reviews[key] || alert.review || undefined;
    const fusedPct = Math.round((alert.fused_risk_score ?? alert.d1_risk_score ?? 0) * 100);
    const d1Pct = Math.round((alert.d1_risk_score ?? 0) * 100);
    const cameraName = alert.video_filename || options.fallbackVideoFilename || alert.video_id || options.fallbackVideoId || "";
    const tags = (alert.action_tags && alert.action_tags.length > 0 ? alert.action_tags : [alert.behavior_label]).join("; ");

    rows.push([
      cameraName,
      formatClock(focusStart),
      formatClock(focusEnd),
      String(fusedPct),
      String(d1Pct),
      String(alert.vlm_status || "unverified"),
      tags,
      String(alert.vlm_reason || alert.caption_summary || ""),
      String(rev?.status || "pending"),
      String(rev?.note || ""),
      String(rev?.updatedAt || ""),
    ]);
  }

  return "\uFEFF" + rows.map((row) => row.map(escapeCsvCell).join(",")).join("\r\n");
}

export function downloadIncidentCsv(csv: string, filename: string): void {
  if (typeof window === "undefined") return;
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
