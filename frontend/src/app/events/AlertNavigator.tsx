"use client";

import React, { useRef } from "react";
import { ChevronLeft, ChevronRight, Play } from "lucide-react";
import { getAlertFocusInterval } from "@/lib/hallwayLabels";
import { useLanguage } from "@/lib/language";
import type { TriageAlertItem } from "@/lib/types";

interface AlertNavigatorProps {
  alerts: TriageAlertItem[];
  index: number;
  onSelect: (alert: TriageAlertItem) => void;
}

function clock(seconds: number) {
  const t = Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds)) : 0;
  return [Math.floor(t / 60), t % 60].map((n) => String(n).padStart(2, "0")).join(":");
}

export function AlertNavigator({ alerts, index, onSelect }: AlertNavigatorProps) {
  const { language } = useLanguage();
  const isTh = language === "th";
  const jumpRef = useRef<HTMLButtonElement>(null);
  const current = alerts[index];
  if (!current) return null;

  const [start] = getAlertFocusInterval(current);
  const previous = isTh ? "การแจ้งเตือนก่อนหน้า" : "Previous alert";
  const next = isTh ? "การแจ้งเตือนถัดไป" : "Next alert";
  const move = (target: number) => {
    if (!alerts[target] || target === index) return;
    // The arrow button may become disabled at a boundary. Keep keyboard focus in the group.
    jumpRef.current?.focus({ preventScroll: true });
    onSelect(alerts[target]);
  };
  const handleKey = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.nativeEvent.isComposing) return;
    let target: number;
    switch (event.key) {
      case "ArrowLeft": target = index - 1; break;
      case "ArrowRight": target = index + 1; break;
      case "Home": target = 0; break;
      case "End": target = alerts.length - 1; break;
      default: return;
    }
    event.preventDefault();
    move(target);
  };
  const arrowStyle = "grid h-11 w-11 shrink-0 place-items-center rounded-xl border border-[var(--line)] text-[var(--text)] enabled:hover:bg-[var(--accent-subtle)] disabled:opacity-40";

  return (
    <div
      role="group"
      aria-label={isTh ? "เลื่อนดูการแจ้งเตือน" : "Alert navigation"}
      onKeyDown={handleKey}
      className="app-panel flex items-center justify-between gap-2 rounded-2xl p-2 text-xs"
    >
      <button type="button" className={arrowStyle} aria-label={previous} title={previous + " (←)"}
        aria-keyshortcuts="ArrowLeft Home" disabled={index === 0} onClick={() => move(index - 1)}>
        <ChevronLeft aria-hidden="true" className="h-5 w-5" />
      </button>
      <div className="flex min-w-0 flex-1 flex-wrap items-center justify-center gap-x-3">
        <div className="text-center">
          <p role="status" aria-atomic="true" className="font-semibold tabular-nums text-[var(--text)]">
            {isTh ? `รายการที่ ${index + 1} จาก ${alerts.length}` : `Alert ${index + 1} of ${alerts.length}`}
          </p>
          {alerts.length > 1 && (
            <p className="hidden text-[11px] text-[var(--text-muted)] sm:block">
              {isTh ? "ใช้ ← → เพื่อเปลี่ยนรายการ" : "Use ← → to navigate"}
            </p>
          )}
        </div>
        <button
          ref={jumpRef}
          type="button"
          onClick={() => onSelect(current)}
          className="inline-flex min-h-11 items-center gap-1.5 rounded-xl bg-[var(--accent-subtle)] px-3 font-semibold text-[var(--accent)] hover:underline"
        >
          <Play aria-hidden="true" className="h-3.5 w-3.5" />
          {isTh ? "เล่นจาก" : "Play from"} <span className="font-mono">{clock(start)}</span>
        </button>
      </div>
      <button type="button" className={arrowStyle} aria-label={next} title={next + " (→)"}
        aria-keyshortcuts="ArrowRight End" disabled={index === alerts.length - 1} onClick={() => move(index + 1)}>
        <ChevronRight aria-hidden="true" className="h-5 w-5" />
      </button>
    </div>
  );
}
