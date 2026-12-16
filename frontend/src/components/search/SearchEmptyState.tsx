"use client";

import React from "react";
import { ArrowUp, Film, SearchX, Sparkles } from "lucide-react";
import { useLanguage } from "@/lib/language";

export const SearchEmptyState: React.FC<{ state: "initial" | "no_match" | "reindex"; onReindex?: () => void }> = ({ state, onReindex }) => {
  const { language } = useLanguage();
  const th = language === "th";
  const copy = state === "initial"
    ? { Icon: Sparkles, title: th ? "พร้อมค้นหาช่วงเวลา" : "Find a moment", body: th ? "อธิบายฉากด้วยภาษาไทยหรืออังกฤษ แล้วเลือกผลลัพธ์เพื่อข้ามไปดูช่วงนั้น" : "Describe a scene in Thai or English, then select a result to jump to that moment." }
    : state === "reindex"
    ? { Icon: Film, title: th ? "ต้องสร้างดัชนีภาพใหม่" : "Rebuild the visual index", body: th ? "วิดีโอนี้ใช้ดัชนีรุ่นเก่า ให้นำเข้าใหม่ก่อนค้นหา" : "This video uses an older index. Import it again before searching." }
    : {
        Icon: SearchX,
        title: th ? "ไม่พบช่วงเวลาที่ตรงพอ" : "No close matches",
        body: th
          ? "เหตุการณ์อาจยังอยู่ในคลิป ลองระบุสิ่งที่เห็น เช่น “คนถือกระเป๋า” แทน “คนดูน่าสงสัย”"
          : "The event could still be there. Try a visible action like “carrying a bag” instead of “looking suspicious”.",
      };
  const Icon = copy.Icon;
  const actionClass = "mt-3 inline-flex min-h-10 items-center justify-center gap-1.5 rounded-lg border border-[var(--accent)]/60 px-3 py-1.5 text-xs font-semibold text-[var(--accent)] hover:bg-[var(--accent-subtle)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]";
  return (
    <div className="app-panel rounded-2xl border border-[var(--line)] p-6 text-center text-[var(--muted)]">
      <Icon className="mx-auto mb-2 h-8 w-8 text-[var(--accent)] opacity-75" aria-hidden="true" />
      <p className="text-sm font-semibold text-[var(--text)]">{copy.title}</p>
      <p className="mt-1 text-xs leading-relaxed text-[var(--text-muted)]">{copy.body}</p>
      {state === "no_match" && (
        <a href="#moment-query" className={actionClass}>
          <ArrowUp aria-hidden="true" className="h-3.5 w-3.5" />
          {th ? "แก้ไขคำค้น" : "Edit query"}
        </a>
      )}
      {state === "reindex" && onReindex && (
        <button type="button" onClick={onReindex} className={actionClass}>
          {th ? "เปิดหน้านำเข้าวิดีโอ" : "Open video import"}
        </button>
      )}
    </div>
  );
};
