"use client";

import React from "react";
import { Film, SearchX, Sparkles } from "lucide-react";

export const SearchEmptyState: React.FC<{ state: "initial" | "no_match" | "reindex"; onReindex?: () => void }> = ({ state, onReindex }) => {
  const copy = state === "initial"
    ? { Icon: Sparkles, title: "พร้อมค้นหาช่วงเวลา", body: "พิมพ์คำค้นภาษาไทยหรืออังกฤษ แล้วเลือกผลลัพธ์เพื่อ seek ไปยังเหตุการณ์" }
    : state === "reindex"
    ? { Icon: Film, title: "ต้องสร้าง visual index v2 ใหม่", body: "วิดีโอนี้ยังใช้ดัชนีรุ่นเก่า จึงยังค้นหาอย่างถูกต้องไม่ได้" }
    : { Icon: SearchX, title: "ไม่พบช่วงเวลาที่ตรงกัน", body: "ลองใช้คำกว้างขึ้น หรือตรวจสอบคำค้นและวิดีโอที่เลือก" };
  const Icon = copy.Icon;
  return (
    <div className="app-panel rounded-2xl border border-[var(--line)] p-6 text-center text-[var(--muted)]">
      <Icon className="mx-auto mb-2 h-8 w-8 text-[var(--accent)] opacity-75" aria-hidden="true" />
      <p className="text-sm font-semibold text-[var(--text)]">{copy.title}</p>
      <p className="mt-1 text-xs text-[var(--text-muted)]">{copy.body}</p>
      {state === "reindex" && onReindex && (
        <button
          type="button"
          onClick={onReindex}
          className="mt-4 min-h-9 rounded-lg border border-[var(--accent)]/60 px-3 py-1.5 text-xs font-semibold text-[var(--accent)] hover:bg-[var(--accent-subtle)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        >
          เปิด uploader
        </button>
      )}
    </div>
  );
};
