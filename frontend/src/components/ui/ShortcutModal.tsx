"use client";

import { useEffect, useId, useRef } from "react";
import { usePathname } from "next/navigation";
import { Keyboard, X } from "lucide-react";
import { useLanguage } from "@/lib/language";

interface ShortcutModalProps {
  isOpen: boolean;
  onClose: () => void;
}

function Shortcut({ label, keys }: { label: string; keys: string[] }) {
  return (
    <div className="flex items-center justify-between gap-2 py-1.5">
      <dt className="text-sm">{label}</dt>
      <dd className="flex shrink-0 items-center gap-1 text-xs text-[var(--text-muted)]">
        {keys.map((key, index) => (
          <span key={key} className="inline-flex items-center gap-1">
            {index > 0 && "/"}
            <kbd className="min-w-7 rounded-md border border-[var(--line-strong)] bg-[var(--bg)] px-1.5 py-1 text-center font-mono font-semibold text-[var(--text)]">
              {key}
            </kbd>
          </span>
        ))}
      </dd>
    </div>
  );
}

export function ShortcutModal({ isOpen, onClose }: ShortcutModalProps) {
  const th = useLanguage().language === "th";
  const screening = usePathname()?.startsWith("/events");
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!isOpen || !dialog) return;
    const trigger = document.activeElement;
    const previousOverflow = document.body.style.overflow;
    dialog.showModal();
    document.body.style.overflow = "hidden";
    return () => {
      dialog.close();
      document.body.style.overflow = previousOverflow;
      if (trigger instanceof HTMLElement && trigger.isConnected) {
        trigger.focus({ preventScroll: true });
      }
    };
  }, [isOpen]);

  if (!isOpen) return null;

  const heading = "mb-1 text-sm font-semibold text-[var(--accent)]";
  const rows = "divide-y divide-[var(--line)]";
  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onKeyDown={(event) => event.stopPropagation()}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      className="app-panel fixed inset-0 m-auto max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-lg overflow-y-auto overscroll-contain rounded-2xl p-0 text-[var(--text)] shadow-2xl backdrop:bg-black/60 backdrop:backdrop-blur-sm"
    >
      <div className="sticky top-0 flex items-center gap-2 border-b border-[var(--line)] bg-[var(--panel)] py-2 pl-4 pr-2 sm:pl-6">
        <Keyboard aria-hidden="true" className="size-5 shrink-0 text-[var(--accent)]" />
        <h2 id={titleId} className="flex-1 text-base font-semibold">
          {th ? "ปุ่มลัดบนแป้นพิมพ์" : "Keyboard shortcuts"}
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label={th ? "ปิดหน้าต่างปุ่มลัด" : "Close keyboard shortcuts"}
          className="flex min-h-11 min-w-11 items-center justify-center gap-2 rounded-xl px-2 text-[var(--text-muted)] hover:bg-[var(--card-hover)] hover:text-[var(--text)]"
        >
          <kbd className="hidden font-mono text-xs sm:inline">Esc</kbd>
          <X aria-hidden="true" className="size-5" />
        </button>
      </div>

      <div className="space-y-4 p-4 sm:px-6">
        {!screening && (
          <section>
            <h3 className={heading}>{th ? "ค้นหาโมเมนต์" : "Moment search"}</h3>
            <dl className={rows}>
              <Shortcut label={th ? "ไปที่ช่องค้นหา" : "Focus search"} keys={["/", "Ctrl+K", "⌘K"]} />
              <Shortcut label={th ? "ไปต้น / ท้ายช่วงที่เลือก" : "Jump to selected start / end"} keys={["[", "]"]} />
              <Shortcut label={th ? "เปิดหรือปิดโหมดโรงภาพยนตร์" : "Toggle cinema mode"} keys={["T"]} />
              <Shortcut label={th ? "เปิดหน้าต่างปุ่มลัด" : "Show shortcuts"} keys={["?"]} />
            </dl>
          </section>
        )}

        <section>
          <h3 className={heading}>
            {screening
              ? (th ? "เมื่อโฟกัสปุ่มเลื่อนการแจ้งเตือนใต้เครื่องเล่น" : "With the alert navigator focused")
              : (th ? "เมื่อโฟกัสแท็บผลลัพธ์" : "With a results tab focused")}
          </h3>
          <dl className={rows}>
            <Shortcut
              label={screening
                ? (th ? "การแจ้งเตือนก่อนหน้า / ถัดไป" : "Previous / next alert")
                : (th ? "แท็บก่อนหน้า / ถัดไป" : "Previous / next tab")}
              keys={["←", "→"]}
            />
            <Shortcut
              label={screening
                ? (th ? "การแจ้งเตือนแรก / สุดท้าย" : "First / last alert")
                : (th ? "แท็บแรก / สุดท้าย" : "First / last tab")}
              keys={["Home", "End"]}
            />
          </dl>
        </section>

        <section>
          <h3 className={heading}>{th ? "เมื่อเปิดวิดีโอ" : "With a video loaded"}</h3>
          <dl className={rows}>
            <Shortcut label={th ? "เล่น / หยุดชั่วคราว" : "Play / pause"} keys={["Space"]} />
            <Shortcut label={th ? "ย้อนกลับ / เดินหน้า 5 วินาที" : "Back / forward 5 seconds"} keys={["J", "L"]} />
            <Shortcut label={th ? "หยุดชั่วคราว" : "Pause"} keys={["K"]} />
            <Shortcut label={th ? "ถอยหลัง / เดินหน้า 1 เฟรม" : "Previous / next frame"} keys={[",", "."]} />
            <Shortcut label={th ? "เปิดหรือปิดการวนซ้ำช่วงที่เลือก" : "Toggle selected range loop"} keys={["R"]} />
          </dl>
          <p className="mt-2 text-xs leading-relaxed text-[var(--text-muted)]">
            {th
              ? "ใช้ปุ่มลัดตัวเดียวเมื่อไม่ได้พิมพ์ข้อความ ถ้าโฟกัสอยู่ที่ปุ่ม กด Space เพื่อกดปุ่มนั้น"
              : "Use single-key shortcuts outside text fields. Space activates a focused button."}
          </p>
        </section>
      </div>
    </dialog>
  );
}
