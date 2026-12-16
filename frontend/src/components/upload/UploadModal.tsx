"use client";

import { useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
import { useLanguage } from "@/lib/language";
import { Dropzone } from "./Dropzone";

type UploadModalProps = {
  title?: string;
  onClose: () => void;
  onUploadSuccess: (videoId: string) => void;
};

export function UploadModal({ title, onClose, onUploadSuccess }: UploadModalProps) {
  const { language } = useLanguage();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const thai = language === "th";

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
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
  }, []);

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onKeyDown={(event) => event.stopPropagation()}
      className="app-panel fixed inset-0 m-auto max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-xl overflow-y-auto overscroll-contain rounded-2xl p-0 text-[var(--text)] shadow-2xl backdrop:bg-black/60 backdrop:backdrop-blur-sm"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--panel)] py-2 pl-5 pr-2 sm:pl-6">
        <h2 id={titleId} className="text-base font-semibold">
          {title ?? (thai ? "นำเข้าวิดีโอ" : "Import video")}
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label={thai ? "ปิดหน้าต่างนำเข้าวิดีโอ" : "Close video import"}
          className="grid size-11 shrink-0 place-items-center rounded-xl text-[var(--text-muted)] transition-colors hover:bg-[var(--card-hover)] hover:text-[var(--text)]"
        >
          <X aria-hidden="true" className="size-5" />
        </button>
      </div>
      <div className="p-4 sm:p-6">
        <Dropzone onUploadSuccess={onUploadSuccess} />
      </div>
    </dialog>
  );
}
