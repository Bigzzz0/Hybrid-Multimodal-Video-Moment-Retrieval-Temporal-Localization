"use client";

import React, { useEffect, useId, useRef } from "react";
import { AlertTriangle, Film, Loader2, Trash2 } from "lucide-react";
import type { VideoMetadata } from "@/lib/types";
import { useLanguage } from "@/lib/language";
import { videoDetails } from "./videoDetails";

interface DeleteVideoModalProps {
  video: VideoMetadata | null;
  isDeleting: boolean;
  deleteError: string | null;
  onCancel: () => void;
  onConfirm: () => void;
}

export const DeleteVideoModal: React.FC<DeleteVideoModalProps> = ({
  video,
  isDeleting,
  deleteError,
  onCancel,
  onConfirm,
}) => {
  const { language, t } = useLanguage();
  const th = language === "th";
  const titleId = useId();
  const fileId = useId();
  const warningId = useId();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);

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
  }, [video?.id]);

  useEffect(() => {
    // Keep focus inside the dialog while both buttons are disabled. On failure
    // return to the safe action, so another Enter cannot retry by accident.
    if (isDeleting) dialogRef.current?.focus({ preventScroll: true });
    else cancelRef.current?.focus({ preventScroll: true });
  }, [video?.id, isDeleting, deleteError]);

  if (!video) return null;
  const details = videoDetails(video);

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      aria-describedby={`${fileId} ${warningId}`}
      onCancel={(event) => {
        event.preventDefault();
        if (!isDeleting) onCancel();
      }}
      onKeyDown={(event) => event.stopPropagation()}
      className="fixed inset-0 m-auto max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-md overflow-y-auto overscroll-contain rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-0 text-[var(--text)] shadow-2xl backdrop:bg-black/60 backdrop:backdrop-blur-sm"
    >
      <div className="space-y-4 p-4 sm:p-6">
        <div className="flex items-center gap-3">
          <span className="rounded-xl bg-red-500/10 p-2.5 text-[var(--danger)]">
            <AlertTriangle aria-hidden="true" className="size-5" />
          </span>
          <h2 id={titleId} className="text-lg font-semibold">
            {th ? "ลบวิดีโอนี้ถาวรไหม?" : "Permanently delete this video?"}
          </h2>
        </div>

        <div className="flex items-start gap-2.5 rounded-xl border border-[var(--line)] bg-[var(--panel-elevated)] p-3">
          <Film aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-[var(--text-muted)]" />
          <div className="min-w-0 [overflow-wrap:anywhere]">
            <p id={fileId} className="text-sm font-semibold"><bdi>{video.filename}</bdi></p>
            {details && <p className="mt-1 font-mono text-xs text-[var(--text-muted)]">{details}</p>}
            <p className="mt-1 font-mono text-xs text-[var(--text-muted)]">ID: {video.id}</p>
          </div>
        </div>

        <p id={warningId} className="text-sm leading-relaxed">
          {th
            ? "ระบบจะลบไฟล์ต้นฉบับ ดัชนีค้นหา คำบรรยาย และคลิปที่ส่งออกไว้บนเซิร์ฟเวอร์ กู้คืนไม่ได้ กรุณาดาวน์โหลดคลิปที่ต้องการเก็บไว้ก่อน"
            : "This deletes the source file, search index, captions and exported clips stored on the server. This can’t be undone. Download any clips you want to keep first."}
        </p>

        {deleteError && (
          <p role="alert" className="rounded-lg bg-red-500/10 p-3 text-sm text-red-800 [overflow-wrap:anywhere] dark:text-red-200">
            {deleteError}
          </p>
        )}
      </div>

      <div className="sticky bottom-0 flex flex-wrap items-center justify-end gap-2 border-t border-[var(--line)] bg-[var(--panel)] p-4 sm:px-6">
        <button
          ref={cancelRef}
          type="button"
          disabled={isDeleting}
          onClick={onCancel}
          className="min-h-11 flex-1 rounded-xl border border-[var(--line-strong)] px-4 text-sm font-semibold hover:bg-[var(--card-hover)] disabled:opacity-60 sm:flex-none"
        >
          {t("modal.cancel")}
        </button>
        <button
          type="button"
          disabled={isDeleting}
          onClick={onConfirm}
          aria-live="polite"
          className="flex min-h-11 flex-auto items-center justify-center gap-2 rounded-xl bg-red-700 px-4 text-sm font-semibold text-white hover:bg-red-800 disabled:cursor-wait sm:flex-none"
        >
          {isDeleting
            ? <Loader2 aria-hidden="true" className="size-4 animate-spin" />
            : <Trash2 aria-hidden="true" className="size-4" />}
          {isDeleting ? t("modal.deleting") : th ? "ลบถาวร" : "Delete permanently"}
        </button>
      </div>
    </dialog>
  );
};
