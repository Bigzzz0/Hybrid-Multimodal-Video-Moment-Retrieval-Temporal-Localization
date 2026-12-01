"use client";

import React from "react";
import { AlertTriangle, Loader2, Trash2 } from "lucide-react";
import type { VideoMetadata } from "@/lib/types";
import { useLanguage } from "@/lib/language";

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
  const { t } = useLanguage();
  if (!video) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="app-panel border border-red-500/30 rounded-2xl max-w-md w-full p-6 shadow-2xl space-y-4 animate-in fade-in zoom-in-95 duration-200">
        <div className="flex items-center gap-3 text-red-500">
          <div className="p-2.5 rounded-xl bg-red-500/10 border border-red-500/20">
            <AlertTriangle className="w-6 h-6 text-red-500" />
          </div>
          <div>
            <h3 className="text-base font-bold text-[var(--text)]">{t("modal.deleteTitle")}</h3>
            <p className="text-xs text-[var(--muted)]">{t("modal.deleteDesc")}</p>
          </div>
        </div>

        <p className="text-sm text-[var(--text)]">
          {t("modal.deleteConfirm")}{" "}
          <span className="font-semibold text-[var(--accent)]">&quot;{video.filename}&quot;</span>?
        </p>

        <p className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-950/40 p-3 rounded-xl border border-red-200 dark:border-red-900/50 leading-relaxed">
          {t("modal.deleteWarning")}
        </p>

        {deleteError && <p className="text-xs text-red-500 font-medium">{deleteError}</p>}

        <div className="flex items-center justify-end gap-3 pt-2">
          <button
            type="button"
            disabled={isDeleting}
            onClick={onCancel}
            className="px-4 py-2 rounded-xl bg-[var(--panel)] hover:bg-[var(--line)]/50 text-[var(--text)] text-xs font-semibold border border-[var(--line)] transition-colors cursor-pointer"
          >
            {t("modal.cancel")}
          </button>
          <button
            type="button"
            disabled={isDeleting}
            onClick={onConfirm}
            className="px-4 py-2 rounded-xl bg-red-600 hover:bg-red-500 text-white text-xs font-semibold shadow-sm transition-colors flex items-center gap-2 disabled:opacity-50 cursor-pointer"
          >
            {isDeleting ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" /> {t("modal.deleting")}
              </>
            ) : (
              <>
                <Trash2 className="w-4 h-4" /> {t("modal.delete")}
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
