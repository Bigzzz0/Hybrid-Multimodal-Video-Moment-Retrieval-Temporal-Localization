"use client";

import React from "react";
import { AlertTriangle, Info, XCircle } from "lucide-react";
import { useLanguage } from "@/lib/language";
import { UiWarning } from "@/lib/ui";

interface SearchWarningBannerProps {
  warnings: UiWarning[];
  onReindex?: () => void;
}

// The API's warning copy in lib/ui is Thai. Keep the same codes for diagnostics.
const englishWarnings: Record<string, string> = {
  calibration_missing: "Use scores to compare matches, not as probabilities. Scores are not calibrated.",
  reindex_required: "Import this video again to rebuild its visual index before searching.",
  verifier_timeout_fallback: "Verification took too long. Showing Fast results.",
  verifier_oom_fallback: "Not enough GPU memory to verify scenes. Showing Fast results.",
  verifier_invalid_json_fallback: "Verification returned an invalid response. Showing Fast results.",
  no_match: "No results met the match threshold. Try describing a visible action.",
  sam_worker_disabled: "SAM 3.1 is turned off. Showing the original matches.",
  sam_worker_unavailable: "SAM 3.1 is unavailable. Showing the original matches.",
  sam_timeout_fallback: "SAM 3.1 took too long. Showing the original matches.",
  sam_paused: "SAM 3.1 is paused. Showing the original matches.",
  sam_paused_vlm_fallback: "SAM 3.1 is paused. CapRL Q6 is checking the matches instead.",
  accurate_budget_exhausted: "Accurate ran out of time. Only verified matches are shown.",
  accurate_partial_budget: "There was not enough time to load CapRL Q6. Only completed checks are shown.",
  sam_no_detection_qwen_fallback: "SAM 3.1 found no objects. CapRL Q6 is checking the context instead.",
  sam_ambiguous_qwen_fallback: "The query has several possible meanings. CapRL Q6 is checking the context.",
  qwen_fallback_verified: "CapRL Q6 confirmed that the scene fits the query.",
  qwen_fallback_rejected: "CapRL Q6 could not confirm the scene, so it ranks lower.",
  sam_oom_fallback: "SAM 3.1 ran out of GPU memory. Showing the available results.",
  accurate_fallback_fast: "Verification was inconclusive. Showing Fast results.",
  inference_worker_unavailable: "Local inference is unavailable.",
  qwen_worker_unavailable: "CapRL Q6 is unavailable. Showing the original matches.",
  qwen_vqa_fallback: "CapRL Q6 is unavailable. This answer uses only the retrieved evidence.",
  sam_insufficient_frames: "This moment has too few frames for SAM 3.1.",
  sam_checkpoint_unavailable: "The SAM 3.1 model is missing or unavailable to this account.",
  caption_backfill_pending: "Some scenes may use previous captions while new captions are generated.",
  caprl_q6_verified: "CapRL Q6 confirmed that the scene fits the query.",
  caprl_q6_rejected: "CapRL Q6 could not confirm the scene, so it ranks lower.",
  caprl_q6_worker_unavailable: "CapRL Q6 is unavailable. Showing Fast results.",
  caprl_q6_timeout_fallback: "CapRL Q6 took too long. Showing Fast results.",
  partial_legacy_skipped: "Skipped videos with older indexes. Import them again to include them in library searches.",
  no_compatible_videos: "No videos have the index required for library search.",
};

export const SearchWarningBanner: React.FC<SearchWarningBannerProps> = ({ warnings, onReindex }) => {
  const { language } = useLanguage();
  if (warnings.length === 0) return null;

  const th = language === "th";
  const blocking = warnings.some(w => w.severity === "blocking");
  const caution = warnings.some(w => w.severity === "warning");
  const Icon = blocking ? XCircle : caution ? AlertTriangle : Info;
  return (
    <div
      className={`flex min-w-0 flex-wrap items-start gap-2.5 rounded-xl border px-3 py-2.5 text-xs ${
        blocking
          ? "border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-200"
          : caution
          ? "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200"
          : "border-[var(--accent)]/40 bg-[var(--accent-subtle)] text-[var(--text)]"
      }`}
      role="status"
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <div className="min-w-0 flex-[1_1_14rem] space-y-1 leading-relaxed [overflow-wrap:anywhere]">
        {warnings.map(({ code, message }) => (
          <p key={code} title={code}>
            {th ? message : Object.prototype.hasOwnProperty.call(englishWarnings, code)
              ? englishWarnings[code]
              : `Search notice: ${code}`}
          </p>
        ))}
      </div>
      {warnings.some(warning => warning.action === "reindex") && onReindex && (
        <button
          type="button"
          onClick={onReindex}
          className="min-h-10 rounded-lg border border-current px-3 py-1 text-xs font-semibold hover:bg-[var(--card-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        >
          {th ? "เปิดหน้านำเข้าวิดีโอ" : "Open video import"}
        </button>
      )}
    </div>
  );
};
