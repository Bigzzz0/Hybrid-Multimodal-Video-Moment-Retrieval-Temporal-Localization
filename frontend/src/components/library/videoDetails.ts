import type { VideoMetadata } from "@/lib/types";

function formatDuration(seconds: number) {
  if (!Number.isFinite(seconds) || seconds <= 0) return null;
  const parts = [Math.floor(seconds / 60) % 60, Math.floor(seconds % 60)];
  if (seconds >= 3600) parts.unshift(Math.floor(seconds / 3600));
  return parts.map((value) => String(value).padStart(2, "0")).join(":");
}

/** Keep the identifying details identical in the library and before deletion. */
export function videoDetails({ duration_sec, resolution, fps }: VideoMetadata) {
  return [
    formatDuration(duration_sec),
    resolution?.trim(),
    Number.isFinite(fps) && fps > 0 ? `${Number(fps.toFixed(2))} fps` : null,
  ].filter(Boolean).join(" · ");
}
