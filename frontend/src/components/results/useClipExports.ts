import { useState } from "react";
import { apiClient } from "@/lib/api";
import type { MomentItem } from "@/lib/types";

interface PreparedClip {
  url: string;
  filename: string;
}

interface ExportJob {
  resultsKey: string;
  batch: boolean;
  current?: number;
  clips: Record<number, PreparedClip | "failed">;
}

async function prepareClip(moment: MomentItem, videoId?: string): Promise<PreparedClip> {
  const id = moment.video_id || videoId;
  if (!id) throw new Error("Missing video");
  const res = await apiClient.exportClip(id, moment.t_start, moment.t_end);
  if (!res?.download_url) throw new Error("Missing download link");
  const url = apiClient.getDownloadUrl(res.download_url);
  const link = document.createElement("a");
  link.href = url;
  link.download = res.clip_filename;
  document.body.appendChild(link);
  try {
    link.click();
  } finally {
    link.remove();
  }
  // A browser may block automatic downloads. Keep the file available on its card.
  return { url, filename: res.clip_filename };
}

export function useClipExports(moments: MomentItem[], videoId: string | undefined, resultsKey: string) {
  const [job, setJob] = useState<ExportJob | null>(null);
  // Let an existing batch finish even if the user searches again. Never put
  // links or errors from one result set on the cards of a different search.
  const currentJob = job?.resultsKey === resultsKey ? job : null;
  const exportBusy = job?.current !== undefined;
  const failed = moments.flatMap((_, i) => currentJob?.clips[i] === "failed" ? [i] : []);
  const ready = Object.keys(currentJob?.clips ?? {}).length - failed.length;

  const handleExport = async (target: number | "all" | "failed") => {
    if (exportBusy) return;
    const batch = target === "all" || Boolean(currentJob?.batch);
    const indices = target === "all" ? moments.map((_, i) => i) : target === "failed" ? failed : [target];
    const clips: ExportJob["clips"] = target === "all" ? {} : { ...currentJob?.clips };
    const update = (current?: number) => setJob({ resultsKey, batch, current, clips: { ...clips } });
    for (const i of indices) {
      delete clips[i];
      update(i);
      try {
        clips[i] = await prepareClip(moments[i], videoId);
      } catch {
        clips[i] = "failed";
      }
    }
    update();
  };

  return { currentJob, exportBusy, failedCount: failed.length, ready, handleExport };
}
