"use client";

import React, { useState, useRef, useEffect } from "react";
import {
  UploadCloud,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Film,
  Cpu,
  Database,
  Layers
} from "lucide-react";
import { apiClient } from "@/lib/api";
import { useLanguage } from "@/lib/language";

interface DropzoneProps {
  onUploadSuccess: (videoId: string) => void;
}

interface PipelineStage {
  id: string;
  name: string;
  desc: string;
  icon: typeof Film;
}

const PIPELINE_STAGES: PipelineStage[] = [
  { id: "decoding", name: "1. Hardware Video Decoding", desc: "Decord GPU NVDEC reading frames", icon: Film },
  { id: "scene_detect", name: "2. YOLO26n 4 FPS Tracking & Kinematics", desc: "ByteTrack people/bags & motion events", icon: Layers },
  { id: "keyframe_ssim", name: "3. Keyframe Sampling & Peaks", desc: "SSIM filtering preserving kinematic peaks", icon: Database },
  { id: "siglip2_embedding", name: "4. SigLIP 2 Visual Index", desc: "768-dim visual embeddings committed to LanceDB", icon: Cpu },
];

export const Dropzone: React.FC<DropzoneProps> = ({ onUploadSuccess }) => {
  const { language } = useLanguage();
  const thai = language === "th";
  const [fileName, setFileName] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusMessage, setStatusMessage] = useState("");
  const [currentStage, setCurrentStage] = useState<string>("decoding");
  const [completedStages, setCompletedStages] = useState<string[]>([]);
  const [stageDetails, setStageDetails] = useState<Record<string, any>>({});
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const completionTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const completedRef = useRef(false);

  const requestRef = useRef(0);
  const inFlightRef = useRef(false);

  const cleanUpListeners = () => {
    if (pollingRef.current) {
      clearInterval(pollingRef.current);
      pollingRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (completionTimerRef.current) {
      clearTimeout(completionTimerRef.current);
      completionTimerRef.current = null;
    }
  };

  useEffect(() => {
    return () => {
      requestRef.current++;
      inFlightRef.current = false;
      cleanUpListeners();
    };
  }, []);

  const updateProgressState = (data: any, videoId: string) => {
    if (!data || completedRef.current) return;

    // 1. Check errors FIRST (upload.py sends progress=100 on error)
    const isError = data.stage === "error" || data.phase === "error";
    if (isError && !data.phase1_ready) {
      requestRef.current++;
      inFlightRef.current = false;
      cleanUpListeners();
      setError((typeof data.message === "string" && data.message) || (language === "th" ? "ประมวลผลวิดีโอไม่สำเร็จ" : "Video ingestion failed."));
      setIsUploading(false);
      return;
    }

    if (typeof data.progress === "number" && Number.isFinite(data.progress)) {
      setProgress((prev) => Math.max(prev, data.progress));
    }
    if (typeof data.message === "string" && data.message) {
      setStatusMessage(data.message);
    }
    if (data.details) {
      setStageDetails(data.details);
    }
    if (data.stage) {
      const normalizedStage = data.stage;
      setCurrentStage(normalizedStage);
      const stageOrder = ["decoding", "scene_detect", "keyframe_ssim", "siglip2_embedding", "lancedb_commit", "complete"];
      const currentIdx = stageOrder.indexOf(normalizedStage);
      if (currentIdx > 0) {
        const done = stageOrder.slice(0, currentIdx);
        setCompletedStages(done);
      }
    }

    const phase1Done =
      data.phase1_ready === true ||
      data.phase === "phase2" ||
      data.phase === "phase3" ||
      (data.phase === "phase1" && (data.stage === "complete" || data.progress >= 100)) ||
      (!data.phase && (data.stage === "complete" || data.progress >= 100));

    if (phase1Done && !completedRef.current) {
      completedRef.current = true;
      setProgress(100);
      setCompletedStages(PIPELINE_STAGES.map((s) => s.id));
      cleanUpListeners();
      completionTimerRef.current = setTimeout(() => {
        inFlightRef.current = false;
        setIsUploading(false);
        onUploadSuccess(videoId);
      }, 900);
    }
  };

  const handleFile = async (file: File) => {
    // A second drop/change can arrive before React commits the busy UI.
    if (inFlightRef.current) return;
    if (!/\.(mp4|mkv|mov|webm|avi)$/i.test(file.name) || file.size === 0) {
      setFileName(file.name);
      setError(file.size === 0
        ? (thai ? "ไฟล์นี้ว่างเปล่า โปรดเลือกวิดีโอไฟล์อื่น" : "This file is empty. Choose another video.")
        : (thai ? "ไม่รองรับไฟล์นี้ โปรดเลือก MP4, MKV, MOV, WebM หรือ AVI" : "Choose an MP4, MKV, MOV, WebM, or AVI video."));
      return;
    }
    inFlightRef.current = true;
    cleanUpListeners();
    const request = ++requestRef.current;
    completedRef.current = false;
    setFileName(file.name);
    setIsUploading(true);
    setProgress(0);
    setStatusMessage(language === "th" ? "กำลังอัปโหลดไฟล์วิดีโอไปยังเซิร์ฟเวอร์..." : "Uploading video file to server...");
    setCurrentStage("uploading");
    setCompletedStages([]);
    setStageDetails({});
    setError(null);

    try {
      const res = await apiClient.uploadVideo(file);
      // The dialog may have closed while the upload request was pending.
      if (request !== requestRef.current) return;
      const videoId = res.video_id;

      // 1. Start Fast HTTP Status Polling (Every 600ms)
      pollingRef.current = setInterval(async () => {
        try {
          const status = await apiClient.getProgressStatus(videoId);
          if (request === requestRef.current) updateProgressState(status, videoId);
        } catch (e) {
          console.debug("Status polling tick:", e);
        }
      }, 600);

      // 2. Connect WebSocket for Real-time Push
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
      const wsProtocol = apiUrl.startsWith("https") ? "wss" : "ws";
      const wsUrl = `${wsProtocol}://${apiUrl.replace(/^https?:\/\//, "")}/api/v1/ws/progress/${videoId}`;
      let ws: WebSocket;
      try {
        ws = new WebSocket(wsUrl);
      } catch {
        // HTTP polling remains active if the optional live connection is unavailable.
        return;
      }
      wsRef.current = ws;

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (request === requestRef.current) updateProgressState(data, videoId);
        } catch (e) {
          console.error("WS Parse error:", e);
        }
      };

      ws.onerror = (e) => {
        console.debug("WS notice (HTTP Polling fallback active):", e);
      };

    } catch (err: any) {
      if (request !== requestRef.current) return;
      inFlightRef.current = false;
      cleanUpListeners();
      const serverMsg = err?.response?.data?.detail;
      const isConnectionIssue = !err?.response || err?.code === "ERR_NETWORK" || err?.message?.includes("Network Error");
      setError(
        (typeof serverMsg === "string" && serverMsg) ||
        (isConnectionIssue
          ? (thai ? "ยังเชื่อมต่อระบบไม่ได้ ลองอีกครั้งในอีกสักครู่" : "Server unavailable. Wait a moment, then try again.")
          : (thai ? "นำเข้าไม่สำเร็จ โปรดตรวจสอบการเชื่อมต่อแล้วลองใหม่" : "Upload failed. Check your connection and try again."))
      );
      setIsUploading(false);
    }
  };

  const ready = completedRef.current && progress >= 100;
  const percent = Math.min(100, Math.max(0, Math.round(progress)));
  const label = ready
    ? (thai ? "ค้นหาได้แล้ว" : "Ready to search")
    : currentStage === "uploading"
      ? (thai ? "กำลังอัปโหลด" : "Uploading")
      : (thai ? "กำลังเตรียมวิดีโอให้ค้นหาได้" : "Preparing video for search");

  return (
    <div className="min-w-0 space-y-4 text-[var(--text)] [overflow-wrap:anywhere]">
      {!isUploading ? (
        <>
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*,.mp4,.mkv,.mov,.webm,.avi"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) void handleFile(file);
            }}
          />
          <button
            type="button"
            onDragOver={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setIsDragging(false);
              const file = event.dataTransfer.files[0];
              if (file) void handleFile(file);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`group flex w-full cursor-pointer flex-col items-center gap-3 rounded-xl border-2 border-dashed px-3 py-7 text-center transition-colors sm:py-10 [&>*]:pointer-events-none ${
              isDragging
                ? "border-[var(--accent)] bg-[var(--accent-subtle)]"
                : "border-[var(--line-strong)] bg-[var(--bg)] hover:border-[var(--accent)]"
            }`}
          >
            <UploadCloud aria-hidden="true" className="size-8 text-[var(--accent)]" />
            <span className="text-sm font-medium">
              {thai ? "ลากวิดีโอมาวางที่นี่ หรือ" : "Drop a video here or"}
            </span>
            <span className="inline-flex min-h-11 items-center rounded-lg bg-[var(--accent)] px-5 text-sm font-semibold text-[var(--accent-text)] group-hover:bg-[var(--accent-hover)]">
              {thai ? "เลือกไฟล์จากเครื่อง" : "Choose a video"}
            </span>
            <span className="text-xs text-[var(--text-muted)]">MP4 · MKV · MOV · WebM · AVI</span>
          </button>
        </>
      ) : (
        <div className="space-y-3">
          <p className="text-sm font-medium">{fileName}</p>
          <div className="flex items-center justify-between gap-3 text-sm font-semibold">
            <span role="status" className="flex items-center gap-2">
              {ready ? <CheckCircle2 aria-hidden="true" className="size-4 shrink-0 text-[var(--success)]" /> :
                <Loader2 aria-hidden="true" className="size-4 shrink-0 animate-spin text-[var(--accent)]" />}
              {label}
            </span>
            {percent > 0 && <span className="font-mono text-[var(--accent)]">{percent}%</span>}
          </div>
          <div
            role="progressbar"
            aria-label={label}
            aria-valuenow={percent || undefined}
            className="h-2 overflow-hidden rounded-full bg-[var(--line)]"
          >
            <div
              className={`h-full rounded-full bg-[var(--accent)] transition-all ${percent ? "" : "animate-pulse"}`}
              style={{ width: percent ? `${percent}%` : "100%" }}
            />
          </div>
          {statusMessage && !ready && (
            <p className="text-sm text-[var(--text-muted)]">{statusMessage}</p>
          )}
          <details className="rounded-xl border border-[var(--line)] text-sm">
            <summary className="cursor-pointer px-3 py-3 font-medium">
              {thai ? "รายละเอียดการประมวลผล" : "Processing details"}
            </summary>
            <ol className="divide-y divide-[var(--line)] px-3">
              {PIPELINE_STAGES.map(({ id, name, desc, icon: Icon }) => {
                const done = completedStages.includes(id) || ready;
                const active = currentStage === id && !done;
                return (
                  <li key={id} className="flex items-start gap-2 py-3">
                    <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-[var(--text-muted)]" />
                    <div className="min-w-0 flex-1 space-y-1">
                      <p className="font-medium">{name}</p>
                      <p className="text-xs text-[var(--text-muted)]">{desc}</p>
                      {active && typeof stageDetails.sub_percent === "number" && (
                        <p className="font-mono text-xs">{Math.round(stageDetails.sub_percent)}%</p>
                      )}
                    </div>
                    <span className={`text-xs ${active || done ? "text-[var(--accent)]" : "text-[var(--text-muted)]"}`}>
                      {done ? (thai ? "เสร็จ" : "Done") : active ? (thai ? "กำลังทำ" : "Active") : (thai ? "รอ" : "Waiting")}
                    </span>
                  </li>
                );
              })}
            </ol>
            {Object.entries(stageDetails).some(([, v]) => typeof v === "number") && (
              <dl className="flex flex-wrap gap-2 border-t border-[var(--line)] p-3 text-xs text-[var(--text-muted)]">
                {Object.entries(stageDetails).map(([key, value]) =>
                  typeof value === "number" && Number.isFinite(value) ? (
                    <div key={key} className="flex flex-wrap gap-1 rounded bg-[var(--bg)] px-2 py-1">
                      <dt>{key.replace(/_/g, " ")}:</dt>
                      <dd className="font-mono">{value.toLocaleString()}</dd>
                    </div>
                  ) : null
                )}
              </dl>
            )}
          </details>
          <p className="text-xs leading-relaxed text-[var(--text-muted)]">
            {thai ? "เริ่มค้นหาได้เมื่อสร้างดัชนีเสร็จ ระบบจะประมวลผลส่วนที่เหลือในเบื้องหลัง" : "Search becomes available after indexing. Other processing continues in the background."}
          </p>
        </div>
      )}
      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-700 dark:text-red-300">
          <AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
          <div className="min-w-0">
            {fileName && <p className="font-semibold">{fileName}</p>}
            <p>{error}</p>
          </div>
        </div>
      )}
    </div>
  );
};
