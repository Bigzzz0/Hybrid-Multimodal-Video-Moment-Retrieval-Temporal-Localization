"use client";

import React, { useRef, useEffect, useState, useCallback } from "react";
import { MomentItem, VideoKeyframeItem, DragHandleState, TimelineZoomState } from "@/lib/types";
import { apiClient } from "@/lib/api";
import { Sparkles, Activity, ZoomIn } from "lucide-react";
import { useLanguage } from "@/lib/language";

function drawRoundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  if (w <= 0 || h <= 0) return;
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, radius);
  } else {
    ctx.rect(x, y, w, h);
  }
}

interface TimelineHeatmapProps {
  showChart?: boolean;
  heatmapData: number[]; // values [0.0 - 1.0]
  heatmapLabel?: string;
  heatmapTone?: "relevance" | "risk";
  motionData?: number[]; // pixel motion values
  duration: number;
  currentTime: number;
  highlightInterval?: [number, number] | null;
  moments?: MomentItem[];
  keyframeRecords?: VideoKeyframeItem[];
  onSeek: (time: number) => void;
  onBoundaryChange?: (newStart: number, newEnd: number) => void;
}

interface HoverState {
  isActive: boolean;
  x: number;
  hoverTime: number;
  score: number;
  frameUrl: string | null;
}

export const TimelineHeatmap: React.FC<TimelineHeatmapProps> = ({
  showChart = true,
  heatmapData,
  heatmapLabel,
  heatmapTone = "relevance",
  motionData = [],
  duration,
  currentTime,
  highlightInterval,
  moments = [],
  keyframeRecords = [],
  onSeek,
  onBoundaryChange,
}) => {
  const { language } = useLanguage();
  const minSpan = highlightInterval ? Math.min(0.5, Math.max(0, highlightInterval[1] - highlightInterval[0])) : 0.5;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const [zoom, setZoom] = useState<TimelineZoomState>({ scale: 1.0, scrollOffsetSec: 0 });
  const [showMotionLayer, setShowMotionLayer] = useState(false);
  const [isDarkMode, setIsDarkMode] = useState(false);

  const visibleDuration = duration / zoom.scale;
  // Recenter only once the playhead leaves the visible window, keeping markers
  // stationary while the user edits a boundary or plays through a close-up.
  useEffect(() => {
    if (zoom.scale === 1 || duration <= 0) return;
    const end = zoom.scrollOffsetSec + visibleDuration;
    if (currentTime < zoom.scrollOffsetSec || currentTime > end || end > duration + 0.001) {
      const offset = Math.max(0, Math.min(duration - visibleDuration, currentTime - visibleDuration / 2));
      if (offset !== zoom.scrollOffsetSec) setZoom({ scale: zoom.scale, scrollOffsetSec: offset });
    }
  }, [zoom, visibleDuration, duration, currentTime]);

  // Detect and observe theme switching (Light / Dark)
  useEffect(() => {
    const updateTheme = () => {
      setIsDarkMode(document.documentElement.classList.contains("dark"));
    };
    updateTheme();

    const observer = new MutationObserver(() => {
      updateTheme();
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  const [hoverState, setHoverState] = useState<HoverState>({
    isActive: false,
    x: 0,
    hoverTime: 0,
    score: 0,
    frameUrl: null,
  });

  const [brokenHoverUrls, setBrokenHoverUrls] = useState<Set<string>>(new Set());

  const [dragState, setDragState] = useState<DragHandleState>({
    isDragging: false,
    handleType: null,
    initialX: 0,
    initialInterval: [0, 0],
  });

  // Convert Time (seconds) to Canvas Coordinate X
  const timeToX = useCallback(
    (timeSec: number, width: number): number => {
      if (duration <= 0) return 0;
      const visibleDuration = duration / zoom.scale;
      const relSec = timeSec - zoom.scrollOffsetSec;
      return (relSec / visibleDuration) * width;
    },
    [duration, zoom]
  );

  // Convert Canvas Coordinate X to Time (seconds)
  const xToTime = useCallback(
    (x: number, width: number): number => {
      if (width <= 0 || duration <= 0) return 0;
      const visibleDuration = duration / zoom.scale;
      const rawTime = zoom.scrollOffsetSec + (x / width) * visibleDuration;
      return Math.max(0, Math.min(duration, rawTime));
    },
    [duration, zoom]
  );

  // Render Theme-Adaptive Spline Waveform Heatmap
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !showChart) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = rect.width;
    const height = 48; // Canvas height in CSS pixels

    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Color theme values
    const canvasBg = isDarkMode ? "#141A22" : "#F4F6F9";
    const gridLine = isDarkMode ? "rgba(255, 255, 255, 0.08)" : "rgba(0, 0, 0, 0.06)";
    const splineColor = isDarkMode ? "#5CA9FF" : "#0A63C9";
    const playheadColor = isDarkMode ? "#FFFFFF" : "#12171F";
    const kfTickColor = isDarkMode ? "rgba(255, 255, 255, 0.25)" : "rgba(0, 0, 0, 0.2)";

    // 1. Clear & fill background according to current theme
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = canvasBg;
    ctx.fillRect(0, 0, width, height);

    // 2. Subtle Baseline Grid Rule
    ctx.strokeStyle = gridLine;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height - 1);
    ctx.lineTo(width, height - 1);
    ctx.stroke();

    const hasHeatmap = Boolean(heatmapData && heatmapData.length > 0 && duration > 0);

    if (!hasHeatmap) {
      // 1. Sleek Video Playback Scrubber Track (visible when not searched yet)
      const trackY = 18;
      const trackHeight = 10;
      const playheadX = duration > 0 ? Math.max(0, Math.min(width, timeToX(currentTime, width))) : 0;

      // Track background
      ctx.fillStyle = isDarkMode ? "rgba(255, 255, 255, 0.08)" : "rgba(0, 0, 0, 0.06)";
      drawRoundRect(ctx, 0, trackY, width, trackHeight, 5);
      ctx.fill();

      // Played progress fill bar with vibrant cyan/blue gradient
      if (playheadX > 0) {
        const progGradient = ctx.createLinearGradient(0, 0, Math.max(width, 1), 0);
        progGradient.addColorStop(0, "#00D2B4");
        progGradient.addColorStop(0.5, "#38bdf8");
        progGradient.addColorStop(1, "#2563eb");
        ctx.fillStyle = progGradient;
        drawRoundRect(ctx, 0, trackY, playheadX, trackHeight, 5);
        ctx.fill();
      }

      // Subtle dashed guide line at the top
      ctx.strokeStyle = isDarkMode ? "rgba(92, 169, 255, 0.25)" : "rgba(10, 99, 201, 0.2)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, 8);
      ctx.lineTo(width, 8);
      ctx.stroke();
      ctx.setLineDash([]);

      // Keyframe tick marks along the track
      if (keyframeRecords && keyframeRecords.length > 0) {
        ctx.fillStyle = isDarkMode ? "rgba(255, 255, 255, 0.45)" : "rgba(0, 0, 0, 0.35)";
        for (const kf of keyframeRecords) {
          const kx = timeToX(kf.timestamp, width);
          if (kx >= 0 && kx <= width) {
            ctx.fillRect(kx - 0.5, trackY - 2, 1, trackHeight + 4);
          }
        }
      }

    } else {
      const n = heatmapData.length;
      // Apply the same time transform to curves, selection, pins and playhead.
      const stepSec = duration / Math.max(1, n - 1);

      // 3. Optional Pixel Motion Energy Curve
      if (showMotionLayer && motionData && motionData.length > 0) {
        const motStep = duration / Math.max(1, motionData.length - 1);
        ctx.beginPath();
        for (let i = 0; i < motionData.length; i++) {
          const motVal = Math.max(0, Math.min(1.0, motionData[i] || 0));
          const mx = timeToX(i * motStep, width);
          const my = height - (motVal * (height - 8));
          if (i === 0) ctx.moveTo(mx, my);
          else ctx.lineTo(mx, my);
        }
        ctx.strokeStyle = "rgba(245, 158, 11, 0.7)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // 4. Semantic Relevance Spline Points
      const points: { x: number; y: number; val: number }[] = [];
      for (let i = 0; i < n; i++) {
        const rawVal = heatmapData[i] || 0;
        const val = Math.max(0.04, Math.min(1.0, rawVal));
        const x = timeToX(i * stepSec, width);
        const y = height - (val * (height - 8));
        points.push({ x, y, val });
      }

      // 5. Draw Area Gradient with Cubic Bezier Spline
      const areaGradient = ctx.createLinearGradient(0, 0, 0, height);
      if (heatmapTone === "risk") {
        areaGradient.addColorStop(0, isDarkMode ? "rgba(244, 63, 94, 0.45)" : "rgba(225, 29, 72, 0.35)");
        areaGradient.addColorStop(0.5, isDarkMode ? "rgba(245, 158, 11, 0.20)" : "rgba(217, 119, 6, 0.16)");
        areaGradient.addColorStop(1, "rgba(245, 158, 11, 0.01)");
      } else if (isDarkMode) {
        areaGradient.addColorStop(0, "rgba(92, 169, 255, 0.40)");
        areaGradient.addColorStop(0.5, "rgba(92, 169, 255, 0.15)");
        areaGradient.addColorStop(1, "rgba(92, 169, 255, 0.01)");
      } else {
        areaGradient.addColorStop(0, "rgba(10, 99, 201, 0.35)");
        areaGradient.addColorStop(0.5, "rgba(10, 99, 201, 0.12)");
        areaGradient.addColorStop(1, "rgba(10, 99, 201, 0.01)");
      }

      ctx.beginPath();
      ctx.moveTo(points[0].x, height);
      ctx.lineTo(points[0].x, points[0].y);

      for (let i = 0; i < points.length - 1; i++) {
        const p0 = points[i];
        const p1 = points[i + 1];
        const cpx1 = p0.x + (p1.x - p0.x) / 2.2;
        const cpy1 = p0.y;
        const cpx2 = p0.x + (p1.x - p0.x) / 2.2;
        const cpy2 = p1.y;
        ctx.bezierCurveTo(cpx1, cpy1, cpx2, cpy2, p1.x, p1.y);
      }

      ctx.lineTo(points[n - 1].x, height);
      ctx.closePath();
      ctx.fillStyle = areaGradient;
      ctx.fill();

      // 6. Draw Spline Stroke
      ctx.beginPath();
      ctx.moveTo(points[0].x, points[0].y);
      for (let i = 0; i < points.length - 1; i++) {
        const p0 = points[i];
        const p1 = points[i + 1];
        const cpx1 = p0.x + (p1.x - p0.x) / 2.2;
        const cpy1 = p0.y;
        const cpx2 = p0.x + (p1.x - p0.x) / 2.2;
        const cpy2 = p1.y;
        ctx.bezierCurveTo(cpx1, cpy1, cpx2, cpy2, p1.x, p1.y);
      }
      const activeStrokeColor = heatmapTone === "risk" ? (isDarkMode ? "#fb7185" : "#e11d48") : splineColor;
      ctx.strokeStyle = activeStrokeColor;
      ctx.lineWidth = 2.2;
      ctx.shadowColor = activeStrokeColor;
      ctx.shadowBlur = isDarkMode ? 6 : 2;
      ctx.stroke();
      ctx.shadowBlur = 0; // reset glow

      // 7. Keyframe Position Ticks (Bottom Notch Marks)
      if (keyframeRecords && keyframeRecords.length > 0) {
        ctx.fillStyle = kfTickColor;
        for (const kf of keyframeRecords) {
          const kx = timeToX(kf.timestamp, width);
          if (kx >= 0 && kx <= width) {
            ctx.fillRect(kx - 0.5, height - 4, 1, 4);
          }
        }
      }
    }

    // 8. Highlight Interval with Interactive Drag Handles
    if (highlightInterval && duration > 0) {
      const [ts, te] = highlightInterval;
      const x1 = timeToX(ts, width);
      const x2 = timeToX(te, width);
      const w = Math.max(6, x2 - x1);

      // Translucent event fill
      ctx.fillStyle = isDarkMode ? "rgba(92, 169, 255, 0.22)" : "rgba(10, 99, 201, 0.16)";
      ctx.fillRect(x1, 0, w, height);

      // Border outline
      ctx.strokeStyle = splineColor;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1, 0, w, height);

      // Start Handle (Left Bracket)
      ctx.fillStyle = splineColor;
      ctx.fillRect(x1 - 2, 0, 4, height);
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x1, height / 2, 3, 0, Math.PI * 2);
      ctx.fill();

      // End Handle (Right Bracket)
      ctx.fillStyle = splineColor;
      ctx.fillRect(x2 - 2, 0, 4, height);
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x2, height / 2, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 9. Playhead Needle & Scrubber Marker (Always drawn!)
    if (duration > 0) {
      const playheadX = Math.max(0, Math.min(width, timeToX(currentTime, width)));
      const isPlayheadDark = isDarkMode;

      // Glow & Vertical Needle Line
      ctx.strokeStyle = isPlayheadDark ? "#38bdf8" : "#0284c7";
      ctx.lineWidth = 2.5;
      ctx.shadowColor = isPlayheadDark ? "rgba(56, 189, 248, 0.9)" : "rgba(2, 132, 199, 0.6)";
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.moveTo(playheadX, 0);
      ctx.lineTo(playheadX, height);
      ctx.stroke();
      ctx.shadowBlur = 0;

      // Top Needle Knob
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = isPlayheadDark ? "#38bdf8" : "#0284c7";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(playheadX, 5, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Center Knob on Scrubber Track if no heatmap
      if (!hasHeatmap) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = isPlayheadDark ? "#38bdf8" : "#0284c7";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(playheadX, 23, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      // Bottom Anchor Knob
      ctx.fillStyle = isPlayheadDark ? "#38bdf8" : "#0284c7";
      ctx.beginPath();
      ctx.arc(playheadX, height - 4, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 10. Hover Scrubbing Line
    if (hoverState.isActive && hoverState.x >= 0 && hoverState.x <= width) {
      ctx.strokeStyle = isDarkMode ? "rgba(255, 255, 255, 0.6)" : "rgba(0, 0, 0, 0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverState.x, 0);
      ctx.lineTo(hoverState.x, height);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [
    showChart,
    heatmapTone,
    heatmapData,
    motionData,
    duration,
    currentTime,
    highlightInterval,
    zoom,
    showMotionLayer,
    keyframeRecords,
    timeToX,
    isDarkMode,
    hoverState.isActive,
    hoverState.x,
    language,
  ]);

  // Mouse Move Listener
  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      const canvas = canvasRef.current;
      if (!canvas || duration <= 0) return;

      const rect = canvas.getBoundingClientRect();
      const clientX = e.clientX - rect.left;
      const hoverTime = xToTime(clientX, rect.width);

      if (dragState.isDragging && onBoundaryChange && highlightInterval) {
        const deltaSec = ((e.clientX - dragState.initialX) / rect.width) * (duration / zoom.scale);
        const [initStart, initEnd] = dragState.initialInterval;

        let newStart = initStart;
        let newEnd = initEnd;

        if (dragState.handleType === "start") {
          newStart = Math.max(0, Math.min(initEnd - minSpan, initStart + deltaSec));
        } else if (dragState.handleType === "end") {
          newEnd = Math.min(duration, Math.max(initStart + minSpan, initEnd + deltaSec));
        } else if (dragState.handleType === "middle") {
          const span = initEnd - initStart;
          newStart = Math.max(0, Math.min(duration - span, initStart + deltaSec));
          newEnd = newStart + span;
        }

        for (const kf of keyframeRecords) {
          if (dragState.handleType === "start" && kf.timestamp >= 0 && kf.timestamp <= initEnd - minSpan && Math.abs(kf.timestamp - newStart) <= 0.3) {
            newStart = kf.timestamp;
          }
          if (dragState.handleType === "end" && kf.timestamp >= initStart + minSpan && kf.timestamp <= duration && Math.abs(kf.timestamp - newEnd) <= 0.3) {
            newEnd = kf.timestamp;
          }
        }

        onBoundaryChange(roundTo(newStart, 2), roundTo(newEnd, 2));
        return;
      }

      if (highlightInterval && onBoundaryChange && containerRef.current) {
        const [ts, te] = highlightInterval;
        const x1 = timeToX(ts, rect.width);
        const x2 = timeToX(te, rect.width);

        if (Math.abs(clientX - x1) <= 7 || Math.abs(clientX - x2) <= 7) {
          containerRef.current.style.cursor = "ew-resize";
        } else if (clientX > x1 + 7 && clientX < x2 - 7) {
          containerRef.current.style.cursor = "grab";
        } else {
          containerRef.current.style.cursor = "pointer";
        }
      }

      const sample = Math.round((hoverTime / duration) * (heatmapData.length - 1));
      const score = heatmapData[sample] || 0;

      let nearestFrameUrl: string | null = null;
      if (keyframeRecords.length > 0) {
        let bestDiff = Infinity;
        for (const kf of keyframeRecords) {
          const diff = Math.abs(kf.timestamp - hoverTime);
          if (diff < bestDiff) {
            bestDiff = diff;
            if (kf.frame_path) {
              nearestFrameUrl = apiClient.getFramePreviewUrl(kf.frame_path);
            } else if (kf.thumbnail_url) {
              nearestFrameUrl = apiClient.getDownloadUrl(kf.thumbnail_url);
            } else {
              nearestFrameUrl = null;
            }
          }
        }
      }

      setHoverState({
        isActive: true,
        x: clientX,
        hoverTime,
        score,
        frameUrl: nearestFrameUrl,
      });
    },
    [duration, zoom, dragState, highlightInterval, minSpan, onBoundaryChange, xToTime, timeToX, heatmapData, keyframeRecords]
  );

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || duration <= 0) return;

    const rect = canvas.getBoundingClientRect();
    const clientX = e.clientX - rect.left;
    if (!highlightInterval || !onBoundaryChange) {
      onSeek(xToTime(clientX, rect.width));
      return;
    }
    const [ts, te] = highlightInterval;
    const x1 = timeToX(ts, rect.width);
    const x2 = timeToX(te, rect.width);

    if (Math.abs(clientX - x1) <= 7) {
      setDragState({
        isDragging: true,
        handleType: "start",
        initialX: e.clientX,
        initialInterval: [ts, te],
      });
    } else if (Math.abs(clientX - x2) <= 7) {
      setDragState({
        isDragging: true,
        handleType: "end",
        initialX: e.clientX,
        initialInterval: [ts, te],
      });
    } else if (clientX > x1 + 7 && clientX < x2 - 7) {
      setDragState({
        isDragging: true,
        handleType: "middle",
        initialX: e.clientX,
        initialInterval: [ts, te],
      });
    } else {
      const clickTime = xToTime(clientX, rect.width);
      onSeek(clickTime);
    }
  };

  const handleMouseUp = () => {
    if (dragState.isDragging) {
      setDragState((prev) => ({ ...prev, isDragging: false, handleType: null }));
    }
  };

  useEffect(() => {
    const handleGlobalMouseUp = () => {
      if (dragState.isDragging) {
        setDragState((prev) => ({ ...prev, isDragging: false, handleType: null }));
      }
    };
    window.addEventListener("mouseup", handleGlobalMouseUp);
    return () => window.removeEventListener("mouseup", handleGlobalMouseUp);
  }, [dragState.isDragging]);

  const handleMouseLeave = () => {
    if (!dragState.isDragging) {
      setHoverState((prev) => ({ ...prev, isActive: false }));
    }
  };

  const peakScore = heatmapData.length > 0 ? Math.max(...heatmapData) : 0;

  const formatSeconds = (sec: number) => {
    const hundredths = Math.round(Math.max(0, sec) * 100);
    const m = Math.floor(hundredths / 6000);
    const s = ((hundredths % 6000) / 100).toFixed(2);
    return `${m.toString().padStart(2, "0")}:${s.padStart(5, "0")}`;
  };

  const handleZoom = (level: number) => {
    setZoom({
      scale: level,
      scrollOffsetSec: level === 1.0 ? 0 : Math.max(0, Math.min(duration - duration / level, currentTime - (duration / level) / 2)),
    });
  };

  return (
    <div className="relative w-full min-w-0 select-none space-y-1.5" ref={containerRef}>
      {showChart && (
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-xs">
          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
            <span className={`h-2 w-2 shrink-0 rounded-full ${heatmapTone === "risk" ? "bg-rose-500" : "bg-[var(--accent)]"}`} />
            <span className="font-semibold text-[var(--text)]">
              {heatmapData.length
                ? heatmapLabel || (heatmapTone === "risk"
                  ? (language === "th" ? "กราฟความเสี่ยง" : "Anomaly risk")
                  : (language === "th" ? "ความตรงกับคำค้น" : "Search relevance"))
                : (language === "th" ? "ไทม์ไลน์" : "Playback timeline")}
            </span>
            {peakScore > 0 && (
              <span
                title={language === "th" ? "ค่าสูงสุดหลังปรับสเกล ไม่ใช่ค่าความมั่นใจ" : "Normalized peak, not calibrated confidence"}
                className="text-[11px] font-mono font-semibold text-[var(--accent)]"
              >
                {language === "th" ? "สูงสุด" : "Peak"} {peakScore.toFixed(2)}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            {motionData.length > 0 && heatmapData.length > 0 && (
              <button
                type="button"
                onClick={() => setShowMotionLayer(!showMotionLayer)}
                aria-pressed={showMotionLayer}
                className={`flex min-h-11 items-center gap-1 rounded-lg border px-2 ${showMotionLayer
                  ? "border-amber-500/40 bg-amber-500/15 text-amber-600 dark:text-amber-400"
                  : "border-[var(--line)] text-[var(--muted)]"}`}
              >
                <Activity className="h-4 w-4" />
                {language === "th" ? "การเคลื่อนไหว" : "Motion"}
              </button>
            )}
            <label className="flex items-center gap-1 rounded-xl border border-[var(--line)] pl-2.5 pr-1 text-[var(--text)]">
              <ZoomIn className="h-4 w-4 text-[var(--text-muted)]" aria-hidden="true" />
              {language === "th" ? "ซูม" : "Zoom"}
              <select
                value={zoom.scale}
                aria-label={language === "th" ? "ซูมไทม์ไลน์" : "Timeline zoom"}
                onChange={(event) => handleZoom(Number(event.target.value))}
                className="h-11 cursor-pointer rounded-lg bg-[var(--panel)] font-mono font-semibold text-[var(--accent)]"
              >
                {[1, 2, 4].map((level) => <option key={level} value={level}>{level}×</option>)}
              </select>
            </label>
          </div>
        </div>
      )}
      {showChart && zoom.scale > 1 && (
        <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)]">
          <span>{formatSeconds(zoom.scrollOffsetSec)}</span>
          <span>{formatSeconds(zoom.scrollOffsetSec + visibleDuration)}</span>
        </div>
      )}

      {/* Top-K Moment Anchor Pins Layer */}
      {showChart && moments.length > 0 && duration > 0 && (
        <div className="relative w-full h-8">
          {moments.map((m, idx) => {
            if (m.t_end < zoom.scrollOffsetSec || m.t_start > zoom.scrollOffsetSec + visibleDuration) return null;
            const wWidth = containerRef.current?.clientWidth || 500;
            const leftPct = Math.max(0, Math.min(100, (timeToX(m.t_start, wWidth) / wWidth) * 100));
            const rightPct = Math.max(leftPct, Math.min(100, (timeToX(m.t_end, wWidth) / wWidth) * 100));
            const pct = Math.max(2, Math.min(98, (leftPct + rightPct) / 2));

            const key = `${m.occurrence_index ?? 0}:${m.t_start}:${m.t_end}`;
            return (
              <React.Fragment key={key}>
                <span
                  aria-hidden="true"
                  className="absolute top-3 h-1 rounded-full bg-[var(--accent)]/60"
                  style={{ left: `${leftPct}%`, width: `${Math.max(0.5, rightPct - leftPct)}%` }}
                />
                <button
                  type="button"
                  onClick={() => onSeek(m.t_start)}
                  style={{ left: `clamp(1.2rem, ${pct}%, calc(100% - 1.2rem))` }}
                  aria-label={`${language === "th" ? "ไปยังเหตุการณ์" : "Jump to event"} #${idx + 1} (${formatSeconds(m.t_start)} – ${formatSeconds(m.t_end)})`}
                  title={`${formatSeconds(m.t_start)} – ${formatSeconds(m.t_end)}`}
                  className="absolute -translate-x-1/2 top-0 h-8 px-2 py-0.5 rounded-full bg-[var(--panel)] hover:bg-[var(--bg)] border border-[var(--accent)] text-[10px] font-mono font-bold text-[var(--accent)] shadow-sm hover:scale-105 transition-all flex items-center gap-1 z-20"
                >
                  <Sparkles className="w-2.5 h-2.5 text-[var(--accent)]" />
                  <span>#{idx + 1}</span>
                </button>
              </React.Fragment>
            );
          })}
        </div>
      )}

      {/* Canvas Timeline Viewport with Hover Engine & Drag Handles */}
      <div
        hidden={!showChart}
        className="relative w-full rounded-xl overflow-visible group"
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onMouseDown={handleMouseDown}
        onMouseUp={handleMouseUp}
      >
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="w-full h-12 rounded-xl border border-[var(--line)] shadow-inner transition-colors"
        />

        {/* Live Hover Scrubbing Tooltip with Frame Thumbnail Preview */}
        {hoverState.isActive && (
          <div
            className="absolute -top-28 pointer-events-none z-30 transition-opacity duration-150 animate-in fade-in"
            style={{
              left: `${Math.max(64, Math.min((containerRef.current?.clientWidth || 600) - 64, hoverState.x))}px`,
              transform: "translateX(-50%)",
            }}
          >
            <div className="p-1.5 rounded-xl flex flex-col items-center gap-1 shadow-xl bg-[var(--panel)] border border-[var(--line)] w-28 text-center">
              {hoverState.frameUrl && !brokenHoverUrls.has(hoverState.frameUrl) ? (
                <div className="w-full h-14 rounded-lg overflow-hidden bg-black border border-[var(--line)] relative">
                  <img
                    src={hoverState.frameUrl}
                    alt="Keyframe Preview"
                    className="w-full h-full object-cover"
                    loading="eager"
                    onError={() => {
                      if (hoverState.frameUrl) {
                        setBrokenHoverUrls((prev) => new Set(prev).add(hoverState.frameUrl!));
                      }
                    }}
                  />
                  {hoverState.score > 0 && (
                    <span className="absolute bottom-0.5 right-0.5 text-[9px] font-mono font-bold bg-black/80 px-1 py-0.2 rounded text-white">
                      {hoverState.score.toFixed(2)}
                    </span>
                  )}
                </div>
              ) : (
                <div className="w-full h-14 rounded-lg bg-[var(--bg)] flex items-center justify-center text-[10px] text-[var(--muted)] font-mono">
                  {language === "th" ? "ไม่มีภาพตัวอย่าง" : "No thumbnail"}
                </div>
              )}
              <span className="font-mono text-[11px] font-bold text-[var(--text)] tracking-wider">
                {formatSeconds(hoverState.hoverTime)}
              </span>
            </div>
            {/* Tooltip caret arrow */}
            <div className="w-2.5 h-2.5 bg-[var(--panel)] border-r border-b border-[var(--line)] rotate-45 mx-auto -mt-1" />
          </div>
        )}
      </div>

      {duration > 0 && Number.isFinite(duration) && (
        <div className="space-y-2 rounded-xl border border-[var(--line)] bg-[var(--bg)] px-3 py-2"
          onKeyDown={(event) => event.stopPropagation()}>
          <label className="block text-xs font-semibold text-[var(--text)]">
            <span className="flex items-center justify-between gap-1">
              {language === "th" ? "เลื่อนไปยังเวลาในวิดีโอ" : "Seek through video"}
              <span aria-hidden="true" className="font-mono text-[var(--accent)]">{formatSeconds(currentTime)}</span>
            </span>
            <input
              type="range"
              min={0}
              max={duration}
              step={0.01}
              value={Math.min(duration, Math.max(0, currentTime))}
              aria-valuetext={formatSeconds(currentTime)}
              onChange={(event) => onSeek(event.currentTarget.valueAsNumber)}
              className="block h-11 w-full cursor-pointer accent-[var(--accent)]"
            />
          </label>
          {highlightInterval && onBoundaryChange && (
            <fieldset className="min-w-0 space-y-1">
              <legend className="text-xs font-semibold text-[var(--text)]">
                {language === "th" ? "ปรับขอบเขตคลิป" : "Adjust clip boundaries"}
              </legend>
              <div className="grid gap-x-4 sm:grid-cols-2">
                <label className="block min-w-0 text-xs text-[var(--text-muted)]">
                  <span className="flex justify-between gap-2">
                    {language === "th" ? "เริ่มคลิป" : "Clip start"}
                    <span className="font-mono">{formatSeconds(highlightInterval[0])}</span>
                  </span>
                  <input
                    type="range" min={0}
                    max={Math.max(0, highlightInterval[1] - minSpan)}
                    step={0.01} value={highlightInterval[0]}
                    aria-valuetext={formatSeconds(highlightInterval[0])}
                    onChange={(event) => onBoundaryChange(event.currentTarget.valueAsNumber, highlightInterval[1])}
                    className="block h-11 w-full cursor-pointer accent-[var(--accent)]"
                  />
                </label>
                <label className="block min-w-0 text-xs text-[var(--text-muted)]">
                  <span className="flex justify-between gap-2">
                    {language === "th" ? "จบคลิป" : "Clip end"}
                    <span className="font-mono">{formatSeconds(highlightInterval[1])}</span>
                  </span>
                  <input
                    type="range" min={Math.min(duration, highlightInterval[0] + minSpan)}
                    max={duration} step={0.01} value={highlightInterval[1]}
                    aria-valuetext={formatSeconds(highlightInterval[1])}
                    onChange={(event) => onBoundaryChange(highlightInterval[0], event.currentTarget.valueAsNumber)}
                    className="block h-11 w-full cursor-pointer accent-[var(--accent)]"
                  />
                </label>
              </div>
            </fieldset>
          )}
        </div>
      )}

      {/* Drag Instruction Cue */}
      {highlightInterval && (
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-1 font-mono text-[10px] text-[var(--muted)]">
          {showChart && onBoundaryChange && <span className="hidden items-center gap-1 sm:flex">
            <span className="font-semibold text-[var(--accent)]">{language === "th" ? "ลากขอบช่วงเวลา" : "Drag the brackets"}</span>{language === "th" ? "เพื่อปรับจุดเริ่มและจุดจบ" : " to fine-tune the boundary"}
          </span>}
          <span className="text-[var(--text)] font-medium">
            {language === "th" ? "ช่วงที่เลือก:" : "Selected range:"} {highlightInterval[0].toFixed(1)}s - {highlightInterval[1].toFixed(1)}s ({(highlightInterval[1] - highlightInterval[0]).toFixed(1)}s)
          </span>
        </div>
      )}
    </div>
  );
};

function roundTo(val: number, decimals: number = 2): number {
  const factor = Math.pow(10, decimals);
  return Math.round(val * factor) / factor;
}
