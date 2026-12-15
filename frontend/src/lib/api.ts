import axios from "axios";
import {
  VideoMetadata,
  VideoKeyframeItem,
  SearchResponse,
  VideoQAResult,
  UploadResponse,
  ProgressStatus,
  ClipExportResponse,
  SystemTelemetry,
  CaptionStatus,
  SceneCaptionItem,
  KinematicEventItem,
  TriageAlertItem,
  TriageAlertsResponse,
  AlertScope,
  AlertReviewDecision,
  AlertReviewEntry,
  ServerAlertReview,
} from "./types";

export type {
  VideoMetadata,
  VideoKeyframeItem,
  VideoQAResult,
  UploadResponse,
  ProgressStatus,
  ClipExportResponse,
  SystemTelemetry,
  CaptionStatus,
  SceneCaptionItem,
  KinematicEventItem,
  TriageAlertItem,
  TriageAlertsResponse,
  AlertScope,
  AlertReviewDecision,
  AlertReviewEntry,
};


function normalizeReview(raw: any): AlertReviewEntry | null {
  if (!raw || typeof raw !== "object") return null;
  const status = raw.status as AlertReviewDecision | undefined;
  if (!status) return null;
  return {
    status,
    note: String(raw.note || ""),
    updatedAt: String(raw.updatedAt || raw.updated_at || ""),
  };
}

function normalizeTriageResponse(data: any): TriageAlertsResponse {
  const alerts = Array.isArray(data?.alerts)
    ? data.alerts.map((item: any) => ({
        ...item,
        review: normalizeReview(item?.review),
      }))
    : [];
  return {
    ...data,
    alerts,
  };
}


const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const api = axios.create({
  baseURL: `${API_BASE_URL}/api/v1`,
  headers: {
    "Content-Type": "application/json",
  },
});

export const apiClient = {
  // 1. Video List
  async getVideos(): Promise<VideoMetadata[]> {
    const res = await api.get<VideoMetadata[]>("/videos/list");
    return res.data;
  },

  // 2. Upload Video
  async uploadVideo(file: File): Promise<UploadResponse> {
    const formData = new FormData();
    formData.append("file", file);
    const res = await api.post<UploadResponse>("/videos/upload", formData, {
      headers: {
        "Content-Type": undefined,
      },
    });
    return res.data;
  },

  // 3. Progress Status (HTTP Polling fallback)
  async getProgressStatus(videoId: string): Promise<ProgressStatus> {
    const res = await api.get<ProgressStatus>(`/progress/${videoId}/status`);
    return res.data;
  },

  async getCaptionStatus(videoId: string): Promise<CaptionStatus> {
    const res = await api.get<CaptionStatus>(`/videos/${videoId}/caption-status`);
    return res.data;
  },

  async rebuildCaptions(videoId: string, maxFrames: number = 8, force: boolean = true): Promise<any> {
    const res = await api.post(`/videos/${videoId}/captions/rebuild`, null, {
      params: { max_frames: maxFrames, force },
    });
    return res.data;
  },

  async cancelCaptions(videoId: string): Promise<any> {
    const res = await api.post(`/videos/${videoId}/captions/cancel`);
    return res.data;
  },

  async getVideoScenes(videoId: string): Promise<SceneCaptionItem[]> {
    const res = await api.get<SceneCaptionItem[]>(`/videos/${videoId}/scenes`);
    return res.data;
  },

  async getTriageAlerts(
    videoId: string,
    params?: {
      minRisk?: number;
      onlyHighRisk?: boolean;
      actionTag?: string;
      confirmedOnly?: boolean;
    },
    signal?: AbortSignal
  ): Promise<TriageAlertsResponse> {
    const queryParams: Record<string, string | number | boolean> = {};
    if (params?.minRisk !== undefined) queryParams.min_risk = params.minRisk;
    if (params?.onlyHighRisk !== undefined) queryParams.only_high_risk = params.onlyHighRisk;
    if (params?.actionTag && params.actionTag !== "all") queryParams.action_tag = params.actionTag;
    if (params?.confirmedOnly !== undefined) queryParams.confirmed_only = params.confirmedOnly;
    const res = await api.get<TriageAlertsResponse>(`/videos/${encodeURIComponent(videoId)}/triage-alerts`, {
      params: queryParams,
      signal,
    });
    return normalizeTriageResponse(res.data);
  },

  async getAllTriageAlerts(
    params?: {
      minRisk?: number;
      onlyHighRisk?: boolean;
      actionTag?: string;
      confirmedOnly?: boolean;
      limit?: number;
    },
    signal?: AbortSignal
  ): Promise<TriageAlertsResponse> {
    const queryParams: Record<string, string | number | boolean> = {};
    if (params?.minRisk !== undefined) queryParams.min_risk = params.minRisk;
    if (params?.onlyHighRisk !== undefined) queryParams.only_high_risk = params.onlyHighRisk;
    if (params?.actionTag && params.actionTag !== "all") queryParams.action_tag = params.actionTag;
    if (params?.confirmedOnly !== undefined) queryParams.confirmed_only = params.confirmedOnly;
    if (params?.limit !== undefined) queryParams.limit = params.limit;
    const res = await api.get<TriageAlertsResponse>(`/videos/triage-alerts`, {
      params: queryParams,
      signal,
    });
    return normalizeTriageResponse(res.data);
  },

  async saveTriageReview(
    videoId: string,
    sceneId: string,
    status: AlertReviewDecision,
    note: string
  ): Promise<AlertReviewEntry> {
    const res = await api.put<{ status: string; review: ServerAlertReview }>(
      `/videos/${encodeURIComponent(videoId)}/triage-alerts/${encodeURIComponent(sceneId)}/review`,
      { status, note }
    );
    return (
      normalizeReview(res.data?.review) || {
        status,
        note,
        updatedAt: new Date().toISOString(),
      }
    );
  },

  // 4. Moment Search
  async searchMoments(
    query: string,
    videoId: string,
    topK: number = 5,
    profile: "fast" | "accurate" = "fast",
    signal?: AbortSignal,
    scope: "video" | "all" = "video"
  ): Promise<SearchResponse> {
    const res = await api.post<SearchResponse>("/search/moment", {
      query,
      video_id: videoId || null,
      top_k: topK,
      profile,
      scope,
    }, { signal });
    return res.data;
  },

  // 5. Video-RAG QA
  async chatWithVideo(
    videoId: string,
    question: string
  ): Promise<VideoQAResult> {
    const res = await api.post<VideoQAResult>("/rag/chat", {
      video_id: videoId,
      question,
    });
    return res.data;
  },

  // 6. Export / Cut Highlight Clip
  async exportClip(
    videoId: string,
    tStart: number,
    tEnd: number
  ): Promise<ClipExportResponse> {
    const res = await api.post<ClipExportResponse>(
      `/videos/${videoId}/cut-clip`,
      null,
      {
        params: {
          t_start: tStart,
          t_end: tEnd,
        },
      }
    );
    return res.data;
  },

  // 7. Video Stream URL helper
  getVideoStreamUrl(videoId: string): string {
    return `${API_BASE_URL}/api/v1/videos/${videoId}/stream`;
  },

  getDownloadUrl(downloadUrl: string): string {
    return downloadUrl.startsWith("http") ? downloadUrl : `${API_BASE_URL}${downloadUrl}`;
  },

  // 8. Keyframe Preview URL helper
  getFramePreviewUrl(framePath: string): string {
    if (framePath.startsWith("/api/v1/events/")) return `${API_BASE_URL}${framePath}`;
    return `${API_BASE_URL}/api/v1/videos/frame-preview?path=${encodeURIComponent(
      framePath
    )}`;
  },

  // 9. Delete Video & Data
  async deleteVideo(videoId: string): Promise<{ status: string; message: string; deleted_id: string }> {
    const res = await api.delete<{ status: string; message: string; deleted_id: string }>(`/videos/${videoId}`);
    return res.data;
  },

  // 10. Developer Panel System Telemetry
  async getSystemTelemetry(): Promise<SystemTelemetry> {
    const res = await api.get<SystemTelemetry>("/system/telemetry");
    return res.data;
  },

  // 11. Keyframes List for Timeline Scrubber Tooltip
  async getVideoKeyframes(videoId: string): Promise<VideoKeyframeItem[]> {
    const res = await api.get<VideoKeyframeItem[]>(`/videos/${videoId}/keyframes`);
    return res.data;
  },

  async getGroundingTrack(trackId: string, timestamp?: number): Promise<{
    timestamp: number;
    concept: string;
    bbox_xyxy: number[];
    score: number;
    mask_rle: { size?: number[]; counts?: number[]; order?: string };
    frame_width: number;
    frame_height: number;
  }> {
    const query = timestamp == null ? "" : `?timestamp=${encodeURIComponent(timestamp)}`;
    const res = await api.get(`/grounding/track/${encodeURIComponent(trackId)}${query}`);
    return res.data;
  },
};



