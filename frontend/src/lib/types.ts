export interface VideoMetadata {
  id: string;
  filename: string;
  filepath: string;
  duration_sec: number;
  fps: number;
  resolution: string;
  total_frames: number;
  ingestion_phase: string;
  created_at: string;
  visual_index_version?: string | null;
  embedding_model?: string | null;
}

export interface VideoKeyframeItem {
  timestamp: number;
  frame_path: string;
  thumbnail_url: string;
}

export interface ScrubberHoverState {
  isActive: boolean;
  clientX: number;
  relativeRatio: number;
  hoverTime: number;
  scoreAtTime: number;
  nearestFrameUrl: string | null;
}

export interface ActionSuggestionCategory {
  categoryName: string;
  iconName: string;
  badgeColor: string;
  items: {
    labelTh: string;
    labelEn: string;
    query: string;
  }[];
}


export interface MomentItem {
  backend?: "gemma2" | "siglip2";
  modalities?: string[];
  video_id?: string | null;
  video_filename?: string | null;
  evidence?: Record<string, unknown>;
  t_start: number;
  t_end: number;
  score: number;
  preview_frame_path?: string | null;
  caption_preview?: string | null;
  caption_full?: string | null;
  modality_breakdown?: Record<string, number> | null;
  occurrence_index?: number;
  context_t_start?: number | null;
  context_t_end?: number | null;
  grounding_evidence?: GroundingEvidence[];
  verifier_evidence?: VerifierEvidence | null;
}

export interface GroundingEvidence {
  artifact_id?: string;
  track_id: string;
  concept: string;
  t_start: number;
  t_end: number;
  confidence: number;
}

export interface VerifierEvidence {
  event_present: boolean;
  confidence: number;
  reason?: string;
  model_id?: string;
  raw_output?: string;
}

export interface DragHandleState {
  isDragging: boolean;
  handleType: "start" | "end" | "middle" | null;
  initialX: number;
  initialInterval: [number, number];
}

export interface TimelineZoomState {
  scale: number; // 1.0, 2.0, 4.0
  scrollOffsetSec: number;
}

export interface FilterCriteria {
  minConfidence: number; // 0.0 - 1.0
  motionFilter: "all" | "high" | "static";
  minDurationSec: number;
  maxDurationSec: number;
}

export interface SearchResponse {
  backend?: string;
  model_revision?: string;
  dimension?: number;
  accurate_checked?: number;
  query: string;
  video_id: string;
  scope?: "video" | "all";
  searched_videos_count?: number;
  moments: MomentItem[];
  timeline_heatmap: number[];
  heatmaps_by_video?: Record<string, number[]>;
  total_duration: number;
  latency_ms: number;
  top_k: number;
  profile: "fast" | "accurate";
  calibrated: boolean;
  index_version: string;
  warnings: string[];
  strategy_used?: string;
  models_used?: string[];
  stage_latency_ms?: Record<string, number>;
  cache_hits?: Record<string, boolean>;
  cascade_path?: string[];
  models_attempted?: string[];
  stage_status?: Record<string, string>;
  planner_version?: string;
  caption_status?: string;
  caption_model_id?: string | null;
  caption_artifact_version?: string | null;
  caption_fallback_used?: boolean;
  online_verifier_used?: boolean;
  online_verifier_model_id?: string | null;
}

export interface CaptionStatus {
  video_id: string;
  status: "unavailable" | "pending" | "running" | "ready" | "error" | "interrupted" | "cancelled" | string;
  expected_count: number;
  completed_count: number;
  progress_percent?: number;
  fallback_count?: number;
  active_backend: string;
  active_model_id: string;
  fallback_backend: string;
  artifact_version: string;
  current_model?: string;
  current_task?: string;
  cascade_stage?: string;
  worker?: {
    status?: string;
    models?: {
      current_model?: string;
      current_task?: string;
      cascade_stage?: string;
      queue_depth?: number;
    };
  };
  warnings: string[];
}

export interface GroundedMoment {
  t_start: number;
  t_end: number;
  citation_text: string;
  thumbnail_path?: string | null;
}

export interface VideoQAResult {
  question: string;
  answer: string;
  grounded_moments: GroundedMoment[];
  latency_ms: number;
}

export interface UploadResponse {
  status: string;
  video_id: string;
  filename: string;
  message: string;
  websocket_url: string;
  status_url: string;
}

export interface ProgressStatus {
  video_id: string;
  progress: number;
  message: string;
  stage: string;
  phase: string;
  phase1_ready?: boolean;
  details?: Record<string, any>;
}

export interface ClipExportResponse {
  status: string;
  clip_path: string;
  clip_filename: string;
  download_url: string;
}

export interface SystemTelemetry {
  status: string;
  gpu: {
    available: boolean;
    device_name: string;
    device_count: number;
    allocated_vram_mb: number;
    reserved_vram_mb: number;
    total_vram_mb: number;
    compute_capability: string;
  };
  system: {
    cpu_percent: number;
    cpu_count_logical: number;
    cpu_count_physical: number;
    ram_total_gb: number;
    ram_used_gb: number;
    ram_percent: number;
    platform: string;
    python_version: string;
  };
  lancedb: {
    tables: Record<string, number>;
    total_records: number;
    storage_path: string;
  };
  models: Record<string, any>;
  inference_worker?: Record<string, any>;
  recent_logs: string[];
}

export interface SceneCaptionItem {
  scene_id: string;
  scene_index: number;
  t_start: number;
  t_end: number;
  duration_sec: number;
  keyframe_count: number;
  frame_path?: string;
  thumbnail_url: string;
  summary: string;
  structured?: {
    summary?: string;
    objects?: string[];
    attributes?: string[];
    actions?: string[];
    relations?: string[];
    temporal_events?: string[];
    uncertainty?: any;
  };
  caption_status: "ready" | "pending";
}

export interface KinematicEventItem {
  tag: string;
  t_start: number;
  t_end: number;
  peak_timestamp: number;
  confidence: number;
  track_id: number;
  metrics?: Record<string, number>;
}

export type AlertScope = "video" | "all";

export type AlertReviewDecision = "pending" | "confirmed" | "dismissed";

export interface AlertReviewEntry {
  status: AlertReviewDecision;
  note: string;
  updatedAt: string;
}

export interface ServerAlertReview {
  id?: string;
  video_id?: string;
  scene_id?: string;
  status: AlertReviewDecision;
  note: string;
  updated_at: string;
}

export interface TriageAlertItem {
  video_id?: string;
  video_filename?: string;
  thumbnail_url?: string;
  scene_id: string;
  t_start: number;
  t_end: number;
  d1_risk_score: number;
  fused_risk_score: number;
  person_prob: number;
  vehicle_prob: number;
  behavior_label: string;
  primary_color: string;
  caption_priority: string;
  action_tags: string[];
  flags: Record<string, number>;
  kinematics: {
    events?: KinematicEventItem[];
    peak_timestamps?: number[];
    summary?: Record<string, number>;
  };
  vlm_status: "confirmed" | "refuted" | "needs_review" | "unverified" | string;
  vlm_confirmed: boolean;
  vlm_reason: string;
  caption_summary: string;
  focus_t_start?: number;
  focus_t_end?: number;
  peak_t?: number;
  timeline_points?: { t: number; score: number }[];
  review?: AlertReviewEntry | null;
}

export interface TriageAlertsResponse {
  scope?: AlertScope;
  video_id?: string;
  video_filename?: string;
  videos_count?: number;
  triaged_videos_count?: number;
  risk_threshold: number;
  total_scenes_triaged: number;
  high_risk_count: number;
  confirmed_vlm_count?: number;
  needs_review_count?: number;
  refuted_vlm_count?: number;
  truncated?: boolean;
  alerts: TriageAlertItem[];
}

