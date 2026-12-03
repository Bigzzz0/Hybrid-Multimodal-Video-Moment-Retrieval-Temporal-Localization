import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import EventsPage from "./page";
import { LanguageProvider } from "@/lib/language";

const mocks = vi.hoisted(() => ({
  getVideos: vi.fn(),
  getVideoKeyframes: vi.fn(),
  getCaptionStatus: vi.fn(),
  getTriageAlerts: vi.fn(),
  rebuildCaptions: vi.fn(),
  cancelCaptions: vi.fn(),
  deleteVideo: vi.fn(),
  exportClip: vi.fn(),
}));

vi.mock("next/navigation", () => ({
  usePathname: () => "/events",
}));

vi.mock("@/lib/api", () => ({
  apiClient: {
    getVideos: mocks.getVideos,
    getVideoKeyframes: mocks.getVideoKeyframes,
    getCaptionStatus: mocks.getCaptionStatus,
    getTriageAlerts: mocks.getTriageAlerts,
    rebuildCaptions: mocks.rebuildCaptions,
    cancelCaptions: mocks.cancelCaptions,
    deleteVideo: mocks.deleteVideo,
    exportClip: mocks.exportClip,
    getVideoStreamUrl: (id: string) => `/api/v1/videos/${id}/stream`,
    getDownloadUrl: (u: string) => u,
    getFramePreviewUrl: (p: string) => `/api/v1/videos/frame-preview?path=${encodeURIComponent(p)}`,
  },
}));

beforeEach(() => {
  window.localStorage.clear();
  vi.clearAllMocks();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  mocks.getVideos.mockResolvedValue([
    {
      id: "vid_hallway_1",
      filename: "hallway_cam.mp4",
      filepath: "/tmp/hallway_cam.mp4",
      duration_sec: 45,
      fps: 25,
      resolution: "1280x720",
      total_frames: 1125,
      ingestion_phase: "caption_ready",
      created_at: "2026-12-01T00:00:00",
    },
  ]);
  mocks.getVideoKeyframes.mockResolvedValue([
    { timestamp: 11.5, frame_path: "/tmp/f1.jpg", thumbnail_url: "/api/v1/videos/frame-preview?path=f1.jpg" },
  ]);
  mocks.getCaptionStatus.mockResolvedValue({
    video_id: "vid_hallway_1",
    status: "ready",
    expected_count: 2,
    completed_count: 2,
    progress_percent: 100,
    active_backend: "qwen3_vl_8b_q4km",
    active_model_id: "Qwen3-VL-8B",
    fallback_backend: "",
    artifact_version: "v1",
    worker: { status: "healthy" },
    warnings: [],
  });
  mocks.getTriageAlerts.mockResolvedValue({
    video_id: "vid_hallway_1",
    risk_threshold: 0.38,
    total_scenes_triaged: 2,
    high_risk_count: 1,
    alerts: [
      {
        scene_id: "sc_confirmed",
        t_start: 0,
        t_end: 25,
        d1_risk_score: 0.72,
        fused_risk_score: 0.86,
        person_prob: 0.95,
        vehicle_prob: 0.01,
        behavior_label: "bending_picking_up",
        primary_color: "dark",
        caption_priority: "high_risk",
        action_tags: ["bending_picking_up", "peering_or_tampering"],
        flags: { peering_or_tampering: 0.78, object_drop_or_theft: 0.22, evasive_behavior: 0.1 },
        kinematics: {
          events: [
            {
              tag: "bending_picking_up",
              t_start: 10,
              t_end: 13,
              peak_timestamp: 11.5,
              confidence: 0.85,
              track_id: 7,
              metrics: { min_rel_height: 0.58 },
            },
          ],
        },
        vlm_status: "confirmed",
        vlm_confirmed: true,
        vlm_reason: "Person crouched near locker and tried handle.",
        caption_summary: "Person crouches near hallway locker.",
      },
      {
        scene_id: "sc_refuted",
        t_start: 25,
        t_end: 45,
        d1_risk_score: 0.52,
        fused_risk_score: 0.18,
        person_prob: 0.9,
        vehicle_prob: 0.01,
        behavior_label: "loitering_pacing",
        primary_color: "blue",
        caption_priority: "routine",
        action_tags: ["loitering_pacing"],
        flags: {},
        kinematics: {},
        vlm_status: "refuted",
        vlm_confirmed: false,
        vlm_reason: "Two students chatting normally.",
        caption_summary: "Routine hallway conversation.",
      },
    ],
  });
  mocks.rebuildCaptions.mockResolvedValue({ status: "started" });
});

afterEach(() => {
  cleanup();
});

it("loads unified videos, hides refuted alerts by default, shows evidence, saves local review, and triggers scan", async () => {
  render(
    <LanguageProvider>
      <EventsPage />
    </LanguageProvider>
  );

  // Confirmed hallway alert appears with VLM reasoning (in sidebar card + evidence panel); refuted alert is hidden by default
  const confirmedMatches = await screen.findAllByText("Person crouched near locker and tried handle.");
  expect(confirmedMatches.length).toBeGreaterThanOrEqual(1);
  expect(screen.queryByText("Two students chatting normally.")).not.toBeInTheDocument();

  // Clicking the Show VLM Refuted toggle + turning off High Risk Only reveals refuted scenes
  fireEvent.click(screen.getByRole("button", { name: /เฉพาะเสี่ยงสูง/ }));
  fireEvent.click(screen.getByRole("button", { name: /แสดงเคสที่ VLM ปฏิเสธ/ }));
  const refutedMatches = await screen.findAllByText("Two students chatting normally.");
  expect(refutedMatches.length).toBeGreaterThanOrEqual(1);

  // Save operator review locally in localStorage
  fireEvent.click(screen.getByRole("button", { name: /ยืนยันเหตุผิดปกติ/ }));
  await waitFor(() => {
    const stored = JSON.parse(window.localStorage.getItem("vmr_alert_reviews_v1") || "{}");
    expect(stored.vid_hallway_1?.sc_confirmed?.status).toBe("confirmed");
  });

  // Trigger anomaly scan calls rebuildCaptions
  fireEvent.click(screen.getByRole("button", { name: /สแกนหาสิ่งผิดปกติ/ }));
  await waitFor(() => {
    expect(mocks.rebuildCaptions).toHaveBeenCalledWith("vid_hallway_1", 8, true);
  });
});

it("shapes risk heatmap sharply around sub-scene timeline_points and prefers focus bounds", async () => {
  const { buildRiskHeatmap, getAlertFocusInterval } = await import("@/lib/hallwayLabels");
  const alert = {
    scene_id: "s1",
    t_start: 0.07,
    t_end: 9.2,
    d1_risk_score: 0.69,
    fused_risk_score: 0.75,
    person_prob: 0.5,
    vehicle_prob: 0.05,
    behavior_label: "empty_corridor",
    primary_color: "dark",
    caption_priority: "high_risk",
    action_tags: ["falling_collapsed"],
    flags: {},
    kinematics: { events: [] },
    vlm_status: "confirmed",
    vlm_confirmed: true,
    vlm_reason: "Man falls.",
    caption_summary: "Man falls.",
    focus_t_start: 6.07,
    focus_t_end: 9.2,
    timeline_points: [
      { t: 0.07, score: 0.05 },
      { t: 3.0, score: 0.02 },
      { t: 6.0, score: 0.55 },
      { t: 8.7, score: 0.98 },
      { t: 9.2, score: 0.9 },
    ],
  };
  expect(getAlertFocusInterval(alert)).toEqual([6.07, 9.2]);
  const heatmap = buildRiskHeatmap([alert], 9.2, 600);
  expect(heatmap.length).toBe(10);
  expect(heatmap[1]).toBeLessThan(0.2);
  expect(heatmap[heatmap.length - 1]).toBeGreaterThan(0.6);
});

it("renders 5 orthogonal flags when physical_altercation and weapon_or_threatening are present", async () => {
  const { AnomalyEvidenceCard } = await import("@/components/anomaly/AnomalyEvidenceCard");
  render(
    <AnomalyEvidenceCard
      videoId="v_5flag"
      alert={{
        scene_id: "s_5f",
        t_start: 1.0,
        t_end: 8.0,
        d1_risk_score: 0.72,
        fused_risk_score: 0.81,
        person_prob: 0.9,
        vehicle_prob: 0.0,
        behavior_label: "falling_or_fighting",
        primary_color: "dark",
        caption_priority: "high_risk",
        action_tags: ["fighting_or_vandalism"],
        flags: {
          peering_or_tampering: 0.1,
          object_drop_or_theft: 0.2,
          evasive_behavior: 0.3,
          physical_altercation: 0.88,
          weapon_or_threatening: 0.74,
        },
        kinematics: { events: [] },
        vlm_status: "confirmed",
        vlm_confirmed: true,
        vlm_reason: "Two people engaged in physical fight.",
        caption_summary: "Two people shoving and fighting.",
      }}
      onSaveReview={vi.fn()}
      onSeekTo={vi.fn()}
    />
  );
  expect(screen.getAllByText(/ทะเลาะ \/ ทำร้ายร่างกาย/).length).toBeGreaterThanOrEqual(1);
  expect(screen.getAllByText(/อาวุธ \/ ท่าทางข่มขู่/).length).toBeGreaterThanOrEqual(1);
});

it("handles needs_review status badge, summary count, heatmap retention, and 6th fire flag", async () => {
  const { computeTriageSummary, buildRiskHeatmap, FILTERABLE_ANOMALY_TAGS } = await import(
    "@/lib/hallwayLabels"
  );
  const { AnomalyEvidenceCard } = await import("@/components/anomaly/AnomalyEvidenceCard");

  expect(FILTERABLE_ANOMALY_TAGS).toContain("fire_or_explosion");

  const reviewAlert = {
    scene_id: "s_rev",
    t_start: 0.0,
    t_end: 10.0,
    d1_risk_score: 0.84,
    fused_risk_score: 0.63,
    person_prob: 0.9,
    vehicle_prob: 0.0,
    behavior_label: "falling_or_fighting",
    primary_color: "dark",
    caption_priority: "high_risk",
    action_tags: ["fighting_or_vandalism", "fire_or_explosion"],
    flags: {
      peering_or_tampering: 0.1,
      object_drop_or_theft: 0.15,
      evasive_behavior: 0.2,
      physical_altercation: 0.78,
      weapon_or_threatening: 0.75,
      fire_smoke_or_explosion: 0.66,
    },
    kinematics: { events: [] },
    vlm_status: "needs_review" as const,
    vlm_confirmed: false,
    vlm_reason: "No clear physical blow visible.",
    caption_summary: "Man holds pole near beds.",
  };

  const sum = computeTriageSummary([reviewAlert], 0.38);
  expect(sum.needsReviewVlm).toBe(1);
  expect(sum.refutedVlm).toBe(0);

  const hm = buildRiskHeatmap([reviewAlert], 10.0, 100);
  expect(hm.some((v) => v >= 0.6)).toBe(true);

  render(
    <AnomalyEvidenceCard
      videoId="v_rev"
      alert={reviewAlert}
      onSaveReview={vi.fn()}
      onSeekTo={vi.fn()}
    />
  );
  expect(screen.getByText(/รอตรวจสอบ \(d1 สูง \/ VLM ปฏิเสธ\)/)).toBeInTheDocument();
  expect(screen.getAllByText(/เปลวไฟ \/ ควัน \/ ระเบิด/).length).toBeGreaterThanOrEqual(1);
});
