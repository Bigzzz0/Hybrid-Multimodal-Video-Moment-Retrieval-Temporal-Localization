import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import EventsPage from "./page";
import { LanguageProvider } from "@/lib/language";

const mocks = vi.hoisted(() => ({
  getVideos: vi.fn(),
  getVideoKeyframes: vi.fn(),
  getCaptionStatus: vi.fn(),
  getTriageAlerts: vi.fn(),
  getAllTriageAlerts: vi.fn(),
  saveTriageReview: vi.fn(),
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
    getAllTriageAlerts: mocks.getAllTriageAlerts,
    saveTriageReview: mocks.saveTriageReview,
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
  mocks.getAllTriageAlerts.mockResolvedValue({
    scope: "all",
    video_id: "",
    videos_count: 2,
    triaged_videos_count: 2,
    risk_threshold: 0.38,
    total_scenes_triaged: 2,
    high_risk_count: 2,
    alerts: [
      {
        video_id: "vid_hallway_1",
        video_filename: "hallway_cam.mp4",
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
        action_tags: ["bending_picking_up"],
        flags: {},
        kinematics: { events: [] },
        vlm_status: "confirmed",
        vlm_confirmed: true,
        vlm_reason: "Person crouched near locker and tried handle.",
        caption_summary: "Person crouches near hallway locker.",
      },
      {
        video_id: "vid_gate_2",
        video_filename: "gate_cam.mp4",
        thumbnail_url: "/api/v1/videos/frame-preview?path=gate_mid.jpg",
        scene_id: "sc_arson_2",
        t_start: 1,
        t_end: 15,
        d1_risk_score: 0.63,
        fused_risk_score: 0.47,
        person_prob: 0.9,
        vehicle_prob: 0.0,
        behavior_label: "loitering_pacing",
        primary_color: "dark",
        caption_priority: "high_risk",
        action_tags: ["fire_or_explosion"],
        flags: { fire_smoke_or_explosion: 0.53 },
        kinematics: {
          events: [{ tag: "loitering_pacing", t_start: 2, t_end: 10, peak_timestamp: 6, confidence: 0.85, track_id: 1 }],
        },
        vlm_status: "needs_review",
        vlm_confirmed: false,
        vlm_reason: "Smoke visible near entrance.",
        caption_summary: "Person holds object near entrance.",
      },
    ],
  });
  mocks.saveTriageReview.mockImplementation(async (_vid, _sid, status, note) => ({
    status,
    note,
    updatedAt: "2026-12-15T12:00:00Z",
  }));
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

  // Save operator review via persistent backend API
  fireEvent.click(screen.getByRole("button", { name: /ยืนยันเหตุผิดปกติ/ }));
  await waitFor(() => {
    expect(mocks.saveTriageReview).toHaveBeenCalledWith("vid_hallway_1", "sc_confirmed", "confirmed", "");
  });
  await screen.findByText(/สถานะปัจจุบัน:\s*confirmed/);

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

it("supports cross-video inbox switching, amber needs_review badge, capped heatmap, and safe CSV export", async () => {
  const { buildRiskHeatmap } = await import("@/lib/hallwayLabels");
  const { buildIncidentReportCsv } = await import("@/lib/incidentExport");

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
    {
      id: "vid_gate_2",
      filename: "gate_cam.mp4",
      filepath: "/tmp/gate_cam.mp4",
      duration_sec: 20,
      fps: 25,
      resolution: "1280x720",
      total_frames: 500,
      ingestion_phase: "caption_ready",
      created_at: "2026-12-01T00:00:00",
    },
  ]);

  render(
    <LanguageProvider>
      <EventsPage />
    </LanguageProvider>
  );

  await screen.findAllByText("Person crouched near locker and tried handle.");
  fireEvent.click(screen.getByRole("button", { name: /ทุกวิดีโอ/ }));

  const gateAlerts = await screen.findAllByText(/Smoke visible near entrance\./);
  expect(gateAlerts.length).toBeGreaterThanOrEqual(1);
  // Amber percentage badge for needs_review (47%) instead of rose
  const pctBadge = screen.getByText("47%");
  expect(pctBadge.className).toContain("amber");
  // Clicking cross-video alert switches camera without wiping the inbox queue
  fireEvent.click(gateAlerts[0]);
  expect(screen.getAllByText(/Person crouched near locker/).length).toBeGreaterThanOrEqual(1);

  // Heatmap caps needs_review kinematic spikes at fused_risk_score (0.47), never 0.85
  const hmCapped = buildRiskHeatmap(
    [
      {
        scene_id: "s_cap",
        t_start: 0,
        t_end: 10,
        d1_risk_score: 0.63,
        fused_risk_score: 0.47,
        person_prob: 0.9,
        vehicle_prob: 0.0,
        behavior_label: "loitering_pacing",
        primary_color: "dark",
        caption_priority: "high_risk",
        action_tags: [],
        flags: {},
        kinematics: {
          events: [{ tag: "loitering_pacing", t_start: 2, t_end: 6, peak_timestamp: 4, confidence: 0.85, track_id: 1 }],
        },
        vlm_status: "needs_review",
        vlm_confirmed: false,
        vlm_reason: "",
        caption_summary: "",
      },
    ],
    10,
    100
  );
  expect(Math.max(...hmCapped)).toBeCloseTo(0.47, 2);

  // CSV export includes UTF-8 BOM and OWASP formula-injection escaping
  const csv = buildIncidentReportCsv(
    [
      {
        video_id: "vid_gate_2",
        video_filename: "gate_cam.mp4",
        scene_id: "sc_inj",
        t_start: 0,
        t_end: 10,
        d1_risk_score: 0.6,
        fused_risk_score: 0.5,
        person_prob: 0.9,
        vehicle_prob: 0.0,
        behavior_label: "loitering_pacing",
        primary_color: "dark",
        caption_priority: "high_risk",
        action_tags: [],
        flags: {},
        kinematics: {},
        vlm_status: "needs_review",
        vlm_confirmed: false,
        vlm_reason: "=HYPERLINK(\"http://evil\")",
        caption_summary: "",
      },
    ],
    {
      "vid_gate_2:sc_inj": {
        status: "confirmed",
        note: "\t+cmd|'/C calc'!A0",
        updatedAt: "2026-12-15T12:00:00Z",
      },
    },
    { language: "th" }
  );
  expect(csv.startsWith("\uFEFF")).toBe(true);
  expect(csv).toContain("'=HYPERLINK");
  expect(csv).toContain("'\t+cmd");
});

it("identifies the scan target and retries a failed alert load", async () => {
  mocks.getTriageAlerts.mockRejectedValueOnce({ response: { data: { detail: "QA alert failure" } } });
  render(<LanguageProvider><EventsPage /></LanguageProvider>);
  const target = await screen.findByText(/วิดีโอสำหรับสแกน:/);
  expect(target).toHaveTextContent("hallway_cam.mp4");
  expect(await screen.findByText("QA alert failure")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "ลองใหม่" }));
  await waitFor(() => expect(mocks.getTriageAlerts).toHaveBeenCalledTimes(2));
  expect(screen.queryByText("QA alert failure")).not.toBeInTheDocument();
});

it("restores the default filters with one action", async () => {
  render(<LanguageProvider><EventsPage /></LanguageProvider>);
  await screen.findAllByText("Person crouched near locker and tried handle.");
  const highRisk = screen.getByRole("button", { name: /เฉพาะเสี่ยงสูง/ });
  fireEvent.click(highRisk);
  fireEvent.click(screen.getByRole("button", { name: /แสดงเคสที่ VLM ปฏิเสธ/ }));
  expect((await screen.findAllByText("Two students chatting normally.")).length).toBeGreaterThan(0);
  fireEvent.click(screen.getByRole("button", { name: "คืนค่าตัวกรองเริ่มต้น" }));
  expect(screen.queryByText("Two students chatting normally.")).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "คืนค่าตัวกรองเริ่มต้น" })).not.toBeInTheDocument();
});

it("navigates only visible alerts, seeks to the focused interval and does not intercept note editing", async () => {
  render(<LanguageProvider><EventsPage /></LanguageProvider>);
  const nav = await screen.findByRole("group", { name: "เลื่อนดูการแจ้งเตือน" });
  const prev = screen.getByRole("button", { name: "การแจ้งเตือนก่อนหน้า" });
  const next = screen.getByRole("button", { name: "การแจ้งเตือนถัดไป" });
  expect(prev).toBeDisabled();
  expect(next).toBeDisabled();
  expect(nav).toHaveTextContent("รายการที่ 1 จาก 1");
  fireEvent.click(screen.getByRole("button", { name: /เฉพาะเสี่ยงสูง/ }));
  fireEvent.click(screen.getByRole("button", { name: /แสดงเคสที่ VLM ปฏิเสธ/ }));
  const jump = screen.getByRole("button", { name: /เล่นจาก 00:09/ });
  const player = screen.getByRole("region", { name: "วิดีโอเหตุการณ์" }).querySelector("video")!;
  const play = vi.spyOn(player, "play").mockResolvedValue(undefined);
  fireEvent.click(jump);
  fireEvent.loadedMetadata(player);
  expect(player.currentTime).toBe(9.5);
  expect(play).toHaveBeenCalled();
  fireEvent.keyDown(screen.getByPlaceholderText(/หมายเหตุเพิ่มเติม/), { key: "ArrowRight" });
  expect(nav).toHaveTextContent("รายการที่ 1 จาก 2");
  fireEvent.keyDown(jump, { key: "ArrowRight", altKey: true });
  expect(nav).toHaveTextContent("รายการที่ 1 จาก 2");
  fireEvent.keyDown(jump, { key: "ArrowRight" });
  expect(nav).toHaveTextContent("รายการที่ 2 จาก 2");
  expect(jump).toHaveFocus();
  expect(next).toBeDisabled();
  expect(screen.getByText("Routine hallway conversation.")).toBeVisible();
  fireEvent.keyDown(jump, { key: "Home" });
  expect(prev).toBeDisabled();
  fireEvent.keyDown(jump, { key: "End" });
  expect(next).toBeDisabled();
  fireEvent.click(prev);
  expect(nav).toHaveTextContent("รายการที่ 1 จาก 2");
  fireEvent.click(next);
  fireEvent.click(screen.getByRole("button", { name: /เฉพาะที่ VLM ยืนยัน/ }));
  expect(nav).toHaveTextContent("รายการที่ 1 จาก 1");
  expect(screen.queryByText("Routine hallway conversation.")).not.toBeInTheDocument();
  expect(screen.getByText("Person crouches near hallway locker.")).toBeVisible();
});

it("retains a draft after a failed pending review and removes the reviewed alert only on success", async () => {
  mocks.saveTriageReview.mockRejectedValueOnce(new Error("offline"));
  render(<LanguageProvider><EventsPage /></LanguageProvider>);
  await screen.findByText("Person crouches near hallway locker.");
  fireEvent.click(screen.getByRole("button", { name: "ยังไม่ตรวจ" }));
  const note = screen.getByPlaceholderText(/หมายเหตุเพิ่มเติม/);
  fireEvent.change(note, { target: { value: "check camera" } });
  const confirm = screen.getByRole("button", { name: "ยืนยันเหตุผิดปกติ" });
  fireEvent.click(confirm);
  expect(await screen.findByText(/บันทึกผลตรวจสอบไม่สำเร็จ/)).toBeVisible();
  expect(note).toHaveValue("check camera");
  fireEvent.click(confirm);
  const showAll = await screen.findByRole("button", { name: "ดูฉากทั้งหมด (2)" });
  expect(mocks.saveTriageReview).toHaveBeenLastCalledWith("vid_hallway_1", "sc_confirmed", "confirmed", "check camera");
  expect(screen.queryByRole("button", { name: "ยืนยันเหตุผิดปกติ" })).not.toBeInTheDocument();
  fireEvent.click(showAll);
  expect(screen.getByText("รายการที่ 1 จาก 2")).toBeVisible();
  expect(screen.getByPlaceholderText(/หมายเหตุเพิ่มเติม/)).toHaveValue("check camera");
});

it("keeps the inbox and blocks an unrelated video review if the chosen source has gone away", async () => {
  window.localStorage.setItem("videomoment_lang", "en");
  render(<LanguageProvider><EventsPage /></LanguageProvider>);
  await screen.findByText("Person crouches near hallway locker.");
  fireEvent.click(screen.getByRole("button", { name: /All Videos/ }));
  const next = await screen.findByRole("button", { name: "Next alert" });
  fireEvent.click(next);
  expect(await screen.findByText(/Could not open this video/)).toHaveTextContent("gate_cam.mp4");
  expect(screen.queryByRole("button", { name: "Confirm Anomaly" })).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: /All Videos/ })).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(screen.getByRole("button", { name: "Previous alert" }));
  expect(screen.getByRole("button", { name: "Confirm Anomaly" })).toBeEnabled();
  expect(screen.queryByText(/Could not open this video/)).not.toBeInTheDocument();
});
