import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Dropzone } from "./Dropzone";
import { LanguageProvider } from "@/lib/language";

const mocks = vi.hoisted(() => ({
  uploadVideo: vi.fn(),
  getProgressStatus: vi.fn(),
}));

vi.mock("@/lib/api", () => ({
  apiClient: {
    uploadVideo: mocks.uploadVideo,
    getProgressStatus: mocks.getProgressStatus,
  },
}));

class SilentWebSocket {
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  close() {}
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.stubGlobal("WebSocket", SilentWebSocket);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("displays error and never calls onUploadSuccess when backend sends stage=error with progress=100", async () => {
  const onSuccess = vi.fn();
  mocks.uploadVideo.mockResolvedValue({ video_id: "v_err" });
  mocks.getProgressStatus.mockResolvedValue({
    video_id: "v_err",
    progress: 100,
    stage: "error",
    phase: "error",
    phase1_ready: false,
    message: "Error: corrupted video file",
  });

  const { container } = render(
    <LanguageProvider>
      <Dropzone onUploadSuccess={onSuccess} />
    </LanguageProvider>
  );

  const input = container.querySelector('input[type="file"]') as HTMLInputElement;
  const file = new File(["dummy"], "bad.mp4", { type: "video/mp4" });
  fireEvent.change(input, { target: { files: [file] } });

  expect(await screen.findByRole("alert")).toHaveTextContent("Error: corrupted video file");
  expect(onSuccess).not.toHaveBeenCalled();
});

it("calls onUploadSuccess exactly once when phase1_ready=true even if Phase 2 starts immediately", async () => {
  const onSuccess = vi.fn();
  mocks.uploadVideo.mockResolvedValue({ video_id: "v_ok" });
  mocks.getProgressStatus.mockResolvedValue({
    video_id: "v_ok",
    progress: 10,
    stage: "dense_visual_caption",
    phase: "phase2",
    phase1_ready: true,
    message: "Phase 2 running in background",
  });

  const { container } = render(
    <LanguageProvider>
      <Dropzone onUploadSuccess={onSuccess} />
    </LanguageProvider>
  );

  const input = container.querySelector('input[type="file"]') as HTMLInputElement;
  const file = new File(["dummy"], "hallway.mp4", { type: "video/mp4" });
  fireEvent.change(input, { target: { files: [file] } });

  await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1), { timeout: 3000 });
  expect(onSuccess).toHaveBeenCalledWith("v_ok");
});
