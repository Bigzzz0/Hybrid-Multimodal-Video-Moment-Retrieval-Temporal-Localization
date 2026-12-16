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

it("rejects unsupported and empty files before sending an upload", () => {
  const { container } = render(<LanguageProvider><Dropzone onUploadSuccess={vi.fn()} /></LanguageProvider>);
  const input = container.querySelector('input[type="file"]') as HTMLInputElement;
  fireEvent.change(input, { target: { files: [new File(["text"], "notes.txt")] } });
  expect(screen.getByRole("alert")).toHaveTextContent("notes.txt");
  fireEvent.change(input, { target: { files: [new File([], "empty.mp4")] } });
  expect(screen.getByRole("alert")).toHaveTextContent("empty.mp4");
  expect(mocks.uploadVideo).not.toHaveBeenCalled();
});

it("does not submit the same upload twice and allows selecting the file again on failure", async () => {
  let reject: (error: Error) => void = () => {};
  mocks.uploadVideo.mockImplementationOnce(() => new Promise((_resolve, fail) => { reject = fail; }));
  mocks.uploadVideo.mockRejectedValueOnce(new Error("still offline"));
  const { container } = render(<LanguageProvider><Dropzone onUploadSuccess={vi.fn()} /></LanguageProvider>);
  const file = new File(["test"], "camera.MP4");
  const input = container.querySelector('input[type="file"]') as HTMLInputElement;
  fireEvent.change(input, { target: { files: [file] } });
  fireEvent.change(input, { target: { files: [file] } });
  expect(mocks.uploadVideo).toHaveBeenCalledTimes(1);
  reject(new Error("offline"));
  expect(await screen.findByRole("alert")).toHaveTextContent("camera.MP4");
  fireEvent.change(container.querySelector('input[type="file"]')!, { target: { files: [file] } });
  await screen.findByRole("alert");
  expect(mocks.uploadVideo).toHaveBeenCalledTimes(2);
});
