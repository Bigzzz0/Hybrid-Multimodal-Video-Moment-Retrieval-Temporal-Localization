import React from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { LanguageProvider } from "@/lib/language";
import { VideoPlayer } from "./VideoPlayer";

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function setup() {
  const { container } = render(
    <LanguageProvider>
      <VideoPlayer
        streamUrl="/stream"
        duration={60}
        heatmapData={[0, 0.6, 0.2]}
        highlightInterval={[5.5, 9.25]}
        onBoundaryChange={vi.fn()}
        moments={[{ t_start: 5.5, t_end: 9.25, score: 0.6 }, { t_start: 42, t_end: 44, score: 0.2 }]}
      />
    </LanguageProvider>
  );
  return container.querySelector("video")!;
}

it("keeps seeking and trimming available after hiding the graph", () => {
  const video = setup();
  fireEvent.click(screen.getByRole("button", { name: "กราฟ" }));
  expect(screen.queryByRole("combobox", { name: "ซูมไทม์ไลน์" })).toBeNull();
  expect(screen.getAllByRole("slider")).toHaveLength(3);
  fireEvent.change(screen.getByRole("slider", { name: "เลื่อนไปยังเวลาในวิดีโอ" }), { target: { value: "33.25" } });
  expect(video.currentTime).toBe(33.25);
});

it("previews the exact clip once and stops on its end, including after overshoot", () => {
  const video = setup();
  fireEvent.click(screen.getByRole("button", { name: "เล่นช่วงนี้" }));
  expect(video.currentTime).toBe(5.5);
  expect(video.play).toHaveBeenCalledOnce();
  video.currentTime = 9.4;
  fireEvent.timeUpdate(video);
  expect(video.pause).toHaveBeenCalledOnce();
  expect(video.currentTime).toBe(9.25);
  video.currentTime = 15;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(15);
});

it("loops the selection but gives control back when seeking outside it", () => {
  const video = setup();
  const loop = screen.getByRole("button", { name: "วนซ้ำ" });
  fireEvent.keyDown(window, { key: "r" });
  expect(loop).toHaveAttribute("aria-pressed", "true");
  video.currentTime = 9.3;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(5.5);
  fireEvent.change(screen.getByRole("slider", { name: "เลื่อนไปยังเวลาในวิดีโอ" }), { target: { value: "30" } });
  expect(loop).toHaveAttribute("aria-pressed", "false");
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(30);
});

it("separates zoom from playback speed and removes off-screen markers", () => {
  const video = setup();
  fireEvent.change(screen.getByRole("combobox", { name: "ความเร็ว" }), { target: { value: "0.5" } });
  fireEvent.change(screen.getByRole("combobox", { name: "ซูมไทม์ไลน์" }), { target: { value: "4" } });
  expect(video.playbackRate).toBe(0.5);
  expect(screen.queryByRole("button", { name: /ไปยังเหตุการณ์ #2/ })).toBeNull();
  fireEvent.change(screen.getByRole("slider", { name: "เลื่อนไปยังเวลาในวิดีโอ" }), { target: { value: "42" } });
  expect(screen.getByRole("button", { name: /ไปยังเหตุการณ์ #2/ })).toBeVisible();
  expect(screen.queryByRole("button", { name: /ไปยังเหตุการณ์ #1/ })).toBeNull();
});

it("respects form controls and pauses before a frame step", () => {
  const video = setup();
  fireEvent.keyDown(screen.getByRole("combobox", { name: "ความเร็ว" }), { key: "l" });
  expect(video.currentTime).toBe(0);
  fireEvent.keyDown(window, { key: "l" });
  expect(video.currentTime).toBe(5);
  fireEvent.keyDown(window, { key: "," });
  expect(video.pause).toHaveBeenCalledOnce();
  expect(video.currentTime).toBeCloseTo(4.96);
});
