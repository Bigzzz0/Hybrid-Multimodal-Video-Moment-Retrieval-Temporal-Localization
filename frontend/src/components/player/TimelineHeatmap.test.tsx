import React from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { TimelineHeatmap } from "./TimelineHeatmap";

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it("seeks using the named playback input without the canvas", () => {
  const seek = vi.fn();
  render(<TimelineHeatmap duration={60} currentTime={3} heatmapData={[]} onSeek={seek} />);
  const slider = screen.getByRole("slider", { name: "เลื่อนไปยังเวลาในวิดีโอ" });
  expect(slider).toHaveAttribute("aria-valuetext", "00:03.00");
  fireEvent.change(slider, { target: { value: "25.25" } });
  expect(seek).toHaveBeenCalledWith(25.25);
  expect(screen.getAllByRole("slider")).toHaveLength(1);
});

it("edits each clip boundary while keeping the opposite boundary", () => {
  const update = vi.fn();
  render(<TimelineHeatmap duration={60} currentTime={3} heatmapData={[]} onSeek={vi.fn()} onBoundaryChange={update} highlightInterval={[4, 8]} />);
  const start = screen.getByRole("slider", { name: /เริ่มคลิป/ });
  const end = screen.getByRole("slider", { name: /จบคลิป/ });
  expect(start).toHaveAttribute("max", "7.5");
  expect(end).toHaveAttribute("min", "4.5");
  fireEvent.change(start, { target: { value: "5.25" } });
  fireEvent.change(end, { target: { value: "11" } });
  expect(update.mock.calls).toEqual([[5.25, 8], [4, 11]]);
});
