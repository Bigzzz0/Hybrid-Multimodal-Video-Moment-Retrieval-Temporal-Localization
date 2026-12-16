import React from "react";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "@/lib/language";
import { apiClient } from "@/lib/api";
import type { VideoMetadata } from "@/lib/types";
import { ResultsPanel } from "./ResultsPanel";

const matches = [
  { video_id: "one", t_start: 1.21, t_end: 1.47, score: 0.9 },
  { video_id: "two", t_start: 6, t_end: 11, score: 0.7 },
];

const panel = (searchQuery = "bike", selectedVideo: VideoMetadata | null = null) => (
  <LanguageProvider>
    <ResultsPanel
      moments={matches}
      searchQuery={searchQuery}
      selectedVideo={selectedVideo}
      activeMoment={null}
      onSelectMoment={vi.fn()}
      onSeekToTimestamp={vi.fn()}
    />
  </LanguageProvider>
);

const prepared = (filename: string) => ({
  clip_filename: filename, download_url: `/download/${filename}`, status: "success", clip_path: filename,
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  localStorage.removeItem("videomoment_lang");
});

describe("ResultsPanel", () => {
  it("activates tabs with arrow keys and retains subsecond timing", () => {
    render(
      <LanguageProvider>
        <ResultsPanel
          moments={[{ t_start: 1.21, t_end: 1.47, score: 0 }]}
          selectedVideo={null}
          searchQuery="bike"
          activeMoment={null}
          onSelectMoment={vi.fn()}
          onSeekToTimestamp={vi.fn()}
        />
      </LanguageProvider>,
    );
    const [matches, scenes, ask] = screen.getAllByRole("tab");
    expect(screen.getByText(/00:01\.2 – 00:01\.5/)).toBeInTheDocument();
    matches.focus();
    fireEvent.keyDown(matches, { key: "ArrowRight" });
    expect(scenes).toHaveFocus();
    expect(scenes).toHaveAttribute("aria-selected", "true");
    fireEvent.keyDown(scenes, { key: "End" });
    expect(ask).toHaveFocus();
    fireEvent.keyDown(ask, { key: "Home" });
    expect(matches).toHaveFocus();
    expect(matches).toHaveAttribute("aria-selected", "true");
  });

  it("offers a selectable time range only on the affected card when clipboard access is denied", async () => {
    const writeText = vi.fn().mockRejectedValue(new Error("denied"));
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    const { rerender } = render(panel());
    const [first, second] = screen.getAllByRole("article");
    fireEvent.click(within(first).getByRole("button", { name: "คัดลอก" }));
    const fallback = await within(first).findByRole("textbox") as HTMLInputElement;
    expect(fallback).toHaveValue("00:01.2 - 00:01.5");
    expect(fallback).toHaveAttribute("readonly");
    fireEvent.click(fallback);
    expect(fallback.selectionEnd).toBe(fallback.value.length);
    expect(within(second).queryByRole("textbox")).toBeNull();
    rerender(panel("bus"));
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  it("shows progress and manual download links; retries only failed clips", async () => {
    localStorage.setItem("videomoment_lang", "en");
    const download = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const exportClip = vi.spyOn(apiClient, "exportClip")
      .mockResolvedValueOnce(prepared("one.mp4"))
      .mockRejectedValueOnce(new Error("transient"))
      .mockResolvedValueOnce(prepared("two.mp4"));
    render(panel());
    fireEvent.click(screen.getByRole("button", { name: "Export All Moments" }));
    expect(screen.getByText(/Clips ready: 0\/2/)).toBeInTheDocument();
    const retry = await screen.findByRole("button", { name: "Retry failed (1)" });
    const [first, second] = screen.getAllByRole("article");
    expect(within(first).getByRole("link", { name: "Download #1" })).toHaveAttribute("download", "one.mp4");
    expect(within(second).getByRole("alert")).toHaveTextContent("Could not export clip #2.");
    fireEvent.click(retry);
    expect(await screen.findByText("Clips ready: 2/2")).toBeInTheDocument();
    expect(within(second).getByRole("link")).toHaveAttribute("download", "two.mp4");
    expect(exportClip.mock.calls).toEqual([["one", 1.21, 1.47], ["two", 6, 11], ["two", 6, 11]]);
    expect(download).toHaveBeenCalledTimes(2);
  });

  it("does not attach a late export to the same index in a different search", async () => {
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    vi.spyOn(apiClient, "exportClip").mockResolvedValue(prepared("bike.mp4"));
    const { rerender } = render(panel());
    fireEvent.click(screen.getAllByTitle("ตัดและดาวน์โหลดคลิปช่วงนี้")[0]);
    rerender(panel("bus"));
    expect(screen.getByText(/กำลังส่งออกคลิปจากการค้นหาก่อนหน้า/)).toBeInTheDocument();
    await act(async () => {});
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.getAllByTitle("ตัดและดาวน์โหลดคลิปช่วงนี้")[0]).toBeEnabled();
  });

  it("labels the selected video and clears video-specific questions on switch", async () => {
    vi.spyOn(apiClient, "getVideoScenes").mockResolvedValue([]);
    const video = {
      id: "one", filename: "first.mp4", filepath: "", duration_sec: 30, fps: 25,
      total_frames: 750, resolution: "720x480", created_at: "", ingestion_phase: "phase1_ready",
    };
    const { rerender } = render(panel("bike", video));
    fireEvent.click(screen.getByRole("tab", { name: "ถาม AI" }));
    expect(screen.getByText("first.mp4")).toBeVisible();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Where is the bike?" } });
    rerender(panel("bike", { ...video, id: "two", filename: "second.mp4" }));
    expect(screen.getByText("second.mp4")).toBeVisible();
    expect(screen.getByRole("textbox")).toHaveValue("");
    await act(async () => {});
    fireEvent.click(screen.getByRole("tab", { name: "ฉาก" }));
    expect(screen.getByText("second.mp4")).toBeVisible();
  });
});
