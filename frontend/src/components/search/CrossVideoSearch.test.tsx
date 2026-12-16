import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { LanguageProvider } from "@/lib/language";
import { momentIdentity, uniqueWarnings } from "@/lib/ui";
import { MomentItem } from "@/lib/types";
import { apiClient } from "@/lib/api";
import { SearchSection } from "./SearchSection";
import { ResultsPanel } from "../results/ResultsPanel";
import { VideoPlayer } from "../player/VideoPlayer";

describe("cross-video search UI contract", () => {
  it("separates identical timestamps across distinct videos in momentIdentity", () => {
    const a: MomentItem = { t_start: 10.0, t_end: 14.0, score: 0.9, video_id: "cam-1" };
    const b: MomentItem = { t_start: 10.0, t_end: 14.0, score: 0.88, video_id: "cam-2" };
    expect(momentIdentity(a)).not.toEqual(momentIdentity(b));
  });

  it("maps partial_legacy_skipped and no_compatible_videos warnings", () => {
    const mapped = uniqueWarnings(["partial_legacy_skipped", "no_compatible_videos"]);
    expect(mapped).toHaveLength(2);
    expect(mapped.map((w) => w.code)).toEqual(["partial_legacy_skipped", "no_compatible_videos"]);
    expect(mapped[0].severity).toBe("info");
    expect(mapped[1].severity).toBe("warning");
  });

  it("enables Search submit in All Videos scope even without selected videoId", () => {
    const onScopeChange = vi.fn();
    const inputRef = React.createRef<HTMLInputElement>();

    render(
      <LanguageProvider>
        <SearchSection
          searchQuery="person running"
          onSearchQueryChange={vi.fn()}
          onSearch={vi.fn()}
          isSearching={false}
          searchProfile="fast"
          onSearchProfileChange={vi.fn()}
          searchScope="all"
          onSearchScopeChange={onScopeChange}
          videoCount={3}
          videoId={undefined}
          searchInputRef={inputRef}
          recentQueries={[]}
          captionStatus={null}
          isCaptionRunning={false}
          isCaptionSubmitting={false}
          isCaptionCancelling={false}
          onRebuildCaptions={vi.fn()}
          onCancelCaptions={vi.fn()}
        />
      </LanguageProvider>
    );

    const submitBtn = screen.getByRole("button", { name: /ค้นหาช่วงเวลา|Search Moments/i });
    expect(submitBtn).toBeEnabled();

    const scopeVideoBtn = screen.getByRole("button", { name: /วิดีโอนี้|This Video/i });
    fireEvent.click(scopeVideoBtn);
    expect(onScopeChange).toHaveBeenCalledWith("video");
  });

  it("shows video_filename badges and exports clips using m.video_id", async () => {
    const exportSpy = vi.spyOn(apiClient, "exportClip").mockResolvedValue({
      clip_filename: "clip.mp4",
      download_url: "/download/clip.mp4",
    } as never);
    vi.spyOn(apiClient, "getVideoScenes").mockResolvedValue([]);

    const moments: MomentItem[] = [
      {
        t_start: 5,
        t_end: 9,
        score: 0.91,
        video_id: "vid-2",
        video_filename: "gate_b.mp4",
      },
    ];

    render(
      <LanguageProvider>
        <ResultsPanel
          moments={moments}
          selectedVideo={{
            id: "vid-1",
            filename: "hallway_a.mp4",
            filepath: "/tmp/hallway_a.mp4",
            duration_sec: 20,
            fps: 25,
            resolution: "1280x720",
            total_frames: 500,
            ingestion_phase: "phase1_ready",
            created_at: "2026-01-01T00:00:00Z",
          }}
          searchQuery="person running"
          hasSearched
          searchScope="all"
          searchedVideosCount={2}
          activeMoment={moments[0]}
          onSelectMoment={vi.fn()}
          onSeekToTimestamp={vi.fn()}
        />
      </LanguageProvider>
    );

    expect(screen.getByText("gate_b.mp4")).toBeInTheDocument();
    const exportBtn = screen.getByTitle(/ตัดและดาวน์โหลดคลิปช่วงนี้|Export clip/i);
    fireEvent.click(exportBtn);

    expect(exportSpy).toHaveBeenCalledWith("vid-2", 5, 9);
    exportSpy.mockRestore();
  });

  it("defers VideoPlayer seek until loadedmetadata when streamUrl changes", () => {
    const { container, rerender } = render(
      <LanguageProvider>
        <VideoPlayer
          streamUrl="/api/v1/videos/vid-1/stream"
          duration={20}
          seekTime={null}
          seekSeq={0}
          heatmapData={[]}
          moments={[]}
        />
      </LanguageProvider>
    );

    const videoEl = container.querySelector("video") as HTMLVideoElement;
    expect(videoEl).toBeTruthy();

    rerender(
      <LanguageProvider>
        <VideoPlayer
          streamUrl="/api/v1/videos/vid-2/stream"
          duration={25}
          seekTime={12.5}
          seekSeq={1}
          heatmapData={[]}
          moments={[]}
        />
      </LanguageProvider>
    );

    // Before loadedmetadata fires on the new source, native element currentTime has NOT been forced
    expect(videoEl.currentTime).toBe(0);

    fireEvent.loadedMetadata(videoEl);
    expect(videoEl.currentTime).toBe(12.5);
  });
});
