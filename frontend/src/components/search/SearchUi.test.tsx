import { createRef } from "react";
import { LanguageProvider } from "@/lib/language";
import { SearchSection } from "./SearchSection";
import { SearchEmptyState } from "./SearchEmptyState";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MomentScore } from "./MomentScore";
import { SearchWarningBanner } from "./SearchWarningBanner";
import { MomentEvidenceBreakdown } from "./MomentEvidenceBreakdown";
import { uniqueWarnings } from "@/lib/ui";

afterEach(cleanup);

describe("search result UI contract", () => {
  it("renders rank score without a misleading confidence percent", () => {
    render(<MomentScore score={0.9} calibrated={false} />);
    expect(screen.getByText("Rank score 0.900")).toBeInTheDocument();
    expect(screen.queryByText(/90%/)).not.toBeInTheDocument();
  });

  it("renders calibrated confidence only when calibration is available", () => {
    render(<MomentScore score={0.9} calibrated />);
    expect(screen.getByText("90%")).toBeInTheDocument();
  });

  it("deduplicates and maps warnings into one actionable banner", () => {
    render(<SearchWarningBanner warnings={uniqueWarnings(["calibration_missing", "calibration_missing"])} />);
    expect(screen.getAllByText(/ยังไม่ได้ calibrate คะแนน/)).toHaveLength(1);
  });

  it("localizes the warning and makes clear that reindexing opens import", () => {
    const onReindex = vi.fn();
    localStorage.setItem("videomoment_lang", "en");
    try {
      render(
        <LanguageProvider>
          <SearchWarningBanner warnings={uniqueWarnings(["reindex_required", "new_diagnostic"])} onReindex={onReindex} />
        </LanguageProvider>
      );
      expect(screen.getByRole("status")).toHaveTextContent("Import this video again");
      expect(screen.getByRole("status")).toHaveTextContent("Search notice: new_diagnostic");
      fireEvent.click(screen.getByRole("button", { name: "Open video import" }));
      expect(onReindex).toHaveBeenCalledTimes(1);
    } finally {
      localStorage.removeItem("videomoment_lang");
    }
  });

  it("does not fabricate a verifier score in Fast mode", () => {
    render(<MomentEvidenceBreakdown breakdown={{ visual: 0.5, verifier: 0 }} showVerifier={false} />);
    expect(screen.getByText("—")).toBeInTheDocument();
  });
});

describe("search entry", () => {
  function renderSearch(query: string, onSearch = vi.fn(), onChange = vi.fn()) {
    return render(
      <LanguageProvider>
        <SearchSection
          searchQuery={query}
          onSearchQueryChange={onChange}
          onSearch={onSearch}
          isSearching={false}
          searchProfile="fast"
          onSearchProfileChange={vi.fn()}
          videoId="video-1"
          videoCount={1}
          searchInputRef={createRef<HTMLInputElement>()}
          recentQueries={["red bicycle"]}
          captionStatus={null}
          isCaptionRunning={false}
          isCaptionSubmitting={false}
          isCaptionCancelling={false}
          onRebuildCaptions={vi.fn()}
          onCancelCaptions={vi.fn()}
        />
        <SearchEmptyState state="no_match" />
      </LanguageProvider>
    );
  }

  it("connects the no-match action to the editable query and closes examples on Escape", () => {
    const query = "นักเรียนถือกระเป๋าเดินผ่านประตูหน้าห้องเรียน";
    const onSearch = vi.fn();
    renderSearch(query, onSearch);
    const input = screen.getByRole("textbox");
    const edit = screen.getByRole("link", { name: /แก้ไขคำค้น|Edit query/ });
    expect(edit).toHaveAttribute("href", "#" + input.id);
    expect(input).toHaveValue(query);

    const examples = screen.getByRole("button", { name: /ตัวอย่างคำค้น|Example Queries/ });
    fireEvent.click(examples);
    const recent = screen.getByRole("button", { name: "red bicycle" });
    recent.focus();
    fireEvent.keyDown(recent, { key: "Escape" });
    expect(examples).toHaveFocus();
    expect(examples).toHaveAttribute("aria-expanded", "false");
    expect(input).toHaveValue(query);
    expect(onSearch).not.toHaveBeenCalled();

    fireEvent.click(examples);
    fireEvent.submit(screen.getByRole("search"));
    expect(examples).toHaveAttribute("aria-expanded", "false");
    expect(onSearch).toHaveBeenCalledTimes(1);
  });

  it("blocks blank and composing searches, then runs an explicit suggestion", () => {
    const onSearch = vi.fn();
    const onChange = vi.fn();
    renderSearch("   ", onSearch, onChange);

    expect(screen.getByRole("button", { name: /ค้นหาช่วงเวลา|Search Moments/i })).toBeDisabled();
    fireEvent.submit(screen.getByRole("search"));
    expect(onSearch).not.toHaveBeenCalled();

    const input = screen.getByRole("textbox");
    fireEvent.compositionStart(input);
    fireEvent.change(input, { target: { value: "คนวิ่ง" } });
    expect(fireEvent.keyDown(input, { key: "Enter", isComposing: true })).toBe(false);
    fireEvent.compositionEnd(input);
    expect(fireEvent.keyDown(input, { key: "Enter" })).toBe(true);
    expect(onSearch).not.toHaveBeenCalled();

    const examples = screen.getByRole("button", { name: /ตัวอย่างคำค้น|Example Queries/i });
    expect(examples).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("button", { name: "red bicycle" })).not.toBeInTheDocument();
    fireEvent.click(examples);
    fireEvent.click(screen.getByRole("button", { name: "red bicycle" }));
    expect(onChange).toHaveBeenCalledWith("red bicycle");
    expect(onSearch).toHaveBeenCalledTimes(1);
    expect(onSearch).toHaveBeenCalledWith("red bicycle");
    expect(examples).toHaveAttribute("aria-expanded", "false");
  });
});
