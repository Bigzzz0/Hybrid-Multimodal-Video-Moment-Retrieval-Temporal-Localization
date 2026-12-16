import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { LanguageProvider } from "@/lib/language";
import type { VideoMetadata } from "@/lib/types";
import { VideoSidebar } from "@/components/sidebar/VideoSidebar";
import { DeleteVideoModal } from "./DeleteVideoModal";

const gate: VideoMetadata = {
  id: "gate-1", filename: "North-Gate.mp4", duration_sec: 3723, resolution: "1920x1080",
  fps: 29.97, total_frames: 112000, ingestion_phase: "phase1_ready", created_at: "", filepath: "",
};
const street = { ...gate, id: "road-2", filename: "street.mp4", ingestion_phase: "indexing" };

afterEach(() => {
  cleanup();
  localStorage.removeItem("videomoment_lang");
});

it("keeps selection independent of filters, matches counts to the query, and restores filter focus", () => {
  localStorage.setItem("videomoment_lang", "en");
  const onSelectVideo = vi.fn();
  render(
    <LanguageProvider>
      <VideoSidebar videos={[gate, street]} selectedVideo={gate} onSelectVideo={onSelectVideo}
        onOpenUpload={vi.fn()} onRequestDelete={vi.fn()} />
    </LanguageProvider>
  );
  const query = screen.getByRole("searchbox");
  const category = screen.getByRole("combobox");
  fireEvent.change(query, { target: { value: " STREET " } });
  expect(screen.getByRole("option", { name: "Gate / Entrance (0)" })).toBeInTheDocument();
  expect(screen.getByRole("status")).toHaveTextContent("Videos (1 / 2)");
  expect(screen.getByText(/Selected video is outside/)).toHaveTextContent(gate.filename);
  fireEvent.change(category, { target: { value: "gate" } });
  expect(screen.getByText("No matching videos found")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
  expect(query).toHaveFocus();
  expect(category).toHaveValue("all");
  expect(query).toHaveValue("");
  expect(screen.getByRole("button", { current: true })).toHaveTextContent("01:02:03 · 1920x1080 · 29.97 fps");
  fireEvent.change(query, { target: { value: "north" } });
  fireEvent.keyDown(query, { key: "Escape" });
  expect(query).toHaveValue("");
  expect(onSelectVideo).not.toHaveBeenCalled();
});

it("disambiguates identical filenames and targets only the intended video for deletion", () => {
  const duplicate = { ...gate, id: "gate-2", ingestion_phase: "", fps: NaN, duration_sec: Infinity };
  const onRequestDelete = vi.fn();
  const onSelectVideo = vi.fn();
  render(
    <LanguageProvider>
      <VideoSidebar videos={[gate, duplicate]} selectedVideo={gate} onSelectVideo={onSelectVideo}
        onOpenUpload={vi.fn()} onRequestDelete={onRequestDelete} />
    </LanguageProvider>
  );
  expect(screen.getByText("ไม่ทราบสถานะ")).toBeInTheDocument();
  expect(screen.queryByText(/NaN|Infinity/)).not.toBeInTheDocument();
  const remove = screen.getByRole("button", { name: /ลบวิดีโอ.*gate-2/ });
  fireEvent.click(remove);
  expect(remove).toHaveFocus();
  expect(onRequestDelete).toHaveBeenCalledWith(duplicate);
  expect(onSelectVideo).not.toHaveBeenCalled();
});

it("defaults to cancel, blocks dismissal while deleting, and restores focus and scrolling", () => {
  // jsdom has a dialog element but no native top-layer methods.
  const proto = HTMLDialogElement.prototype;
  const original = { showModal: proto.showModal, close: proto.close };
  proto.showModal = function () { this.open = true; };
  proto.close = function () { this.open = false; };
  const trigger = document.createElement("button");
  document.body.append(trigger);
  trigger.focus();
  const initialOverflow = document.body.style.overflow;
  document.body.style.overflow = "auto";
  try {
    const onCancel = vi.fn();
    const onConfirm = vi.fn();
    const modal = (isDeleting: boolean, deleteError: string | null = null) => (
      <LanguageProvider>
        <DeleteVideoModal video={gate} {...{ isDeleting, deleteError, onCancel, onConfirm }} />
      </LanguageProvider>
    );
    const view = render(modal(false));
    const dialog = screen.getByRole("dialog", { name: "ลบวิดีโอนี้ถาวรไหม?" });
    expect(dialog).toHaveAccessibleDescription(/North-Gate.mp4.*คลิปที่ส่งออก/);
    expect(dialog).toHaveTextContent("ID: gate-1");
    expect(document.body.style.overflow).toBe("hidden");
    const cancel = screen.getByRole("button", { name: "ยกเลิก" });
    expect(cancel).toHaveFocus();
    const confirm = screen.getByRole("button", { name: "ลบถาวร" });
    fireEvent.click(confirm);
    view.rerender(modal(true));
    expect(cancel).toBeDisabled();
    expect(confirm).toBeDisabled();
    fireEvent.click(confirm);
    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(onCancel).not.toHaveBeenCalled();
    view.rerender(modal(false, "Try again"));
    expect(screen.getByRole("alert")).toHaveTextContent("Try again");
    expect(cancel).toHaveFocus();
    fireEvent(dialog, new Event("cancel", { cancelable: true }));
    expect(onCancel).toHaveBeenCalledOnce();
    view.unmount();
    expect(trigger).toHaveFocus();
    expect(document.body.style.overflow).toBe("auto");
  } finally {
    cleanup();
    Object.assign(proto, original);
    trigger.remove();
    document.body.style.overflow = initialOverflow;
  }
});
