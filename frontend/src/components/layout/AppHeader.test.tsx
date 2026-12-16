import { useState } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { usePathname } from "next/navigation";
import { LanguageProvider } from "@/lib/language";
import { ShortcutModal } from "@/components/ui/ShortcutModal";
import { AppHeader } from "./AppHeader";

vi.mock("next/navigation", () => ({ usePathname: vi.fn() }));

function WorkspaceHeader() {
  const [open, setOpen] = useState(false);
  return (
    <LanguageProvider>
      <AppHeader
        isCinemaMode={false}
        onToggleCinemaMode={() => {}}
        onOpenHotkeys={() => setOpen(true)}
        onOpenSettings={() => {}}
      />
      <ShortcutModal isOpen={open} onClose={() => setOpen(false)} />
    </LanguageProvider>
  );
}

beforeEach(() => {
  vi.mocked(usePathname).mockReturnValue("/");
  vi.stubGlobal("matchMedia", () => new EventTarget());
  // jsdom does not implement native modal opening or initial focus.
  Object.assign(HTMLDialogElement.prototype, {
    showModal(this: HTMLDialogElement) {
      this.open = true;
      this.querySelector("button")?.focus();
    },
    close(this: HTMLDialogElement) {
      this.open = false;
    },
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  document.body.style.overflow = "";
});

it("opens localized shortcuts from Tools and restores focus and scroll on native Escape", () => {
  document.body.style.overflow = "auto";
  render(<WorkspaceHeader />);
  const tools = screen.getByRole("button", { name: "เครื่องมือ" });
  fireEvent.click(tools);
  const help = screen.getByRole("button", { name: "ปุ่มลัด" });
  expect(help).toHaveAttribute("aria-haspopup", "dialog");
  expect(help).toHaveTextContent("?");
  help.focus();
  fireEvent.click(help);
  expect(tools).toHaveAttribute("aria-expanded", "false");
  const dialog = screen.getByRole("dialog", { name: "ปุ่มลัดบนแป้นพิมพ์" });
  expect(within(dialog).getByRole("button", { name: "ปิดหน้าต่างปุ่มลัด" })).toHaveFocus();
  expect(within(dialog).getByText("Ctrl+K")).toBeInTheDocument();
  expect(within(dialog).getByText("⌘K")).toBeInTheDocument();
  expect(within(dialog).getByText("เมื่อโฟกัสแท็บผลลัพธ์")).toBeInTheDocument();
  expect(document.body.style.overflow).toBe("hidden");
  fireEvent(dialog, new Event("cancel", { cancelable: true }));
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(tools).toHaveFocus();
  expect(document.body.style.overflow).toBe("auto");
});

it("shows alert navigation rather than unsupported search shortcuts on the screening page", () => {
  vi.mocked(usePathname).mockReturnValue("/events");
  window.localStorage.setItem("videomoment_lang", "en");
  render(<WorkspaceHeader />);
  const help = screen.getByRole("button", { name: "Shortcuts" });
  expect(help).not.toHaveAttribute("aria-keyshortcuts");
  expect(screen.getByRole("button", { name: "Cinema Mode" })).not.toHaveAttribute("aria-keyshortcuts");
  help.focus();
  fireEvent.click(help);
  const dialog = screen.getByRole("dialog", { name: "Keyboard shortcuts" });
  expect(within(dialog).getByText("Previous / next alert")).toBeInTheDocument();
  expect(within(dialog).getByText("Home")).toBeInTheDocument();
  expect(within(dialog).getByText("Space")).toBeInTheDocument();
  for (const key of ["Ctrl+K", "T", "?", "["]) expect(within(dialog).queryByText(key)).toBeNull();
  fireEvent.click(within(dialog).getByRole("button", { name: "Close keyboard shortcuts" }));
  expect(help).toHaveFocus();
});

it("dismisses Tools when keyboard focus leaves without pulling focus back", () => {
  render(<WorkspaceHeader />);
  const tools = screen.getByRole("button", { name: "เครื่องมือ" });
  fireEvent.click(tools);
  expect(tools).toHaveAttribute("aria-expanded", "true");
  const link = screen.getByRole("link", { name: "ค้นหาโมเมนต์" });
  act(() => link.focus());
  expect(tools).toHaveAttribute("aria-expanded", "false");
  expect(link).toHaveFocus();
});
