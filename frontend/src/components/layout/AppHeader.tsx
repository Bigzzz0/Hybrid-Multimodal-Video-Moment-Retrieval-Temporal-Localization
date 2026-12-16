"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Video, Sun, Moon, Sliders, Keyboard, Tv, AlertTriangle, Search, MoreHorizontal } from "lucide-react";
import { useLanguage } from "@/lib/language";

interface AppHeaderProps {
  isCinemaMode: boolean;
  onToggleCinemaMode: () => void;
  onOpenHotkeys: () => void;
  onOpenSettings: () => void;
  activeVideoId?: string | null;
}

export const AppHeader: React.FC<AppHeaderProps> = ({
  isCinemaMode,
  onToggleCinemaMode,
  onOpenHotkeys,
  onOpenSettings,
  activeVideoId,
}) => {
  const pathname = usePathname() || "/";
  const [isDark, setIsDark] = useState<boolean>(true);
  const [actionsOpen, setActionsOpen] = useState(false);
  const actionsRef = useRef<HTMLDivElement>(null);
  const actionsButtonRef = useRef<HTMLButtonElement>(null);
  const { language, setLanguage, t } = useLanguage();
  const hasPageShortcuts = pathname === "/";
  const shortcutLabel = language === "th" ? "ปุ่มลัด" : "Shortcuts";
  const querySuffix = activeVideoId ? `?videoId=${encodeURIComponent(activeVideoId)}` : "";

  useEffect(() => {
    try {
      const isCurrentlyDark = document.documentElement.classList.contains("dark");
      setIsDark(isCurrentlyDark);
    } catch (_) {}
  }, []);

  useEffect(() => {
    if (!actionsOpen) return;
    const dismissOutside = (event: PointerEvent | FocusEvent) => {
      if (event.target instanceof Node && !actionsRef.current?.contains(event.target)) {
        setActionsOpen(false);
      }
    };
    const dismissOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && actionsRef.current?.contains(document.activeElement)) {
        event.stopPropagation();
        setActionsOpen(false);
        actionsButtonRef.current?.focus();
      }
    };
    const desktop = window.matchMedia("(min-width: 1024px)");
    const resetOnDesktop = () => {
      if (desktop.matches) setActionsOpen(false);
    };
    document.addEventListener("pointerdown", dismissOutside);
    document.addEventListener("focusin", dismissOutside);
    document.addEventListener("keydown", dismissOnEscape, true);
    desktop.addEventListener("change", resetOnDesktop);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside);
      document.removeEventListener("focusin", dismissOutside);
      document.removeEventListener("keydown", dismissOnEscape, true);
      desktop.removeEventListener("change", resetOnDesktop);
    };
  }, [actionsOpen]);

  const runAction = (action: () => void) => {
    if (actionsOpen) {
      setActionsOpen(false);
      actionsButtonRef.current?.focus();
    }
    action();
  };

  const toggleTheme = (dark: boolean) => {
    setIsDark(dark);
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("theme", dark ? "dark" : "light");
    } catch {
      // Theme switching still works when storage is unavailable.
    }
  };

  return (
    <header className="relative z-40 lg:sticky lg:top-0 w-full border-b border-[var(--line)] bg-[var(--panel)] px-4 py-2.5 transition-colors">
      <div className="mx-auto grid max-w-[1680px] grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-2 lg:grid-cols-[minmax(0,1fr)_auto_auto] lg:gap-x-4">
        {/* Brand Logo & Title */}
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[var(--accent)] text-[var(--accent-text)] shadow-sm">
            <Video className="h-5 w-5 fill-current" />
          </div>
          <div className="min-w-0">
            <h1 className="text-sm font-semibold tracking-tight text-[var(--text)] sm:text-base">
              {t("header.title")}
            </h1>
            <p className="hidden text-xs text-[var(--text-muted)] sm:block">
              {t("header.subtitle")}
            </p>
          </div>
        </div>

        {/* Navigation Tabs (Moment Search vs Anomaly Screening) */}
        <nav aria-label={language === "th" ? "เมนูหลัก" : "Main navigation"} className="col-span-2 row-start-2 flex items-center gap-1 rounded-xl border border-[var(--line)] bg-[var(--bg)] p-1 lg:col-span-1 lg:row-start-1 lg:col-start-2">
          <Link
            href={`/${querySuffix}`}
            aria-current={pathname === "/" ? "page" : undefined}
            className={`flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs lg:flex-none lg:px-3 font-medium transition-all ${
              pathname === "/"
                ? "bg-[var(--panel)] text-[var(--accent)] shadow-sm font-semibold"
                : "text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            <Search className="h-3.5 w-3.5" />
            <span>{language === "th" ? "ค้นหาโมเมนต์" : "Moment Search"}</span>
          </Link>
          <Link
            href={`/events${querySuffix}`}
            aria-current={pathname.startsWith("/events") ? "page" : undefined}
            className={`flex min-h-11 flex-1 items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs lg:flex-none lg:px-3 font-medium transition-all ${
              pathname.startsWith("/events")
                ? "bg-[var(--panel)] text-[var(--accent)] shadow-sm font-semibold"
                : "text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
            <span>{language === "th" ? "ตรวจจับสิ่งผิดปกติ" : "Anomaly Screening"}</span>
          </Link>
        </nav>

        {/* Header Right Actions */}
        <div ref={actionsRef} className="relative col-start-2 row-start-1 lg:col-start-3">
          <button
            ref={actionsButtonRef}
            type="button"
            aria-expanded={actionsOpen}
            aria-controls="workspace-header-actions"
            onClick={() => setActionsOpen((open) => !open)}
            className="inline-flex min-h-11 items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--card-bg)] px-3 text-sm font-medium text-[var(--text)] hover:border-[var(--line-strong)] lg:hidden"
          >
            <MoreHorizontal className="h-4 w-4" aria-hidden="true" />
            {language === "th" ? "เครื่องมือ" : "Tools"}
          </button>
          <div id="workspace-header-actions"
            className={`${actionsOpen ? "flex" : "hidden"} absolute right-0 top-full z-10 mt-2 max-h-[calc(100dvh-5rem)] w-60 max-w-[calc(100vw-2rem)] flex-col overflow-y-auto overscroll-contain items-stretch gap-2 rounded-2xl border border-[var(--line-strong)] bg-[var(--panel)] p-2 text-sm shadow-[var(--shadow-md)] lg:static lg:mt-0 lg:flex lg:max-h-none lg:w-auto lg:overflow-visible lg:max-w-none lg:flex-row lg:items-center lg:border-0 lg:bg-transparent lg:p-0 lg:text-xs lg:shadow-none`}
          >
          {/* Cinema Mode */}
          <button
            type="button"
            onClick={() => runAction(onToggleCinemaMode)}
            aria-pressed={isCinemaMode}
            className={`flex min-h-11 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-medium transition-colors ${
              isCinemaMode
                ? "border-[var(--accent)] bg-[var(--accent-subtle)] text-[var(--accent)]"
                : "border-[var(--line)] bg-[var(--card-bg)] text-[var(--text)] hover:border-[var(--line-strong)]"
            }`}
            aria-label={t("header.cinemaMode")}
            aria-keyshortcuts={hasPageShortcuts ? "T" : undefined}
            title={hasPageShortcuts ? t("header.cinemaModeTooltip") : t("header.cinemaMode")}
          >
            <Tv className="h-3.5 w-3.5" />
            <span className="lg:hidden xl:inline">{t("header.cinemaMode")}</span>
          </button>

          {/* Hotkeys */}
          <button
            type="button"
            onClick={() => runAction(onOpenHotkeys)}
            className="flex min-h-11 items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--card-bg)] px-2.5 py-1.5 font-medium text-[var(--text)] transition-colors hover:border-[var(--line-strong)]"
            aria-label={shortcutLabel}
            aria-haspopup="dialog"
            aria-keyshortcuts={hasPageShortcuts ? "Shift+/" : undefined}
            title={hasPageShortcuts ? t("header.hotkeysTooltip") : shortcutLabel}
          >
            <Keyboard aria-hidden="true" className="size-4 text-[var(--accent)]" />
            <span className="lg:hidden xl:inline">{shortcutLabel}</span>
            {hasPageShortcuts && (
              <kbd aria-hidden="true" className="ml-auto rounded border border-[var(--line-strong)] bg-[var(--bg)] px-1.5 font-mono text-xs text-[var(--text-muted)] lg:hidden xl:inline">?</kbd>
            )}
          </button>

          {/* Settings / Dev Panel */}
          <button
            type="button"
            onClick={() => runAction(onOpenSettings)}
            className="flex min-h-11 items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--card-bg)] px-2.5 py-1.5 font-medium text-[var(--text)] transition-colors hover:border-[var(--line-strong)]"
            aria-label={t("header.settings")}
            title={t("header.settingsTooltip")}
          >
            <Sliders className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span className="lg:hidden xl:inline">{t("header.settings")}</span>
          </button>

          {/* Language Switcher Pill [ TH | EN ] */}
          <div className="flex items-center rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
            <button
              type="button"
              onClick={() => setLanguage("th")}
              aria-pressed={language === "th"}
              className={`flex min-h-10 flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-all ${
                language === "th"
                  ? "bg-[var(--panel)] text-[var(--accent)] shadow-sm font-bold"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
              aria-label="ภาษาไทย"
              title="สลับเป็นภาษาไทย"
            >
              <span>TH</span>
            </button>
            <button
              type="button"
              onClick={() => setLanguage("en")}
              aria-pressed={language === "en"}
              className={`flex min-h-10 flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-all ${
                language === "en"
                  ? "bg-[var(--panel)] text-[var(--accent)] shadow-sm font-bold"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
              aria-label="English"
              title="Switch to English"
            >
              <span>EN</span>
            </button>
          </div>

          {/* Theme Toggle (Light / Dark Pill) */}
          <div className="flex items-center rounded-lg border border-[var(--line)] bg-[var(--bg)] p-0.5">
            <button
              type="button"
              onClick={() => toggleTheme(false)}
              aria-pressed={!isDark}
              className={`flex min-h-10 flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-all ${
                !isDark
                  ? "bg-[var(--panel)] text-[var(--text)] shadow-sm font-semibold"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
              aria-label={t("header.theme.light")}
              title={t("header.theme.lightTooltip")}
            >
              <Sun className="h-3 w-3 text-amber-500" />
              <span className="lg:hidden xl:inline">{t("header.theme.light")}</span>
            </button>
            <button
              type="button"
              onClick={() => toggleTheme(true)}
              aria-pressed={isDark}
              className={`flex min-h-10 flex-1 items-center justify-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-all ${
                isDark
                  ? "bg-[var(--panel)] text-[var(--text)] shadow-sm font-semibold"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
              aria-label={t("header.theme.dark")}
              title={t("header.theme.darkTooltip")}
            >
              <Moon className="h-3 w-3 text-cyan-400" />
              <span className="lg:hidden xl:inline">{t("header.theme.dark")}</span>
            </button>
          </div>
          </div>
        </div>
      </div>
    </header>
  );
};
