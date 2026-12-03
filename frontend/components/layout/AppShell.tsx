"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  ClipboardCheck,
  Database,
  FileText,
  History,
  LayoutDashboard,
  Menu,
  ScanSearch,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import { apiClient } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { ReadinessResponse } from "@/types/api";

const NAV_ITEMS = [
  { href: "/overview", label: "Overview", icon: LayoutDashboard },
  { href: "/analyze", label: "Analyse Webpage", icon: ScanSearch },
  { href: "/explainability", label: "Explainability", icon: Sparkles },
  { href: "/history", label: "Scan History", icon: History },
  { href: "/performance", label: "Model Performance", icon: BarChart3 },
  { href: "/robustness", label: "Robustness", icon: ShieldAlert },
  { href: "/dataset-insights", label: "Dataset Insights", icon: Database },
  { href: "/reports", label: "Reports", icon: FileText },
  { href: "/review-queue", label: "Review Queue", icon: ClipboardCheck },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);

  useEffect(() => {
    let active = true;
    apiClient.getReadiness().then((r) => {
      if (active) setReadiness(r);
    });
    return () => {
      active = false;
    };
  }, []);

  const currentItem =
    NAV_ITEMS.find((item) => pathname.startsWith(item.href)) ||
    (pathname.startsWith("/analysis/")
      ? { label: "Analysis Detail", href: pathname }
      : { label: "Overview", href: "/overview" });

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex">
        <div className="flex h-16 items-center gap-2.5 border-b border-slate-200 px-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-700 text-white">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-slate-900">
              PhishGuard ML
            </p>
            <p className="truncate text-[11px] text-slate-500">
              Multimodal Detection
            </p>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active =
              pathname === item.href || pathname.startsWith(`${item.href}/`);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
                  active
                    ? "bg-blue-50 text-blue-800"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                )}
              >
                <Icon
                  className={cn(
                    "h-4 w-4 shrink-0",
                    active ? "text-blue-700" : "text-slate-400"
                  )}
                />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="border-t border-slate-200 p-4 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-medium text-slate-600">Inference Engine</span>
            {readiness === null ? (
              <span className="text-slate-400">Checking...</span>
            ) : readiness.ready ? (
              <span className="inline-flex items-center gap-1 font-medium text-emerald-700">
                <Activity className="h-3.5 w-3.5" /> Ready
              </span>
            ) : (
              <span className="font-medium text-rose-700">Unavailable</span>
            )}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Offline policy simulation mode. No live network blocking.
          </p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex w-64 flex-col bg-white shadow-xl">
            <div className="flex h-16 items-center justify-between border-b border-slate-200 px-4">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-5 w-5 text-blue-700" />
                <span className="text-sm font-semibold">PhishGuard ML</span>
              </div>
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileOpen(false)}
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <nav className="flex-1 space-y-1 p-3">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={() => setMobileOpen(false)}
                    className={cn(
                      "flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium",
                      active
                        ? "bg-blue-50 text-blue-800"
                        : "text-slate-600 hover:bg-slate-100"
                    )}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{item.label}</span>
                  </Link>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-slate-200 bg-white/95 px-4 backdrop-blur-xs sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div>
              <h1 className="text-base font-semibold text-slate-900">
                {currentItem.label}
              </h1>
              <p className="hidden text-xs text-slate-500 sm:block">
                AI-Driven Multimodal Phishing Detection & Response System
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {readiness && !readiness.ready && (
              <span className="rounded-md border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-medium text-rose-800">
                Backend / DB Offline
              </span>
            )}
            <Link
              href="/analyze"
              className="inline-flex h-9 items-center gap-2 rounded-lg bg-blue-700 px-3.5 text-xs font-medium text-white shadow-xs hover:bg-blue-800"
            >
              <ScanSearch className="h-3.5 w-3.5" />
              New Analysis
            </Link>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          {children}
        </main>
      </div>
    </div>
  );
}
