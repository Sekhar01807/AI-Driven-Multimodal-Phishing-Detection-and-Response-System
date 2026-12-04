"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  BookOpen,
  ClipboardCheck,
  Database,
  FileText,
  GitCompare,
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

interface NavItem {
  href: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const OPERATIONS_NAV: NavItem[] = [
  { href: "/overview", label: "Overview", icon: LayoutDashboard },
  { href: "/analyze", label: "Analyse", icon: ScanSearch },
  { href: "/history", label: "Investigations", icon: History },
  { href: "/review-queue", label: "Review Queue", icon: ClipboardCheck },
  { href: "/reports", label: "Reports", icon: FileText },
];

const RESEARCH_NAV: NavItem[] = [
  { href: "/performance", label: "Model Performance", icon: BarChart3 },
  { href: "/explainability", label: "Explainability", icon: Sparkles },
  { href: "/modality-comparison", label: "Modality Comparison", icon: GitCompare },
  { href: "/dataset-insights", label: "Dataset Insights", icon: Database },
  { href: "/robustness", label: "Robustness Analysis", icon: ShieldAlert },
  { href: "/settings", label: "Model Versions", icon: Settings },
  { href: "/methodology", label: "Research Methodology", icon: BookOpen },
];

const ALL_NAV = [...OPERATIONS_NAV, ...RESEARCH_NAV];

function NavSection({
  title,
  items,
  pathname,
  onNavigate,
}: {
  title: string;
  items: NavItem[];
  pathname: string;
  onNavigate?: () => void;
}) {
  return (
    <div className="space-y-1">
      <p className="px-2.5 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
        {title}
      </p>
      {items.map((item) => {
        const Icon = item.icon;
        const active =
          pathname === item.href || pathname.startsWith(`${item.href}/`);
        return (
          <Link
            key={item.href}
            href={item.href}
            onClick={onNavigate}
            className={cn(
              "flex items-center gap-2.5 rounded-md px-2.5 py-1.5 text-[13px] font-medium transition-colors duration-150",
              active
                ? "bg-blue-50/90 text-blue-700"
                : "text-slate-600 hover:bg-slate-100/80 hover:text-slate-900"
            )}
          >
            <Icon
              className={cn(
                "h-4 w-4 shrink-0",
                active ? "text-blue-700" : "text-slate-400"
              )}
            />
            <span className="truncate">{item.label}</span>
          </Link>
        );
      })}
    </div>
  );
}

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

  const isResearchRoute = RESEARCH_NAV.some(
    (item) => pathname === item.href || pathname.startsWith(`${item.href}/`)
  );

  const currentItem =
    ALL_NAV.find(
      (item) => pathname === item.href || pathname.startsWith(`${item.href}/`)
    ) ||
    (pathname.startsWith("/analysis/")
      ? { label: "Investigation Detail", href: pathname }
      : { label: "Overview", href: "/overview" });

  return (
    <div className="flex min-h-screen bg-[#fafafb] text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-200/90 bg-white lg:flex">
        <div className="flex h-14 items-center gap-2.5 border-b border-slate-200/80 px-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-md bg-slate-900 text-white">
            <ShieldCheck className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold tracking-tight text-slate-900">
              PhishGuard
            </p>
            <p className="truncate text-[11px] text-slate-500">
              Security Investigation
            </p>
          </div>
        </div>

        <nav
          className="flex-1 space-y-5 overflow-y-auto px-3 py-4"
          aria-label="Primary Navigation"
        >
          <NavSection
            title="Security Operations"
            items={OPERATIONS_NAV}
            pathname={pathname}
          />
          <div className="border-t border-slate-100 pt-4">
            <NavSection
              title="Research & Intelligence"
              items={RESEARCH_NAV}
              pathname={pathname}
            />
          </div>
        </nav>

        <div className="border-t border-slate-200/80 px-4 py-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-medium text-slate-600">ML Engine</span>
            {readiness === null ? (
              <span className="text-[11px] text-slate-400">Checking...</span>
            ) : readiness.ready ? (
              <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700">
                <Activity className="h-3 w-3" /> Operational
              </span>
            ) : (
              <span className="text-[11px] font-medium text-rose-700">
                Offline
              </span>
            )}
          </div>
          <p className="mt-1 text-[11px] leading-snug text-slate-400">
            Offline policy simulation · No live network blocking
          </p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/35"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex w-64 flex-col bg-white shadow-xl">
            <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-slate-900" />
                <span className="text-sm font-semibold text-slate-900">
                  PhishGuard
                </span>
              </div>
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileOpen(false)}
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
              <NavSection
                title="Security Operations"
                items={OPERATIONS_NAV}
                pathname={pathname}
                onNavigate={() => setMobileOpen(false)}
              />
              <div className="border-t border-slate-100 pt-4">
                <NavSection
                  title="Research & Intelligence"
                  items={RESEARCH_NAV}
                  pathname={pathname}
                  onNavigate={() => setMobileOpen(false)}
                />
              </div>
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-slate-200/80 bg-white/95 px-4 backdrop-blur-xs sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileOpen(true)}
              className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold tracking-tight text-slate-900">
                {currentItem.label}
              </span>
              <span className="hidden rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] font-medium text-slate-500 sm:inline-block">
                {isResearchRoute ? "Research & Intelligence" : "Security Operations"}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {readiness && !readiness.ready && (
              <span className="rounded-md border border-rose-200 bg-rose-50 px-2 py-1 text-[11px] font-medium text-rose-800">
                API / DB Offline
              </span>
            )}
            <Link
              href="/analyze"
              className="inline-flex h-8 items-center gap-1.5 rounded-md bg-blue-700 px-3 text-xs font-medium text-white transition-colors hover:bg-blue-800"
            >
              <ScanSearch className="h-3.5 w-3.5" />
              Analyse URL
            </Link>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 p-4 sm:p-6">
          {children}
        </main>
      </div>
    </div>
  );
}
