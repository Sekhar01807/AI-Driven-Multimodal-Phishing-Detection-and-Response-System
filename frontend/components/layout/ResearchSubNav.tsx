"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";

const RESEARCH_TABS = [
  { href: "/performance", label: "Performance" },
  { href: "/explainability", label: "Explainability" },
  { href: "/modality-comparison", label: "Modalities" },
  { href: "/robustness", label: "Robustness" },
  { href: "/dataset-insights", label: "Datasets" },
  { href: "/settings", label: "Models" },
  { href: "/methodology", label: "Methodology" },
];

export function ResearchSubNav() {
  const pathname = usePathname();
  return (
    <div className="flex flex-wrap gap-1 border-b border-slate-200 pb-3">
      {RESEARCH_TABS.map((tab) => {
        const active = pathname === tab.href;
        return (
          <Link
            key={tab.href}
            href={tab.href}
            className={cn(
              "rounded-md px-3 py-1.5 text-xs font-medium transition-colors",
              active
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            )}
          >
            {tab.label}
          </Link>
        );
      })}
    </div>
  );
}
