import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import type { AnalysisMode, DecisionOutcome } from "@/types/api";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatScore(score: number | null | undefined, digits = 4): string {
  if (score === null || score === undefined || Number.isNaN(score)) {
    return "—";
  }
  return score.toFixed(digits);
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function decisionBadgeStyle(decision: DecisionOutcome | string): string {
  switch (decision) {
    case "ALLOW":
      return "bg-emerald-50 text-emerald-700 border-emerald-200/80";
    case "WARN":
      return "bg-amber-50 text-amber-800 border-amber-200/80";
    case "SIMULATE_BLOCK":
      return "bg-rose-50 text-rose-700 border-rose-200/80";
    case "REVIEW_REQUIRED":
    default:
      return "bg-slate-100 text-slate-700 border-slate-300/80";
  }
}

export function decisionDisplayLabel(decision: DecisionOutcome | string): string {
  switch (decision) {
    case "SIMULATE_BLOCK":
      return "SIMULATE_BLOCK (Offline Policy)";
    case "REVIEW_REQUIRED":
      return "REVIEW_REQUIRED";
    case "WARN":
      return "WARN";
    case "ALLOW":
      return "ALLOW";
    default:
      return decision;
  }
}

export function recommendedNextAction(
  decision: DecisionOutcome | string,
  mode: AnalysisMode | string
): { title: string; detail: string } {
  switch (decision) {
    case "SIMULATE_BLOCK":
      return {
        title: "Escalate & Quarantine (Simulated Block)",
        detail:
          "Fused score exceeds the high-risk policy cutoff (0.6097). In an offline policy simulation this maps to containment; verify domain ownership before any manual blocklist action.",
      };
    case "WARN":
      return {
        title: "Proceed with Caution / Step-Up Verification",
        detail:
          "Fused score falls in the moderate-risk band (0.1765–0.6097). Inspect the contributing URL, HTML, and visual indicators before trusting credentials or links.",
      };
    case "ALLOW":
      return {
        title: "Low Risk Indicated — No Action Required",
        detail:
          "Fused score is below the warning threshold (0.1765). Note that model outputs are uncalibrated indices and do not guarantee safety.",
      };
    case "REVIEW_REQUIRED":
    default:
      return {
        title: "Route to Analyst Review Queue",
        detail:
          mode === "url_only"
            ? "Only the URL modality was supplied. Upload matching HTML source and a webpage screenshot for full multimodal scoring, or triage manually in the Review Queue."
            : "Incomplete modality evidence prevented full late fusion. Supply all three modalities or record manual triage notes in the Review Queue.",
      };
  }
}

export function analysisModeLabel(mode: AnalysisMode | string): string {
  switch (mode) {
    case "full_multimodal":
      return "Full Multimodal";
    case "url_only":
      return "URL-Only";
    case "partial_multimodal":
      return "Partial Multimodal";
    default:
      return mode;
  }
}
