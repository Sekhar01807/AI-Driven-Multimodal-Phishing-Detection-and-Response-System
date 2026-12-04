"use client";

import React, { use, useEffect, useState } from "react";
import Link from "next/link";
import { Download } from "lucide-react";
import { apiClient } from "@/lib/api";
import {
  analysisModeLabel,
  decisionBadgeStyle,
  decisionDisplayLabel,
  formatDateTime,
  formatScore,
  recommendedNextAction,
} from "@/lib/utils";
import {
  AlertBanner,
  Badge,
  Card,
  CardContent,
  CardHeader,
  InfoTooltip,
  Skeleton,
} from "@/components/ui/primitives";
import { Breadcrumbs } from "@/components/ui/Breadcrumbs";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import {
  ModalityComparisonChart,
  ShapContributionChart,
} from "@/components/charts/ModalityCharts";
import type { AnalysisResponse } from "@/types/api";

export default function AnalysisDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = use(params);
  const [data, setData] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"url" | "html" | "visual">("url");

  useEffect(() => {
    let active = true;
    apiClient
      .getAnalysisDetail(id)
      .then((res) => {
        if (!active) return;
        setData(res);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err instanceof Error ? err.message : "Failed to load investigation."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [id]);

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-5 w-40" />
        <Skeleton className="h-32 w-full rounded-lg" />
        <Skeleton className="h-56 w-full rounded-lg" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="space-y-4">
        <Breadcrumbs
          items={[
            { label: "Investigations", href: "/history" },
            { label: id },
          ]}
        />
        <AlertBanner
          tone="error"
          title="Investigation Not Found"
          message={error || "Could not load investigation details."}
        />
      </div>
    );
  }

  const missingModalities = (["url", "html", "visual"] as const).filter(
    (m) => !data.modalities[m]?.available
  );
  const activeIndicators = Object.entries(
    data.modalities[activeTab]?.indicators || {}
  );
  const nextAction = recommendedNextAction(data.decision, data.analysis_mode);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Breadcrumbs
          items={[
            { label: "Investigations", href: "/history" },
            { label: data.analysis_id },
          ]}
        />
        <div className="flex items-center gap-2">
          {data.decision === "REVIEW_REQUIRED" && (
            <Link
              href="/review-queue"
              className="inline-flex h-8 items-center rounded-md border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Review Queue
            </Link>
          )}
          <a
            href={apiClient.getReportDownloadUrl(data.analysis_id)}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex h-8 items-center gap-1.5 rounded-md bg-blue-700 px-3 text-xs font-medium text-white hover:bg-blue-800"
          >
            <Download className="h-3.5 w-3.5" /> PDF Report
          </a>
        </div>
      </div>

      {/* 1. Primary View: Decision & Risk Summary */}
      <Card>
        <CardContent className="p-6">
          <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-start">
            <div className="min-w-0 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <Badge className={decisionBadgeStyle(data.decision)}>
                  {decisionDisplayLabel(data.decision)}
                </Badge>
                <Badge className="border-slate-200 bg-slate-50 text-slate-600">
                  {analysisModeLabel(data.analysis_mode)}
                </Badge>
                <span className="text-xs text-slate-400">
                  {formatDateTime(data.created_at)}
                </span>
              </div>

              <h1 className="break-all text-base font-semibold text-slate-900">
                {data.submitted_url}
              </h1>

              <p className="text-xs text-slate-600">
                <strong className="text-slate-800">Next action:</strong>{" "}
                {nextAction.title} — {nextAction.detail}
              </p>
            </div>

            <div className="shrink-0 rounded-lg border border-slate-200 bg-slate-50/70 px-4 py-3 lg:w-56">
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500">Risk Index</span>
                <InfoTooltip text="Uncalibrated model score (100 × fused score). Not a verified probability." />
              </div>
              <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                {data.fusion.risk_score !== null
                  ? `${data.fusion.risk_score.toFixed(1)} / 100`
                  : "Not fused"}
              </p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                {data.fusion.model_score !== null
                  ? `Fused ${formatScore(data.fusion.model_score)} (T*=0.39)`
                  : missingModalities.length > 0
                  ? `Missing: ${missingModalities.join(", ").toUpperCase()}`
                  : ""}
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* 2. Second Level: Modality Breakdown */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader title="Modality Outputs" />
          <CardContent className="space-y-2.5">
            {(["url", "html", "visual"] as const).map((mod) => {
              const m = data.modalities[mod];
              const w = data.fusion.weights?.[mod];
              return (
                <div
                  key={mod}
                  className="flex items-center justify-between rounded-md border border-slate-200 px-3.5 py-2.5 text-xs"
                >
                  <div>
                    <span className="font-semibold uppercase text-slate-900">
                      {mod}
                    </span>
                    <span className="ml-2 text-slate-400">
                      {m?.available ? `w=${w?.toFixed(2)}` : "Not supplied"}
                    </span>
                  </div>
                  <span className="font-mono font-semibold tabular-nums text-slate-900">
                    {m?.available ? formatScore(m.score) : "—"}
                  </span>
                </div>
              );
            })}
          </CardContent>
        </Card>

        <Card>
          <CardHeader title="Score Comparison" />
          <CardContent>
            <ModalityComparisonChart analysis={data} />
          </CardContent>
        </Card>
      </div>

      {/* 3. Expandable Progressive Disclosure (Collapsed by default) */}
      <CollapsibleSection
        title="Feature Contributions (TreeSHAP)"
        description="Expand to inspect top features driving each model score"
        defaultOpen={false}
        badge={
          <div className="flex gap-1" onClick={(e) => e.stopPropagation()}>
            {(["url", "html", "visual"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveTab(tab)}
                className={`rounded px-2 py-0.5 text-[11px] font-medium uppercase ${
                  activeTab === tab
                    ? "bg-blue-700 text-white"
                    : "bg-slate-100 text-slate-600"
                }`}
              >
                {tab}
              </button>
            ))}
          </div>
        }
      >
        {!data.modalities[activeTab]?.available ? (
          <p className="text-xs text-slate-500">
            {activeTab.toUpperCase()} was not submitted.
          </p>
        ) : !data.modalities[activeTab]?.explanation_available ? (
          <p className="text-xs text-slate-500">
            {data.modalities[activeTab]?.explanation_note ||
              "Explanation unavailable."}
          </p>
        ) : (
          <ShapContributionChart
            contributions={data.explanations[activeTab] || []}
            modalityLabel={activeTab.toUpperCase()}
          />
        )}
      </CollapsibleSection>

      <CollapsibleSection
        title="Collected Evidence & Feature Values"
        description="Expand to view uploaded screenshot and extracted numeric features"
        defaultOpen={false}
      >
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="max-h-64 overflow-y-auto rounded-md border border-slate-200">
            {activeIndicators.length === 0 ? (
              <p className="p-4 text-xs text-slate-500">No features recorded.</p>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Feature</th>
                    <th className="px-3 py-2 font-semibold">Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeIndicators.map(([k, v]) => (
                    <tr key={k}>
                      <td className="px-3 py-1.5 font-mono text-slate-700">
                        {k}
                      </td>
                      <td className="px-3 py-1.5 font-mono tabular-nums text-slate-900">
                        {v === null || v === undefined ? "NaN" : String(v)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div>
            {data.has_screenshot && data.screenshot_url ? (
              <img
                src={apiClient.getScreenshotUrl(data.analysis_id)}
                alt="Uploaded webpage screenshot"
                className="max-h-60 w-full rounded-md border border-slate-200 bg-slate-100 object-contain"
              />
            ) : (
              <div className="flex h-36 items-center justify-center rounded-md border border-dashed border-slate-200 bg-slate-50 text-xs text-slate-400">
                No screenshot uploaded.
              </div>
            )}
          </div>
        </div>
      </CollapsibleSection>

      <CollapsibleSection
        title="Technical Model Metadata"
        description="Model version, policy provenance, and reason codes"
        defaultOpen={false}
      >
        <div className="space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div>
              <span className="text-slate-500">ID</span>
              <p className="font-mono text-slate-900">{data.analysis_id}</p>
            </div>
            <div>
              <span className="text-slate-500">Model Version</span>
              <p className="font-mono text-slate-900">{data.model_version}</p>
            </div>
            <div>
              <span className="text-slate-500">Policy Version</span>
              <p className="font-mono text-slate-900">{data.policy_version}</p>
            </div>
            <div>
              <span className="text-slate-500">Evidence</span>
              <p className="font-mono text-slate-900">{data.evidence_quality}</p>
            </div>
          </div>
          <p className="text-slate-600">{data.rationale}</p>
        </div>
      </CollapsibleSection>

      <p className="text-[11px] text-slate-400">
        Scores are uncalibrated research model outputs; SIMULATE_BLOCK is an
        offline simulation and does not block live websites.
      </p>
    </div>
  );
}
