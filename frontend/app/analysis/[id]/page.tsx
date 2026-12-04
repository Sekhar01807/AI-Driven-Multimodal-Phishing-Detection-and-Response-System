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
        <Skeleton className="h-6 w-48" />
        <Skeleton className="h-36 w-full rounded-lg" />
        <Skeleton className="h-64 w-full rounded-lg" />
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
      {/* Breadcrumbs & Actions */}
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
              Triage in Review Queue
            </Link>
          )}
          <a
            href={apiClient.getReportDownloadUrl(data.analysis_id)}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex h-8 items-center gap-1.5 rounded-md bg-blue-700 px-3 text-xs font-medium text-white hover:bg-blue-800"
          >
            <Download className="h-3.5 w-3.5" /> Download PDF Report
          </a>
        </div>
      </div>

      {/* LEVEL 1: Overall Risk Assessment & Decision */}
      <Card>
        <CardContent className="p-6">
          <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-start">
            <div className="min-w-0 space-y-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <Badge className={decisionBadgeStyle(data.decision)}>
                  {decisionDisplayLabel(data.decision)}
                </Badge>
                <Badge className="border-slate-200 bg-slate-50 text-slate-700">
                  {analysisModeLabel(data.analysis_mode)}
                </Badge>
                <span className="text-xs text-slate-400">
                  {formatDateTime(data.created_at)}
                </span>
              </div>

              <h1 className="break-all text-base font-semibold tracking-tight text-slate-900">
                {data.submitted_url}
              </h1>

              <p className="text-xs leading-relaxed text-slate-600">
                {data.rationale}
              </p>

              {/* Recommended Next Action */}
              <div className="rounded-md border border-slate-200 bg-slate-50/80 px-3.5 py-2.5 text-xs">
                <p className="font-semibold text-slate-900">
                  Recommended Next Action: {nextAction.title}
                </p>
                <p className="mt-0.5 text-slate-600">{nextAction.detail}</p>
              </div>
            </div>

            {/* Score Summary Box */}
            <div className="flex shrink-0 flex-col justify-between rounded-lg border border-slate-200 bg-slate-50/70 p-4 lg:w-64">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500">
                  Model Risk Index
                </span>
                <InfoTooltip text="Uncalibrated model-derived index (100 × fused score). Not a verified real-world phishing probability." />
              </div>
              <p className="mt-1.5 text-2xl font-bold tabular-nums text-slate-900">
                {data.fusion.risk_score !== null
                  ? `${data.fusion.risk_score.toFixed(1)} / 100`
                  : "Not Computed"}
              </p>
              <p className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
                {data.fusion.model_score !== null
                  ? `Late fusion score: ${formatScore(data.fusion.model_score)} (T*=0.39)`
                  : "Fusion skipped (missing modalities)"}
              </p>
            </div>
          </div>

          {data.warnings.length > 0 && (
            <div className="mt-4 space-y-2">
              {data.warnings.map((w, idx) => (
                <AlertBanner key={idx} tone="info" message={w} />
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Missing-Modality Diagnostic Banner (only when incomplete) */}
      {missingModalities.length > 0 && (
        <Card>
          <CardHeader
            title="Missing-Modality Diagnostics"
            description="Incomplete evidence is never zero-filled or silently renormalized"
          />
          <CardContent className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-md border border-slate-200 p-3">
              <p className="font-medium text-slate-500">Supplied Modalities</p>
              <p className="mt-1 font-semibold text-slate-900">
                {(["url", "html", "visual"] as const)
                  .filter((m) => data.modalities[m]?.available)
                  .map((m) => m.toUpperCase())
                  .join(", ")}
              </p>
            </div>
            <div className="rounded-md border border-amber-200 bg-amber-50/50 p-3">
              <p className="font-medium text-amber-800">Missing Modalities</p>
              <p className="mt-1 font-semibold text-amber-950">
                {missingModalities.map((m) => m.toUpperCase()).join(", ")}
              </p>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
              <p className="font-medium text-slate-500">Policy Handling</p>
              <p className="mt-1 font-semibold text-slate-800">
                Routed to REVIEW_REQUIRED
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      {/* LEVEL 2: Modality Breakdown */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Modality Score Breakdown"
            description="Individual model outputs and fusion status"
          />
          <CardContent className="space-y-2.5">
            {(["url", "html", "visual"] as const).map((mod) => {
              const m = data.modalities[mod];
              const w = data.fusion.weights?.[mod];
              const contrib = data.fusion.contributions?.[mod];
              return (
                <div
                  key={mod}
                  className="flex items-center justify-between rounded-md border border-slate-200 px-3.5 py-2.5 text-xs"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-semibold uppercase text-slate-900">
                        {mod}
                      </span>
                      <Badge
                        className={
                          m?.available
                            ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                            : "border-slate-200 bg-slate-100 text-slate-500"
                        }
                      >
                        {m?.available ? "Available" : "Missing"}
                      </Badge>
                    </div>
                    <p className="mt-0.5 text-[11px] text-slate-500">
                      Threshold T*={m?.threshold?.toFixed(2) ?? "—"} · Fusion
                      weight {w?.toFixed(2) ?? "—"}
                    </p>
                  </div>
                  <div className="text-right tabular-nums">
                    <p className="font-mono text-sm font-semibold text-slate-900">
                      {m?.available ? formatScore(m.score) : "—"}
                    </p>
                    <p className="text-[11px] text-slate-400">
                      {contrib !== null && contrib !== undefined
                        ? `w·P = ${contrib.toFixed(4)}`
                        : "Not fused"}
                    </p>
                  </div>
                </div>
              );
            })}
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="Modality Comparison"
            description="Fusion weights are linear combination weights, not SHAP attributions"
          />
          <CardContent>
            <ModalityComparisonChart analysis={data} />
          </CardContent>
        </Card>
      </div>

      {/* LEVEL 3: Expandable Feature Contributions (SHAP) */}
      <CollapsibleSection
        title="Feature Contributions (TreeSHAP)"
        description="Per-modality features contributing to each isolated model prediction"
        defaultOpen={true}
        badge={
          <div
            className="flex gap-1"
            onClick={(e) => e.stopPropagation()}
          >
            {(["url", "html", "visual"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveTab(tab)}
                className={`rounded px-2.5 py-1 text-[11px] font-medium uppercase transition-colors ${
                  activeTab === tab
                    ? "bg-blue-700 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {tab}
              </button>
            ))}
          </div>
        }
      >
        <div className="space-y-3">
          {!data.modalities[activeTab]?.available ? (
            <AlertBanner
              tone="info"
              message={`${activeTab.toUpperCase()} artifact was not submitted for this investigation.`}
            />
          ) : !data.modalities[activeTab]?.explanation_available ? (
            <AlertBanner
              tone="warning"
              title="Explanation Unavailable"
              message={
                data.modalities[activeTab]?.explanation_note ||
                "SHAP explainer unavailable for this modality."
              }
            />
          ) : (
            <>
              <p className="text-xs text-slate-500">
                Features contributing to this{" "}
                <strong className="uppercase">{activeTab}</strong> model
                prediction (probability-space TreeSHAP; does not prove malicious
                intent).{" "}
                <span className="text-slate-400">
                  {data.modalities[activeTab]?.explanation_note}
                </span>
              </p>
              <ShapContributionChart
                contributions={data.explanations[activeTab] || []}
                modalityLabel={activeTab.toUpperCase()}
              />
            </>
          )}
        </div>
      </CollapsibleSection>

      {/* LEVEL 3B: Expandable Supporting Evidence & Feature Values */}
      <CollapsibleSection
        title="Collected Evidence & Extracted Feature Values"
        description="Safe screenshot preview and numeric features inspected by the active branch"
        defaultOpen={false}
      >
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="max-h-72 overflow-y-auto rounded-md border border-slate-200">
            {activeIndicators.length === 0 ? (
              <p className="p-4 text-xs text-slate-500">
                No extracted features recorded for {activeTab.toUpperCase()}.
              </p>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3.5 py-2 font-semibold">Feature</th>
                    <th className="px-3.5 py-2 font-semibold">Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeIndicators.map(([k, v]) => (
                    <tr key={k}>
                      <td className="px-3.5 py-1.5 font-mono text-slate-700">
                        {k}
                      </td>
                      <td className="px-3.5 py-1.5 font-mono tabular-nums text-slate-900">
                        {v === null || v === undefined ? "NaN" : String(v)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="space-y-3 text-xs">
            {data.has_screenshot && data.screenshot_url ? (
              <img
                src={apiClient.getScreenshotUrl(data.analysis_id)}
                alt="Uploaded webpage screenshot"
                className="max-h-64 w-full rounded-md border border-slate-200 bg-slate-100 object-contain"
              />
            ) : (
              <div className="flex h-40 items-center justify-center rounded-md border border-dashed border-slate-200 bg-slate-50 text-slate-400">
                No screenshot was uploaded for this investigation.
              </div>
            )}
            <p className="text-[11px] text-slate-500">
              Uploaded HTML source (if provided) is stored statically and never
              rendered inside the application DOM.
            </p>
          </div>
        </div>
      </CollapsibleSection>

      {/* LEVEL 4: Advanced Technical Model Metadata */}
      <CollapsibleSection
        title="Technical Model Metadata"
        description="Model version, policy provenance, and decision reason codes"
        defaultOpen={false}
      >
        <div className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <p className="text-slate-500">Analysis ID</p>
            <p className="mt-0.5 font-mono font-medium text-slate-900">
              {data.analysis_id}
            </p>
          </div>
          <div>
            <p className="text-slate-500">Model Version</p>
            <p className="mt-0.5 font-mono font-medium text-slate-900">
              {data.model_version}
            </p>
          </div>
          <div>
            <p className="text-slate-500">Policy Version</p>
            <p className="mt-0.5 font-mono font-medium text-slate-900">
              {data.policy_version}
            </p>
          </div>
          <div>
            <p className="text-slate-500">Evidence Quality</p>
            <p className="mt-0.5 font-mono font-medium text-slate-900">
              {data.evidence_quality}
            </p>
          </div>
        </div>
        <div className="mt-4">
          <p className="text-xs font-medium text-slate-500">Reason Codes</p>
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            {data.reason_codes.map((rc) => (
              <Badge
                key={rc}
                className="border-slate-200 bg-slate-50 font-mono text-[11px] text-slate-700"
              >
                {rc}
              </Badge>
            ))}
          </div>
        </div>
      </CollapsibleSection>
    </div>
  );
}
