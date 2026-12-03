"use client";

import React, { use, useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  Download,
} from "lucide-react";
import { apiClient } from "@/lib/api";
import {
  analysisModeLabel,
  decisionBadgeStyle,
  formatDateTime,
  formatScore,
} from "@/lib/utils";
import {
  AlertBanner,
  Badge,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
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
        setError(err instanceof Error ? err.message : "Failed to load analysis.");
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
        <Skeleton className="h-32 w-full rounded-xl" />
        <Skeleton className="h-72 w-full rounded-xl" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="space-y-4">
        <Link
          href="/history"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Scan History
        </Link>
        <AlertBanner
          tone="error"
          title="Analysis Not Found"
          message={error || "Could not load analysis details."}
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

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/history"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Scan History
        </Link>

        <div className="flex items-center gap-2">
          {data.decision === "REVIEW_REQUIRED" && (
            <Link
              href="/review-queue"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 text-xs font-medium text-indigo-800 hover:bg-indigo-100"
            >
              Open in Review Queue
            </Link>
          )}
          <a
            href={apiClient.getReportDownloadUrl(data.analysis_id)}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-blue-700 px-3 text-xs font-medium text-white hover:bg-blue-800"
          >
            <Download className="h-3.5 w-3.5" /> Download PDF Report
          </a>
        </div>
      </div>

      {/* Risk Assessment Summary */}
      <Card>
        <CardContent className="p-6">
          <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-start">
            <div className="min-w-0 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <Badge className={decisionBadgeStyle(data.decision)}>
                  {data.decision}
                </Badge>
                <Badge className="border-slate-200 bg-slate-100 text-slate-700">
                  {analysisModeLabel(data.analysis_mode)}
                </Badge>
                <Badge className="border-slate-200 bg-white text-slate-600">
                  {data.model_version}
                </Badge>
                <Badge className="border-slate-200 bg-white text-slate-600">
                  Policy {data.policy_version}
                </Badge>
              </div>
              <h2 className="break-all text-lg font-semibold text-slate-900">
                {data.submitted_url}
              </h2>
              <p className="text-xs text-slate-500">
                Analysis ID: <span className="font-mono">{data.analysis_id}</span> •
                Submitted: {formatDateTime(data.created_at)} • Evidence Quality:{" "}
                <span className="font-medium text-slate-700">
                  {data.evidence_quality}
                </span>
              </p>
              <p className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
                {data.rationale}
              </p>
            </div>

            <div className="flex shrink-0 flex-col items-start rounded-xl border border-slate-200 bg-slate-50/70 p-4 lg:w-64 lg:items-end">
              <span className="text-xs font-medium text-slate-500">
                {data.fusion.available
                  ? "Uncalibrated Fused Risk Index"
                  : "Fused Risk Index"}
              </span>
              <span className="mt-1 text-3xl font-bold text-slate-900">
                {data.fusion.risk_score !== null
                  ? `${data.fusion.risk_score.toFixed(1)} / 100`
                  : "Not Computed"}
              </span>
              <span className="mt-1 text-xs text-slate-500">
                {data.fusion.model_score !== null
                  ? `Late Fusion Score: ${formatScore(data.fusion.model_score)} (T*=0.39)`
                  : "Fusion skipped (missing modalities)"}
              </span>
            </div>
          </div>

          {data.warnings.length > 0 && (
            <div className="mt-4 space-y-2">
              {data.warnings.map((w, idx) => (
                <AlertBanner key={idx} tone="warning" message={w} />
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Missing-Modality Diagnostics */}
      {missingModalities.length > 0 && (
        <Card>
          <CardHeader
            title="Missing-Modality Diagnostics"
            description="Incomplete submissions are quarantined to REVIEW_REQUIRED without weight renormalization"
          />
          <CardContent className="grid grid-cols-1 gap-4 sm:grid-cols-3 text-xs">
            <div className="rounded-lg border border-slate-200 p-3">
              <span className="font-semibold text-slate-700">Available Modalities</span>
              <p className="mt-1 text-slate-600">
                {(["url", "html", "visual"] as const)
                  .filter((m) => data.modalities[m]?.available)
                  .map((m) => m.toUpperCase())
                  .join(", ")}
              </p>
            </div>
            <div className="rounded-lg border border-amber-200 bg-amber-50/60 p-3">
              <span className="font-semibold text-amber-900">Missing Modalities</span>
              <p className="mt-1 text-amber-800">
                {missingModalities.map((m) => m.toUpperCase()).join(", ")}
              </p>
            </div>
            <div className="rounded-lg border border-indigo-200 bg-indigo-50/60 p-3">
              <span className="font-semibold text-indigo-900">Fusion Status</span>
              <p className="mt-1 text-indigo-800">
                Not executed. Zero-filling and silent renormalization are prohibited.
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Modality Comparison & Branch Scores */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Modality Score Comparison"
            description="Individual branch outputs vs. weighted late fusion (0.45 URL / 0.25 HTML / 0.30 Visual)"
          />
          <CardContent>
            <ModalityComparisonChart analysis={data} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="Branch Availability & Weighted Contributions"
            description="Note: Fusion weights (0.45, 0.25, 0.30) are linear model weights, not SHAP feature attributions"
          />
          <CardContent className="space-y-3">
            {(["url", "html", "visual"] as const).map((mod) => {
              const m = data.modalities[mod];
              const w = data.fusion.weights?.[mod];
              const contrib = data.fusion.contributions?.[mod];
              return (
                <div
                  key={mod}
                  className="flex items-center justify-between rounded-lg border border-slate-200 p-3.5 text-xs"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-semibold uppercase text-slate-900">
                        {mod} Branch
                      </span>
                      <Badge
                        className={
                          m?.available
                            ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                            : "border-slate-200 bg-slate-100 text-slate-500"
                        }
                      >
                        {m?.available ? "Available" : "Missing"}
                      </Badge>
                    </div>
                    <p className="mt-1 text-slate-500">
                      Model: {m?.model_id ?? "N/A"} • Weight: {w?.toFixed(2) ?? "N/A"} •
                      Threshold: {m?.threshold?.toFixed(2) ?? "N/A"}
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-sm font-bold text-slate-900">
                      {m?.available ? formatScore(m.score) : "N/A"}
                    </p>
                    <p className="text-[11px] text-slate-500">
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
      </div>

      {/* Per-Modality SHAP Explanations */}
      <Card>
        <CardHeader
          title="Features Contributing to Each Model Prediction (TreeSHAP)"
          description="Isolated per-model probability-space TreeSHAP values; these explain model behavior and do not prove malicious intent."
          action={
            <div className="flex gap-1.5">
              {(["url", "html", "visual"] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setActiveTab(tab)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium uppercase transition-colors ${
                    activeTab === tab
                      ? "bg-blue-700 text-white"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
          }
        />
        <CardContent className="space-y-4">
          {!data.modalities[activeTab]?.available ? (
            <AlertBanner
              tone="info"
              message={`${activeTab.toUpperCase()} artifact was not submitted for this analysis.`}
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
                {data.modalities[activeTab]?.explanation_note}
              </p>
              <ShapContributionChart
                contributions={data.explanations[activeTab] || []}
                modalityLabel={activeTab.toUpperCase()}
              />
            </>
          )}
        </CardContent>
      </Card>

      {/* Safe Evidence Viewer */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            title={`Extracted ${activeTab.toUpperCase()} Indicators`}
            description="Numeric indicators fed into the frozen scikit-learn / XGBoost pipeline"
          />
          <CardContent className="max-h-80 overflow-y-auto p-0">
            {activeIndicators.length === 0 ? (
              <p className="p-5 text-xs text-slate-500">
                No extracted features recorded for {activeTab.toUpperCase()}.
              </p>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-2 font-semibold">Feature</th>
                    <th className="px-4 py-2 font-semibold">Extracted Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeIndicators.map(([k, v]) => (
                    <tr key={k}>
                      <td className="px-4 py-2 font-mono text-slate-700">{k}</td>
                      <td className="px-4 py-2 font-mono text-slate-900">
                        {v === null || v === undefined ? "NaN" : String(v)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="Submitted Visual & Evidence Preview"
            description="Uploaded HTML is never rendered or executed as trusted content"
          />
          <CardContent className="space-y-3 text-xs">
            {data.has_screenshot && data.screenshot_url ? (
              <img
                src={apiClient.getScreenshotUrl(data.analysis_id)}
                alt="Uploaded webpage screenshot"
                className="max-h-72 w-full rounded-lg border border-slate-200 object-contain bg-slate-100"
              />
            ) : (
              <div className="flex h-48 items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 text-slate-500">
                No screenshot was uploaded for this analysis.
              </div>
            )}
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-slate-600">
              <p className="font-semibold text-slate-800">Reason Codes</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {data.reason_codes.map((rc) => (
                  <Badge
                    key={rc}
                    className="border-slate-200 bg-white font-mono text-[11px] text-slate-700"
                  >
                    {rc}
                  </Badge>
                ))}
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
