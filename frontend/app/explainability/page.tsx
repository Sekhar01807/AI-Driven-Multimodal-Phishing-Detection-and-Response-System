"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "@/lib/api";
import {
  AlertBanner,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import { ShapContributionChart } from "@/components/charts/ModalityCharts";
import type {
  AnalysisResponse,
  AnalysisSummaryItem,
  BenchmarkMetricsResponse,
} from "@/types/api";

export default function ExplainabilityPage() {
  const [metrics, setMetrics] = useState<BenchmarkMetricsResponse | null>(null);
  const [recentScans, setRecentScans] = useState<AnalysisSummaryItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [selectedAnalysis, setSelectedAnalysis] =
    useState<AnalysisResponse | null>(null);
  const [viewMode, setViewMode] = useState<"global" | "local">("global");
  const [globalMod, setGlobalMod] = useState<
    "url" | "html" | "visual" | "early_fusion"
  >("url");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiClient.getMetrics(),
      apiClient.getHistory({ page: 1, page_size: 15 }),
    ])
      .then(([m, h]) => {
        if (!active) return;
        setMetrics(m);
        setRecentScans(h.items);
        if (h.items.length > 0) {
          setSelectedId(h.items[0].analysis_id);
        }
      })
      .catch((err) => {
        if (active)
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load explainability."
          );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    let active = true;
    apiClient
      .getAnalysisDetail(selectedId)
      .then((res) => {
        if (active) setSelectedAnalysis(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [selectedId]);

  if (loading) return <Skeleton className="h-96 w-full rounded-lg" />;
  if (error || !metrics) {
    return (
      <AlertBanner
        tone="error"
        title="Explainability Data Unavailable"
        message={error || "Failed to load SHAP benchmarks."}
      />
    );
  }

  const globalList = metrics.global_shap_importance[globalMod] || [];

  return (
    <div className="space-y-5">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-slate-900">
            Explainability (TreeSHAP)
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Per-model probability-space feature attributions. Base-model SHAP
            values are isolated per modality.
          </p>
        </div>

        <div className="flex gap-1 rounded-lg border border-slate-200 bg-white p-1">
          <button
            type="button"
            onClick={() => setViewMode("global")}
            className={`rounded-md px-3 py-1.5 text-xs font-medium ${
              viewMode === "global"
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Global Feature Importance
          </button>
          <button
            type="button"
            onClick={() => setViewMode("local")}
            className={`rounded-md px-3 py-1.5 text-xs font-medium ${
              viewMode === "local"
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Local Investigation Inspector
          </button>
        </div>
      </div>

      {viewMode === "global" ? (
        <Card>
          <CardHeader
            title="Global Mean |SHAP| Importance (Frozen MMLLM Test Set, N=278)"
            description="Features contributing most strongly to each baseline classifier"
            action={
              <div className="flex flex-wrap gap-1">
                {(["url", "html", "visual", "early_fusion"] as const).map(
                  (m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setGlobalMod(m)}
                      className={`rounded px-2.5 py-1 text-[11px] font-medium uppercase ${
                        globalMod === m
                          ? "bg-blue-700 text-white"
                          : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                      }`}
                    >
                      {m.replace("_", " ")}
                    </button>
                  )
                )}
              </div>
            }
          />
          <CardContent>
            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[...globalList].slice(0, 10).reverse()}
                  layout="vertical"
                  margin={{ top: 8, right: 24, left: 20, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#475569" }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={165}
                    tick={{ fontSize: 11, fill: "#334155" }}
                  />
                  <Tooltip
                    formatter={(val: number) => [val.toFixed(5), "Mean |SHAP|"]}
                  />
                  <Bar
                    dataKey="mean_abs_shap"
                    fill="#1d4ed8"
                    radius={[0, 4, 4, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardHeader
            title="Local Investigation SHAP Inspector"
            description="Select a persisted scan to review per-branch TreeSHAP feature contributions"
            action={
              recentScans.length > 0 && (
                <select
                  value={selectedId}
                  onChange={(e) => setSelectedId(e.target.value)}
                  aria-label="Select analysis"
                  className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-800"
                >
                  {recentScans.map((s) => (
                    <option key={s.analysis_id} value={s.analysis_id}>
                      {s.analysis_id} — {s.submitted_url.slice(0, 48)}
                    </option>
                  ))}
                </select>
              )
            }
          />
          <CardContent>
            {!selectedAnalysis ? (
              <p className="py-8 text-center text-xs text-slate-500">
                No investigations recorded yet.{" "}
                <Link href="/analyze" className="text-blue-700 hover:underline">
                  Analyse a webpage
                </Link>{" "}
                to inspect per-prediction TreeSHAP drivers.
              </p>
            ) : (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
                {(["url", "html", "visual"] as const).map((mod) => (
                  <div
                    key={mod}
                    className="rounded-lg border border-slate-200 p-4"
                  >
                    <div className="mb-2 flex items-center justify-between">
                      <h3 className="text-xs font-semibold uppercase text-slate-900">
                        {mod} Model
                      </h3>
                      <span className="font-mono text-xs tabular-nums text-slate-600">
                        {selectedAnalysis.modalities[mod]?.available
                          ? `Score ${selectedAnalysis.modalities[
                              mod
                            ].score?.toFixed(4)}`
                          : "Missing"}
                      </span>
                    </div>
                    <ShapContributionChart
                      contributions={selectedAnalysis.explanations[mod] || []}
                      modalityLabel={mod.toUpperCase()}
                    />
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
