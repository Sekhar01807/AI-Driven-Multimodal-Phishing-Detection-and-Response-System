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
  const [globalMod, setGlobalMod] = useState<"url" | "html" | "visual" | "early_fusion">("url");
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
        if (active) setError(err instanceof Error ? err.message : "Failed to load explainability.");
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

  if (loading) {
    return <Skeleton className="h-96 w-full rounded-xl" />;
  }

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
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title="Explainability Boundaries (Phase 7 Audit)"
        message="TreeSHAP values measure each feature's contribution to an isolated model's probability output. Base-model SHAP values are kept strictly separate per modality and are not mixed or equated to linear late-fusion weights (0.45 / 0.25 / 0.30)."
      />

      {/* Global Benchmark SHAP */}
      <Card>
        <CardHeader
          title="Global Benchmark Mean |SHAP| Importance (MMLLM Test Set, N=278)"
          description="Computed from Phase 7 frozen TreeSHAP evaluation artifacts"
          action={
            <div className="flex flex-wrap gap-1.5">
              {(["url", "html", "visual", "early_fusion"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setGlobalMod(m)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium uppercase ${
                    globalMod === m
                      ? "bg-blue-700 text-white"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {m.replace("_", " ")}
                </button>
              ))}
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
                <Bar dataKey="mean_abs_shap" fill="#1d4ed8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* Per-Scan Local SHAP Inspector */}
      <Card>
        <CardHeader
          title="Inspect Local Scan SHAP Attributions"
          description="Select a persisted scan to examine its per-modality TreeSHAP drivers"
          action={
            recentScans.length > 0 && (
              <select
                value={selectedId}
                onChange={(e) => setSelectedId(e.target.value)}
                aria-label="Select analysis"
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-800"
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
            <p className="py-6 text-center text-xs text-slate-500">
              No live scans recorded yet.{" "}
              <Link href="/analyze" className="text-blue-700 hover:underline">
                Run an analysis
              </Link>{" "}
              to inspect per-prediction TreeSHAP feature contributions.
            </p>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {(["url", "html", "visual"] as const).map((mod) => (
                <div
                  key={mod}
                  className="rounded-xl border border-slate-200 p-4"
                >
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase text-slate-900">
                      {mod} Contributions
                    </h3>
                    <span className="font-mono text-xs text-slate-600">
                      {selectedAnalysis.modalities[mod]?.available
                        ? `Score: ${selectedAnalysis.modalities[mod].score?.toFixed(4)}`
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
    </div>
  );
}
