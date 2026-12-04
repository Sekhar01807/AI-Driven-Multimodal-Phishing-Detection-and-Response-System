"use client";

import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "@/lib/api";
import { formatPercent } from "@/lib/utils";
import {
  AlertBanner,
  Badge,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { ConfusionMatrixCard } from "@/components/charts/ConfusionMatrixCard";
import type { BenchmarkMetricsResponse } from "@/types/api";

type PerfTab = "comparison" | "confusion" | "roc_pr";

export default function PerformancePage() {
  const [data, setData] = useState<BenchmarkMetricsResponse | null>(null);
  const [activeTab, setActiveTab] = useState<PerfTab>("comparison");
  const [selectedModelKey, setSelectedModelKey] = useState<string>(
    "weighted_late_fusion"
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .getMetrics()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active)
          setError(
            err instanceof Error ? err.message : "Failed to load metrics."
          );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <Skeleton className="h-96 w-full rounded-lg" />;
  if (error || !data) {
    return (
      <AlertBanner
        tone="error"
        title="Metrics Unavailable"
        message={error || "Could not load benchmark metrics."}
      />
    );
  }

  const selectedModel =
    data.models.find((m) => m.model_key === selectedModelKey) ?? data.models[0];

  const f1ChartData = data.models.map((m) => ({
    name: m.display_name.replace(" Random Forest", " RF"),
    Accuracy: Number(m.accuracy.toFixed(4)),
    Precision: Number(m.precision.toFixed(4)),
    Recall: Number(m.recall.toFixed(4)),
    F1: Number(m.f1_score.toFixed(4)),
  }));

  const aucChartData = data.models.map((m) => ({
    name: m.display_name.replace(" Random Forest", " RF"),
    ROC_AUC: Number(m.roc_auc.toFixed(4)),
    PR_AUC: Number(m.pr_auc.toFixed(4)),
  }));

  const paired = data.statistical_audit.formal_paired_test as Record<
    string,
    number | string
  >;

  return (
    <div className="space-y-5">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-slate-900">
            Model Performance
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Frozen {data.dataset} held-out test split (N={data.sample_counts.test}
            : 235 legitimate, 43 phishing). Distinct from live scan statistics.
          </p>
        </div>

        <div className="flex flex-wrap gap-1 rounded-lg border border-slate-200 bg-white p-1">
          {(
            [
              ["comparison", "Performance Comparison"],
              ["confusion", "Confusion Matrices"],
              ["roc_pr", "ROC-AUC & PR-AUC"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setActiveTab(key)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === key
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: Performance Comparison */}
      {activeTab === "comparison" && (
        <div className="space-y-5">
          <Card>
            <CardHeader
              title="Operating-Point Metrics (MMLLM Test Partition)"
              description="Thresholds optimized strictly on validation split (N=278) and frozen prior to test evaluation"
            />
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-2.5 font-semibold">Model</th>
                    <th className="px-3 py-2.5 font-semibold">T*</th>
                    <th className="px-3 py-2.5 font-semibold">Accuracy</th>
                    <th className="px-3 py-2.5 font-semibold">Precision</th>
                    <th className="px-3 py-2.5 font-semibold">Recall</th>
                    <th className="px-3 py-2.5 font-semibold">F1-Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {data.models.map((m) => (
                    <tr key={m.model_key} className="hover:bg-slate-50/70">
                      <td className="px-4 py-2.5 font-medium text-slate-900">
                        {m.display_name}
                        <span className="ml-2 text-[11px] font-normal text-slate-400">
                          {m.family}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        {m.threshold.toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5">{formatPercent(m.accuracy)}</td>
                      <td className="px-3 py-2.5">
                        {formatPercent(m.precision)}
                      </td>
                      <td className="px-3 py-2.5">{formatPercent(m.recall)}</td>
                      <td className="px-3 py-2.5 font-semibold text-slate-900">
                        {m.f1_score.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          <Card>
            <CardHeader
              title="Precision, Recall & F1 Comparison"
              description="Visual summary across frozen benchmark classifiers"
            />
            <CardContent>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={f1ChartData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 11, fill: "#475569" }}
                      interval={0}
                      angle={-12}
                      textAnchor="end"
                      height={50}
                    />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#475569" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Precision" fill="#64748b" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Recall" fill="#0f766e" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="F1" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* TAB 2: Confusion Matrices */}
      {activeTab === "confusion" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          <Card>
            <CardHeader
              title="Select Model"
              description="Inspect TP / TN / FP / FN counts (N=278)"
            />
            <CardContent className="space-y-1.5 p-3">
              {data.models.map((m) => (
                <button
                  key={m.model_key}
                  type="button"
                  onClick={() => setSelectedModelKey(m.model_key)}
                  className={`flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs transition-colors ${
                    selectedModelKey === m.model_key
                      ? "bg-blue-50 font-semibold text-blue-800"
                      : "text-slate-700 hover:bg-slate-50"
                  }`}
                >
                  <span>{m.display_name}</span>
                  <span className="font-mono tabular-nums text-[11px]">
                    F1 {m.f1_score.toFixed(3)}
                  </span>
                </button>
              ))}
            </CardContent>
          </Card>

          <div className="lg:col-span-2">
            {selectedModel && (
              <ConfusionMatrixCard
                title={`${selectedModel.display_name} — Frozen Test Confusion Matrix (T*=${selectedModel.threshold.toFixed(2)})`}
                matrix={selectedModel.confusion_matrix}
              />
            )}
          </div>
        </div>
      )}

      {/* TAB 3: ROC-AUC & PR-AUC */}
      {activeTab === "roc_pr" && (
        <div className="space-y-5">
          <Card>
            <CardHeader
              title="Threshold-Independent Ranking Metrics (ROC-AUC & PR-AUC)"
              description="PR-AUC uses scikit-learn average precision; baseline phishing prevalence is 0.1547"
            />
            <CardContent>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={aucChartData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 11, fill: "#475569" }}
                      interval={0}
                      angle={-12}
                      textAnchor="end"
                      height={50}
                    />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#475569" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="ROC_AUC" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="PR_AUC" fill="#0f766e" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader
              title="Calibration Summary (Test Split)"
              description="Phase 8 probability calibration audit for Weighted Late Fusion"
            />
            <CardContent className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-3 tabular-nums">
              <div className="rounded-md border border-slate-200 p-3">
                <p className="text-slate-500">Expected Calibration Error (ECE)</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">
                  {((data.policy_summary.calibration_test?.expected_calibration_error ?? 0) * 100).toFixed(2)}%
                </p>
              </div>
              <div className="rounded-md border border-slate-200 p-3">
                <p className="text-slate-500">Brier Score</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">
                  {(data.policy_summary.calibration_test?.brier_score ?? 0).toFixed(4)}
                </p>
              </div>
              <div className="rounded-md border border-slate-200 p-3">
                <p className="text-slate-500">Log Loss</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">
                  {(data.policy_summary.calibration_test?.log_loss ?? 0).toFixed(4)}
                </p>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Expandable Statistical Significance Audit */}
      <CollapsibleSection
        title="Statistical Significance Audit (Paired Bootstrap & McNemar Test)"
        description="Weighted Late Fusion (+0.03194 ΔF1) vs. URL XGBoost on N=278 test samples"
        badge={
          <Badge className="border-amber-200 bg-amber-50 text-amber-800">
            Statistically Inconclusive
          </Badge>
        }
      >
        <div className="space-y-3 text-xs text-slate-700">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 tabular-nums">
            <div className="rounded-md border border-slate-200 p-3">
              <p className="text-slate-500">Observed ΔF1</p>
              <p className="mt-1 text-base font-semibold text-slate-900">
                +{data.statistical_audit.observed_delta_f1.toFixed(5)}
              </p>
            </div>
            <div className="rounded-md border border-slate-200 p-3">
              <p className="text-slate-500">
                95% Paired Bootstrap CI (B={data.statistical_audit.n_bootstraps})
              </p>
              <p className="mt-1 text-base font-semibold text-slate-900">
                [{data.statistical_audit.delta_f1_95_ci[0].toFixed(4)}, +
                {data.statistical_audit.delta_f1_95_ci[1].toFixed(4)}]
              </p>
            </div>
            <div className="rounded-md border border-slate-200 p-3">
              <p className="text-slate-500">McNemar Exact Binomial p-value</p>
              <p className="mt-1 text-base font-semibold text-slate-900">
                {Number(paired.mcnemar_exact_binomial_p_value ?? 0).toFixed(4)}
              </p>
            </div>
          </div>
          <p className="rounded-md border border-slate-200 bg-slate-50 p-3 leading-relaxed">
            {String(paired.conclusion ?? "")}
          </p>
          <p className="text-[11px] leading-relaxed text-slate-500">
            {data.statistical_audit.statistical_clarification}
          </p>
        </div>
      </CollapsibleSection>
    </div>
  );
}
