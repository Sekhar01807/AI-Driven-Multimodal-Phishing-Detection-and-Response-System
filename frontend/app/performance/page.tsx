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
import { ConfusionMatrixCard } from "@/components/charts/ConfusionMatrixCard";
import type { BenchmarkMetricsResponse } from "@/types/api";

export default function PerformancePage() {
  const [data, setData] = useState<BenchmarkMetricsResponse | null>(null);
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
        if (active) setError(err instanceof Error ? err.message : "Failed to load metrics.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <Skeleton className="h-96 w-full rounded-xl" />;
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

  const chartData = data.models.map((m) => ({
    name: m.display_name.replace(" Random Forest", " RF"),
    F1: Number(m.f1_score.toFixed(4)),
    ROC_AUC: Number(m.roc_auc.toFixed(4)),
    PR_AUC: Number(m.pr_auc.toFixed(4)),
  }));

  const paired = data.statistical_audit.formal_paired_test as Record<
    string,
    number | string
  >;

  return (
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title={data.source_label}
        message={`All metrics below come from the frozen ${data.dataset} held-out test split (N=${data.sample_counts.test}: 235 legitimate, 43 phishing), never from live scan history.`}
      />

      {/* Benchmark Comparison Chart */}
      <Card>
        <CardHeader
          title="Unimodal & Multimodal Test Metrics Comparison"
          description="F1-score, ROC-AUC, and PR-AUC evaluated at validation-selected thresholds"
        />
        <CardContent>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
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
                <Bar dataKey="F1" fill="#1d4ed8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="ROC_AUC" fill="#0f766e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PR_AUC" fill="#64748b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* Full Table */}
      <Card>
        <CardHeader
          title="Held-Out MMLLM Test Partition Table (N=278)"
          description="Click any row to inspect its confusion matrix below"
        />
        <CardContent className="overflow-x-auto p-0">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-4 py-3 font-semibold">Model Architecture</th>
                <th className="px-3 py-3 font-semibold">T*</th>
                <th className="px-3 py-3 font-semibold">Accuracy</th>
                <th className="px-3 py-3 font-semibold">Precision</th>
                <th className="px-3 py-3 font-semibold">Recall</th>
                <th className="px-3 py-3 font-semibold">F1-Score</th>
                <th className="px-3 py-3 font-semibold">ROC-AUC</th>
                <th className="px-3 py-3 font-semibold">PR-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.models.map((m) => (
                <tr
                  key={m.model_key}
                  onClick={() => setSelectedModelKey(m.model_key)}
                  className={`cursor-pointer transition-colors ${
                    selectedModelKey === m.model_key
                      ? "bg-blue-50/70"
                      : "hover:bg-slate-50"
                  }`}
                >
                  <td className="px-4 py-3 font-medium text-slate-900">
                    {m.display_name}
                    <span className="ml-2 text-[11px] text-slate-400">
                      ({m.family})
                    </span>
                  </td>
                  <td className="px-3 py-3 font-mono">{m.threshold.toFixed(2)}</td>
                  <td className="px-3 py-3">{formatPercent(m.accuracy)}</td>
                  <td className="px-3 py-3">{formatPercent(m.precision)}</td>
                  <td className="px-3 py-3">{formatPercent(m.recall)}</td>
                  <td className="px-3 py-3 font-bold text-slate-900">
                    {m.f1_score.toFixed(4)}
                  </td>
                  <td className="px-3 py-3">{m.roc_auc.toFixed(4)}</td>
                  <td className="px-3 py-3">{m.pr_auc.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Confusion Matrix + Statistical Audit */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {selectedModel && (
          <ConfusionMatrixCard
            title={`Confusion Matrix — ${selectedModel.display_name} (T*=${selectedModel.threshold.toFixed(2)})`}
            matrix={selectedModel.confusion_matrix}
          />
        )}

        <Card>
          <CardHeader
            title="Paired Statistical Significance Audit (Phase 9)"
            description="Weighted Late Fusion vs. URL XGBoost on N=278 test samples"
            action={
              <Badge className="border-amber-200 bg-amber-50 text-amber-900">
                Statistically Inconclusive
              </Badge>
            }
          />
          <CardContent className="space-y-3 text-xs text-slate-700">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-slate-200 p-3">
                <p className="text-slate-500">Observed ΔF1</p>
                <p className="mt-0.5 text-base font-bold text-slate-900">
                  +{data.statistical_audit.observed_delta_f1.toFixed(5)}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 p-3">
                <p className="text-slate-500">
                  95% Paired Bootstrap CI (B={data.statistical_audit.n_bootstraps})
                </p>
                <p className="mt-0.5 text-base font-bold text-slate-900">
                  [{data.statistical_audit.delta_f1_95_ci[0].toFixed(4)}, +
                  {data.statistical_audit.delta_f1_95_ci[1].toFixed(4)}]
                </p>
              </div>
            </div>
            <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 leading-relaxed">
              <strong>McNemar & Exact Binomial:</strong>{" "}
              {String(paired.conclusion ?? "")}
            </p>
            <p className="text-[11px] leading-relaxed text-slate-500">
              {data.statistical_audit.statistical_clarification}
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
