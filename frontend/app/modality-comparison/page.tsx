"use client";

import React, { useEffect, useState } from "react";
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
  Badge,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import type { BenchmarkMetricsResponse, RobustnessResponse } from "@/types/api";

export default function ModalityComparisonPage() {
  const [metrics, setMetrics] = useState<BenchmarkMetricsResponse | null>(null);
  const [robustness, setRobustness] = useState<RobustnessResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([apiClient.getMetrics(), apiClient.getRobustness()])
      .then(([m, r]) => {
        if (!active) return;
        setMetrics(m);
        setRobustness(r);
      })
      .catch((err) => {
        if (active)
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load modality comparison."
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
  if (error || !metrics || !robustness) {
    return (
      <AlertBanner
        tone="error"
        title="Modality Comparison Unavailable"
        message={error || "Could not load modality comparison data."}
      />
    );
  }

  const disagreements = robustness.disagreements as Record<
    string,
    { count?: number; total_count?: number; pct_of_phishing?: number; pct_of_all_samples?: number }
  >;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold tracking-tight text-slate-900">
          Modality Comparison &amp; Ablation Study
        </h1>
        <p className="mt-0.5 text-xs text-slate-500">
          Compares URL, HTML, Visual, Early Fusion, and Weighted Late Fusion
          (0.45 / 0.25 / 0.30) on the frozen MMLLM test split.
        </p>
      </div>

      {/* Fusion Weight & Disagreement Summary */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Card>
          <CardContent className="p-4 text-xs">
            <p className="text-slate-500">Frozen Late-Fusion Weights</p>
            <p className="mt-1 font-mono text-base font-semibold text-slate-900">
              URL {metrics.fusion_weights.url} · HTML{" "}
              {metrics.fusion_weights.html} · Visual{" "}
              {metrics.fusion_weights.visual}
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Linear probability weights, not SHAP attributions.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4 text-xs">
            <p className="text-slate-500">Phishing Rescued by Fusion</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-slate-900">
              {disagreements.phishing_rescued_by_fusion?.count ?? 0} attacks
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Missed by URL XGBoost alone, caught by weighted late fusion.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-4 text-xs">
            <p className="text-slate-500">High Cross-Modal Conflict</p>
            <p className="mt-1 text-base font-semibold tabular-nums text-slate-900">
              {disagreements.high_modal_conflict_cases?.total_count ?? 0} / 278
              samples
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Samples where |P_max − P_min| exceeds 0.40 across modalities.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Modality Ablation Chart */}
      <Card>
        <CardHeader
          title="Modality Ablation Results (F1-Score at Frozen T*=0.39)"
          description="Demonstrates reliance on the URL branch; live incomplete submissions route to REVIEW_REQUIRED rather than renormalizing."
        />
        <CardContent>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={robustness.modality_ablations}
                layout="vertical"
                margin={{ top: 8, right: 20, left: 20, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="ablation_name"
                  width={185}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  formatter={(val: number) => [val.toFixed(4), "F1-Score"]}
                />
                <Bar dataKey="f1_score" fill="#1d4ed8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* Ablation Table */}
      <Card>
        <CardHeader
          title="Detailed Ablation & Renormalization Audit"
          description="Offline experimental measurements from Phase 9"
        />
        <CardContent className="overflow-x-auto p-0">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Configuration</th>
                <th className="px-3 py-2.5 font-semibold">Threshold</th>
                <th className="px-3 py-2.5 font-semibold">F1-Score</th>
                <th className="px-3 py-2.5 font-semibold">ROC-AUC</th>
                <th className="px-3 py-2.5 font-semibold">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {robustness.modality_ablations.map((row) => (
                <tr key={row.ablation_name} className="hover:bg-slate-50/70">
                  <td className="px-4 py-2.5 font-medium text-slate-900">
                    {row.ablation_name}
                    {row.weights_renormalized && (
                      <Badge className="ml-2 border-slate-200 bg-slate-50 text-slate-600">
                        Renormalized (Offline)
                      </Badge>
                    )}
                  </td>
                  <td className="px-3 py-2.5 font-mono">
                    {row.threshold_used.toFixed(2)}
                  </td>
                  <td className="px-3 py-2.5 font-semibold">
                    {row.f1_score.toFixed(4)}
                  </td>
                  <td className="px-3 py-2.5">{row.roc_auc.toFixed(4)}</td>
                  <td className="px-3 py-2.5 text-slate-500">{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
    </div>
  );
}
