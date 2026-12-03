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
import { formatPercent } from "@/lib/utils";
import {
  AlertBanner,
  Badge,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import type { RobustnessResponse } from "@/types/api";

export default function RobustnessPage() {
  const [data, setData] = useState<RobustnessResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .getRobustness()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load robustness.");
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
        title="Robustness Data Unavailable"
        message={error || "Could not load robustness evaluation results."}
      />
    );
  }

  return (
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title={data.source_label}
        message="Results below reflect controlled offline perturbation stress tests and modality ablations executed on the frozen MMLLM test set in Phase 9."
      />

      {/* URL Perturbation Table */}
      <Card>
        <CardHeader
          title="Controlled URL Perturbation Sensitivity"
          description="Measures probability shift (|ΔP_url|) and prediction-flip rates across label-preserving and adversarial stress tests"
        />
        <CardContent className="overflow-x-auto p-0">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-4 py-3 font-semibold">Perturbation</th>
                <th className="px-3 py-3 font-semibold">Category</th>
                <th className="px-3 py-3 font-semibold">Eligible N</th>
                <th className="px-3 py-3 font-semibold">Mean |ΔP_url|</th>
                <th className="px-3 py-3 font-semibold">Max |ΔP_url|</th>
                <th className="px-3 py-3 font-semibold">URL Flip Rate</th>
                <th className="px-3 py-3 font-semibold">Late Flip Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.url_perturbations.map((p) => (
                <tr key={p.perturbation} className="hover:bg-slate-50">
                  <td className="px-4 py-3 font-mono font-medium text-slate-900">
                    {p.perturbation}
                    <p className="mt-0.5 font-sans text-[11px] font-normal text-slate-500">
                      {p.description}
                    </p>
                  </td>
                  <td className="px-3 py-3">
                    <Badge
                      className={
                        p.is_label_preserving
                          ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                          : "border-amber-200 bg-amber-50 text-amber-800"
                      }
                    >
                      {p.is_label_preserving ? "Label-Preserving" : "Stress Test"}
                    </Badge>
                  </td>
                  <td className="px-3 py-3">{p.eligible_samples}</td>
                  <td className="px-3 py-3 font-mono">{p.mean_abs_delta_url.toFixed(4)}</td>
                  <td className="px-3 py-3 font-mono">{p.max_abs_delta_url.toFixed(4)}</td>
                  <td className="px-3 py-3">
                    {formatPercent(p.url_flip_rate)} ({p.url_prediction_flips})
                  </td>
                  <td className="px-3 py-3 font-semibold">
                    {formatPercent(p.late_fusion_flip_rate)} ({p.late_fusion_flips})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>

      {/* Modality Ablation Results */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Modality Ablation Performance (F1-Score)"
            description="Offline evaluation of dropped-modality impact with surviving weights renormalized (note: live app routes missing modalities to REVIEW_REQUIRED)"
          />
          <CardContent>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data.modality_ablations}
                  layout="vertical"
                  margin={{ top: 8, right: 20, left: 20, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="ablation_name"
                    width={175}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip formatter={(val: number) => [val.toFixed(4), "F1-Score"]} />
                  <Bar dataKey="f1_score" fill="#0f766e" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="Persistent Shared Phishing Misses & Domain Generalization"
            description={`${data.shared_misses_count} of 43 phishing captures evaded all classifiers`}
          />
          <CardContent className="space-y-4 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
              <p className="font-semibold text-slate-800">
                MMLLM vs. Dataset D1 Domain Overlap Audit
              </p>
              <p className="mt-1 leading-relaxed text-slate-600">
                In MMLLM test (N=278),{" "}
                <strong>
                  {Number(data.domain_familiarity.mmllm_domain_overlap.unseen_domain_pct).toFixed(2)}%
                </strong>{" "}
                of samples come from unseen registered domains (vs. 53.33% seen-domain
                overlap in Dataset D1 random splits).
              </p>
            </div>

            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Sample ID</th>
                    <th className="px-3 py-2 font-semibold">P_url</th>
                    <th className="px-3 py-2 font-semibold">P_late</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.shared_misses.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-3 py-2 font-mono text-[11px]">
                        {String(row.sample_id || "").slice(0, 18)}...
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {Number(row.p_url || 0).toFixed(4)}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {Number(row.p_weighted_late || 0).toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
