"use client";

import React, { useEffect, useState } from "react";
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
import { ResearchSubNav } from "@/components/layout/ResearchSubNav";

type RobTab = "perturbations" | "misses_domains" | "html_visual";

export default function RobustnessPage() {
  const [data, setData] = useState<RobustnessResponse | null>(null);
  const [activeTab, setActiveTab] = useState<RobTab>("perturbations");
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
        if (active)
          setError(
            err instanceof Error ? err.message : "Failed to load robustness."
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
        title="Robustness Data Unavailable"
        message={error || "Could not load robustness evaluation results."}
      />
    );
  }

  return (
    <div className="space-y-5">
      <ResearchSubNav />

      <div className="inline-flex flex-wrap gap-1 rounded-lg border border-slate-200 bg-white p-1">
        {(
          [
            ["perturbations", "URL Perturbations"],
            ["misses_domains", "Shared Misses & Domains"],
            ["html_visual", "HTML & Visual Sensitivity"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setActiveTab(key)}
            className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              activeTab === key
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {activeTab === "perturbations" && (
        <Card>
          <CardHeader
            title="Controlled URL Perturbation Sensitivity"
            description="Measures probability shift (|ΔP_url|) and prediction-flip rates across label-preserving and adversarial stress tests"
          />
          <CardContent className="overflow-x-auto p-0">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-4 py-2.5 font-semibold">Perturbation</th>
                  <th className="px-3 py-2.5 font-semibold">Category</th>
                  <th className="px-3 py-2.5 font-semibold">Eligible N</th>
                  <th className="px-3 py-2.5 font-semibold">Mean |ΔP_url|</th>
                  <th className="px-3 py-2.5 font-semibold">Max |ΔP_url|</th>
                  <th className="px-3 py-2.5 font-semibold">URL Flip Rate</th>
                  <th className="px-3 py-2.5 font-semibold">Late Flip Rate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {data.url_perturbations.map((p) => (
                  <tr key={p.perturbation} className="hover:bg-slate-50/70">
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
                            ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                            : "border-amber-200 bg-amber-50 text-amber-800"
                        }
                      >
                        {p.is_label_preserving
                          ? "Label-Preserving"
                          : "Stress Test"}
                      </Badge>
                    </td>
                    <td className="px-3 py-3">{p.eligible_samples}</td>
                    <td className="px-3 py-3 font-mono">
                      {p.mean_abs_delta_url.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 font-mono">
                      {p.max_abs_delta_url.toFixed(4)}
                    </td>
                    <td className="px-3 py-3">
                      {formatPercent(p.url_flip_rate)} ({p.url_prediction_flips})
                    </td>
                    <td className="px-3 py-3 font-semibold text-slate-900">
                      {formatPercent(p.late_fusion_flip_rate)} (
                      {p.late_fusion_flips})
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}

      {activeTab === "misses_domains" && (
        <div className="space-y-5">
          <Card>
            <CardHeader
              title="Persistent Shared Phishing Misses"
              description={`${data.shared_misses_count} of 43 phishing attacks evaded every classifier`}
            />
            <CardContent className="overflow-x-auto p-0">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-2.5 font-semibold">Sample ID</th>
                    <th className="px-3 py-2.5 font-semibold">P_url</th>
                    <th className="px-3 py-2.5 font-semibold">P_late</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {data.shared_misses.map((row, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-slate-700">
                        {String(row.sample_id || "").slice(0, 22)}...
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        {Number(row.p_url || 0).toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        {Number(row.p_weighted_late || 0).toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          <Card>
            <CardHeader
              title="Domain Generalization Audit (MMLLM vs. D1)"
              description="Measures unseen registered-domain generalization vs. domain memorization"
            />
            <CardContent className="space-y-3 text-xs text-slate-700">
              <div className="grid grid-cols-2 gap-3 tabular-nums">
                <div className="rounded-md border border-slate-200 p-3">
                  <p className="text-slate-500">MMLLM Unseen Domains</p>
                  <p className="mt-1 text-lg font-semibold text-slate-900">
                    {Number(
                      data.domain_familiarity.mmllm_domain_overlap
                        .unseen_domain_pct
                    ).toFixed(2)}
                    %
                  </p>
                </div>
                <div className="rounded-md border border-slate-200 p-3">
                  <p className="text-slate-500">D1 Seen-Domain Overlap</p>
                  <p className="mt-1 text-lg font-semibold text-slate-900">
                    {Number(
                      data.domain_familiarity.d1_historical_comparison
                        .d1_seen_domain_pct
                    ).toFixed(2)}
                    %
                  </p>
                </div>
              </div>
              <p className="rounded-md border border-slate-200 bg-slate-50 p-3 leading-relaxed">
                {String(
                  data.domain_familiarity.d1_historical_comparison.finding ?? ""
                )}
              </p>
            </CardContent>
          </Card>
        </div>
      )}

      {activeTab === "html_visual" && (
        <div className="space-y-5">
          <Card>
            <CardHeader
              title="HTML Modality Sensitivity"
              description="Recorded Phase 9 sensitivity summary"
            />
            <CardContent className="overflow-x-auto p-0">
              {data.html_sensitivity.length === 0 ? (
                <p className="p-5 text-xs text-slate-500">
                  No HTML sensitivity records present.
                </p>
              ) : (
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-4 py-2.5 font-semibold">Scenario</th>
                      <th className="px-3 py-2.5 font-semibold">Eligible N</th>
                      <th className="px-3 py-2.5 font-semibold">Mean |ΔP_html|</th>
                      <th className="px-3 py-2.5 font-semibold">Max |ΔP_html|</th>
                      <th className="px-3 py-2.5 font-semibold">HTML Flip Rate</th>
                      <th className="px-3 py-2.5 font-semibold">Mean |ΔP_late|</th>
                      <th className="px-3 py-2.5 font-semibold">Max |ΔP_late|</th>
                      <th className="px-3 py-2.5 font-semibold">Late Flip Rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {data.html_sensitivity.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/70">
                        <td className="px-4 py-3 font-mono font-medium text-slate-900">
                          {String(row.scenario ?? "")}
                          <p className="mt-0.5 font-sans text-[11px] font-normal text-slate-500">
                            {String(row.description ?? "")}
                          </p>
                        </td>
                        <td className="px-3 py-3">{Number(row.samples_evaluated ?? 0)}</td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.mean_abs_delta_html ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.max_abs_delta_html ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3">
                          {formatPercent(Number(row.html_flip_rate ?? 0))} (
                          {Number(row.html_prediction_flips ?? 0)})
                        </td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.mean_abs_delta_late ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.max_abs_delta_late ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3 font-semibold text-slate-900">
                          {formatPercent(Number(row.late_fusion_flip_rate ?? 0))} (
                          {Number(row.late_fusion_flips ?? 0)})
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
              title="Visual Modality Sensitivity"
              description="Recorded Phase 9 visual perturbation summary"
            />
            <CardContent className="overflow-x-auto p-0">
              {data.visual_sensitivity.length === 0 ? (
                <p className="p-5 text-xs text-slate-500">
                  No visual sensitivity records present.
                </p>
              ) : (
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-4 py-2.5 font-semibold">Scenario</th>
                      <th className="px-3 py-2.5 font-semibold">Eligible N</th>
                      <th className="px-3 py-2.5 font-semibold">Mean |ΔP_vis|</th>
                      <th className="px-3 py-2.5 font-semibold">Max |ΔP_vis|</th>
                      <th className="px-3 py-2.5 font-semibold">Visual Flip Rate</th>
                      <th className="px-3 py-2.5 font-semibold">Mean |ΔP_late|</th>
                      <th className="px-3 py-2.5 font-semibold">Max |ΔP_late|</th>
                      <th className="px-3 py-2.5 font-semibold">Late Flip Rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {data.visual_sensitivity.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/70">
                        <td className="px-4 py-3 font-mono font-medium text-slate-900">
                          {String(row.scenario ?? "")}
                          <p className="mt-0.5 font-sans text-[11px] font-normal text-slate-500">
                            {String(row.description ?? "")}
                          </p>
                        </td>
                        <td className="px-3 py-3">{Number(row.samples_evaluated ?? 0)}</td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.mean_abs_delta_vis ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.max_abs_delta_vis ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3">
                          {formatPercent(Number(row.visual_flip_rate ?? 0))} (
                          {Number(row.visual_prediction_flips ?? 0)})
                        </td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.mean_abs_delta_late ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3 font-mono">
                          {Number(row.max_abs_delta_late ?? 0).toFixed(4)}
                        </td>
                        <td className="px-3 py-3 font-semibold text-slate-900">
                          {formatPercent(Number(row.late_fusion_flip_rate ?? 0))} (
                          {Number(row.late_fusion_flips ?? 0)})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
