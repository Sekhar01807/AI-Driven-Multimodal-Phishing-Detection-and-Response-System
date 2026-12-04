"use client";

import React, { useEffect, useState } from "react";
import { apiClient } from "@/lib/api";
import {
  AlertBanner,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import type { BenchmarkMetricsResponse, DatasetInsightsResponse } from "@/types/api";

export default function MethodologyPage() {
  const [metrics, setMetrics] = useState<BenchmarkMetricsResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetInsightsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([apiClient.getMetrics(), apiClient.getDatasetInsights()])
      .then(([m, d]) => {
        if (!active) return;
        setMetrics(m);
        setDataset(d);
      })
      .catch((err) => {
        if (active)
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load methodology metadata."
          );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <Skeleton className="h-80 w-full rounded-lg" />;
  if (error) return <AlertBanner tone="error" message={error} />;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold tracking-tight text-slate-900">
          Research Methodology &amp; Scientific Boundaries
        </h1>
        <p className="mt-0.5 text-xs text-slate-500">
          Documents the offline multimodal ML pipeline, validation protocol, and
          audited scope limitations.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="1. Multimodal Pipeline Architecture"
            description="Three isolated unimodal branches combined via convex late fusion"
          />
          <CardContent className="space-y-2.5 text-xs leading-relaxed text-slate-700">
            <p>
              <strong>URL Branch (30 features):</strong> Lexical, structural, and
              heuristic indicators classified by XGBoost (T*=0.55).
            </p>
            <p>
              <strong>HTML Branch (25 features):</strong> Static document length
              and markup indicators classified by Random Forest (T*=0.37).
            </p>
            <p>
              <strong>Visual Branch (33 features):</strong> Classical geometry,
              luminance, edge-density, and RGB histogram cues classified by
              Random Forest (T*=0.40).
            </p>
            {metrics && (
              <p className="rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-[11px]">
                P_late = {metrics.fusion_weights.url}·P_url +{" "}
                {metrics.fusion_weights.html}·P_html +{" "}
                {metrics.fusion_weights.visual}·P_vis (T*={metrics.late_fusion_threshold})
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="2. Leakage-Free Governance & Splitting"
            description="Stratified 70/15/15 partitioning on MMLLM (N=1,853)"
          />
          <CardContent className="space-y-2 text-xs leading-relaxed text-slate-700">
            {dataset?.governance_notes.map((note, idx) => (
              <p key={idx}>• {note}</p>
            ))}
            <p>
              • Preprocessing pipelines (`SimpleImputer` + `StandardScaler`)
              and decision thresholds were fitted strictly on training/validation
              partitions prior to single-pass test evaluation.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="3. Offline Response Policy & Missing Modalities"
            description="Deterministic policy thresholds derived on validation split"
          />
          <CardContent className="space-y-2 text-xs leading-relaxed text-slate-700">
            <p>
              • <strong>ALLOW:</strong> Fused score &lt; 0.1765 (low suspicion;
              does not prove safety).
            </p>
            <p>
              • <strong>WARN:</strong> 0.1765 ≤ fused score &lt; 0.6097
              (step-up scrutiny).
            </p>
            <p>
              • <strong>SIMULATE_BLOCK:</strong> Fused score ≥ 0.6097 (offline
              policy simulation; never blocks live traffic).
            </p>
            <p>
              • <strong>REVIEW_REQUIRED:</strong> Enforced whenever one or more
              modalities are missing; weights are never silently renormalized.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="4. Audited Limitations"
            description="Documented constraints from Phases 7–9"
          />
          <CardContent className="space-y-2 text-xs leading-relaxed text-slate-700">
            <p>
              • <strong>Statistical Inconclusiveness:</strong> Late fusion F1
              gain (+0.03194) has a 95% paired bootstrap CI of [-0.0257,
              +0.0944] crossing zero (McNemar p=0.7266).
            </p>
            <p>
              • <strong>HTML Summary Scope:</strong> 17 of 25 HTML features had
              zero variance across MMLLM splits due to text-summary inputs.
            </p>
            <p>
              • <strong>Uncalibrated Risk Scores:</strong> Test ECE is 15.01%;
              risk indices must not be interpreted as calibrated probabilities.
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
