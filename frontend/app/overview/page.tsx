"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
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
  EmptyState,
  Skeleton,
} from "@/components/ui/primitives";
import type {
  BenchmarkMetricsResponse,
  ModelVersionInfo,
  OverviewStatsResponse,
} from "@/types/api";

export default function OverviewPage() {
  const [overview, setOverview] = useState<OverviewStatsResponse | null>(null);
  const [models, setModels] = useState<ModelVersionInfo[]>([]);
  const [benchmark, setBenchmark] = useState<BenchmarkMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiClient.getOverview(),
      apiClient.getModels(),
      apiClient.getMetrics(),
    ])
      .then(([ov, md, bm]) => {
        if (!active) return;
        setOverview(ov);
        setModels(md);
        setBenchmark(bm);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load overview.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[...Array(4)].map((_, i) => (
            <Skeleton key={i} className="h-28 w-full rounded-xl" />
          ))}
        </div>
        <Skeleton className="h-64 w-full rounded-xl" />
      </div>
    );
  }

  if (error || !overview) {
    return (
      <AlertBanner
        tone="error"
        title="Backend Service Unavailable"
        message={
          error ||
          "Could not load live application overview. Verify FastAPI and database connectivity."
        }
      />
    );
  }

  const statCards = [
    {
      label: "Total Live Analyses",
      value: overview.total_analyses,
      sub: `${overview.full_multimodal_count} full multimodal | ${overview.url_only_count} URL-only`,
      icon: Activity,
      tone: "text-blue-700 bg-blue-50",
    },
    {
      label: "ALLOW Decisions",
      value: overview.allow_count,
      sub: "Below warning threshold (offline simulation)",
      icon: CheckCircle2,
      tone: "text-emerald-700 bg-emerald-50",
    },
    {
      label: "WARN / SIMULATE_BLOCK",
      value: overview.warn_count + overview.simulate_block_count,
      sub: `${overview.warn_count} WARN | ${overview.simulate_block_count} SIMULATE_BLOCK`,
      icon: ShieldAlert,
      tone: "text-amber-700 bg-amber-50",
    },
    {
      label: "REVIEW_REQUIRED Queue",
      value: overview.review_required_count,
      sub: "Incomplete or URL-only scans routed to analyst triage",
      icon: ClipboardCheck,
      tone: "text-indigo-700 bg-indigo-50",
    },
  ];

  return (
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title="Operational Scope & Separation of Metrics"
        message="Live scan counters below are computed strictly from persisted application scans. Frozen research benchmarks (MMLLM N=278 test split) are labeled separately and never mixed with live scan history."
      />

      {/* Live Application Stats */}
      <section aria-label="Live Application Statistics">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Live Application Database ({overview.source_label})
          </h2>
          <Link
            href="/analyze"
            className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:underline"
          >
            Run new scan <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {statCards.map((card) => {
            const Icon = card.icon;
            return (
              <Card key={card.label}>
                <CardContent className="flex items-start justify-between p-5">
                  <div>
                    <p className="text-xs font-medium text-slate-500">
                      {card.label}
                    </p>
                    <p className="mt-1 text-2xl font-bold text-slate-900">
                      {card.value}
                    </p>
                    <p className="mt-1 text-[11px] text-slate-500">{card.sub}</p>
                  </div>
                  <div className={`rounded-lg p-2.5 ${card.tone}`}>
                    <Icon className="h-5 w-5" />
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Recent Analyses */}
        <Card className="lg:col-span-2">
          <CardHeader
            title="Recent Analyses"
            description="Latest submissions stored in application database"
            action={
              <Link
                href="/history"
                className="text-xs font-medium text-blue-700 hover:underline"
              >
                View all history
              </Link>
            }
          />
          <CardContent className="p-0">
            {overview.recent_analyses.length === 0 ? (
              <div className="p-6">
                <EmptyState
                  icon={ScanSearch}
                  title="No analyses recorded yet"
                  description="Submit a URL (with optional HTML and screenshot files) on the Analyse Webpage page to run the saved ML pipeline."
                  action={
                    <Link
                      href="/analyze"
                      className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-xs font-medium text-white hover:bg-blue-800"
                    >
                      Analyse a Webpage
                    </Link>
                  }
                />
              </div>
            ) : (
              <div className="divide-y divide-slate-100">
                {overview.recent_analyses.map((item) => (
                  <Link
                    key={item.analysis_id}
                    href={`/analysis/${item.analysis_id}`}
                    className="flex flex-col gap-2 px-5 py-3.5 transition-colors hover:bg-slate-50 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-slate-900">
                        {item.submitted_url}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        {item.analysis_id} • {analysisModeLabel(item.analysis_mode)} •{" "}
                        {formatDateTime(item.created_at)}
                      </p>
                    </div>
                    <div className="flex shrink-0 items-center gap-3">
                      <span className="text-xs font-mono text-slate-600">
                        {item.final_model_score !== null
                          ? `Score ${formatScore(item.final_model_score)}`
                          : "Unfused"}
                      </span>
                      <Badge className={decisionBadgeStyle(item.decision)}>
                        {item.decision}
                      </Badge>
                    </div>
                  </Link>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Loaded Baseline Model Versions */}
        <Card>
          <CardHeader
            title="Active Baseline Models"
            description="Frozen research models loaded at startup"
            action={
              <Link
                href="/settings"
                className="text-xs font-medium text-blue-700 hover:underline"
              >
                Registry
              </Link>
            }
          />
          <CardContent className="space-y-3">
            {models.map((m) => (
              <div
                key={m.model_id}
                className="rounded-lg border border-slate-200 bg-slate-50/70 p-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-900">
                    {m.model_name}
                  </span>
                  <Badge
                    className={
                      m.loading_status === "loaded"
                        ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                        : "border-rose-200 bg-rose-50 text-rose-800"
                    }
                  >
                    {m.loading_status}
                  </Badge>
                </div>
                <p className="mt-1 text-[11px] text-slate-500">
                  {m.estimator_type} • {m.feature_count} features • T*={m.operating_threshold}
                </p>
              </div>
            ))}

            {benchmark && (
              <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3 text-xs text-blue-950">
                <div className="flex items-center gap-1.5 font-semibold">
                  <ShieldCheck className="h-4 w-4 text-blue-700" />
                  Frozen Late Fusion Weights
                </div>
                <p className="mt-1 text-[11px] text-blue-900">
                  URL: {benchmark.fusion_weights.url} | HTML:{" "}
                  {benchmark.fusion_weights.html} | Visual:{" "}
                  {benchmark.fusion_weights.visual} (T*={benchmark.late_fusion_threshold})
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Frozen Research Summary */}
      {benchmark && (
        <Card>
          <CardHeader
            title="Frozen Research Benchmark Reference (MMLLM Held-Out Test, N=278)"
            description={benchmark.statistical_audit.scientific_conclusion}
            action={
              <Link
                href="/performance"
                className="text-xs font-medium text-blue-700 hover:underline"
              >
                Full Benchmark Details
              </Link>
            }
          />
          <CardContent className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
            {benchmark.models
              .filter((m) => m.model_key !== "dummy_majority" && m.model_key !== "unweighted_late_fusion")
              .map((m) => (
                <div
                  key={m.model_key}
                  className="rounded-lg border border-slate-200 p-3"
                >
                  <p className="text-xs font-medium text-slate-500">
                    {m.display_name}
                  </p>
                  <p className="mt-1 text-lg font-bold text-slate-900">
                    F1 {m.f1_score.toFixed(4)}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Acc {(m.accuracy * 100).toFixed(2)}% | AUC {m.roc_auc.toFixed(4)}
                  </p>
                </div>
              ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
