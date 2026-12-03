"use client";

import React, { useEffect, useState } from "react";
import { apiClient } from "@/lib/api";
import {
  AlertBanner,
  Badge,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import type { ModelVersionInfo, ReadinessResponse } from "@/types/api";

export default function SettingsPage() {
  const [models, setModels] = useState<ModelVersionInfo[]>([]);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([apiClient.getModels(), apiClient.getReadiness()])
      .then(([m, r]) => {
        if (!active) return;
        setModels(m);
        setReadiness(r);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load settings.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <Skeleton className="h-80 w-full rounded-xl" />;

  return (
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title="Read-Only Baseline Model Registry"
        message="This initial release uses frozen, audited baseline research artifacts. Model replacement, adaptive reweighting, and retraining controls are intentionally excluded to preserve scientific integrity."
      />

      {error && <AlertBanner tone="error" message={error} />}

      {readiness && (
        <Card>
          <CardHeader
            title="System Readiness & Policy Configuration"
            description="Live health status of PostgreSQL persistence and loaded ML pipelines"
          />
          <CardContent className="grid grid-cols-1 gap-4 sm:grid-cols-3 text-xs">
            <div className="rounded-lg border border-slate-200 p-3.5">
              <p className="text-slate-500">Application Readiness</p>
              <p className="mt-1 text-base font-bold text-slate-900">
                {readiness.ready ? "READY" : "NOT READY"}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 p-3.5">
              <p className="text-slate-500">Database Connectivity</p>
              <p className="mt-1 text-base font-bold text-slate-900">
                {readiness.database_connected ? "Connected" : "Unavailable"}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 p-3.5">
              <p className="text-slate-500">Response Policy (Offline Simulation)</p>
              <p className="mt-1 font-mono text-xs font-semibold text-slate-900">
                T_warn = 0.1765 | T_block = 0.6097 | T_ref = 0.39
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader
          title="Model Version Registry"
          description="Exact provenance, artifact paths, thresholds, and feature schemas"
        />
        <CardContent className="space-y-4">
          {models.map((m) => (
            <div
              key={m.model_id}
              className="rounded-xl border border-slate-200 bg-slate-50/50 p-4 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {m.model_name}
                  </h3>
                  <p className="font-mono text-[11px] text-slate-500">
                    ID: {m.model_id} • Version: {m.version} • Artifact:{" "}
                    {m.artifact_reference}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {m.is_primary && (
                    <Badge className="border-blue-200 bg-blue-50 text-blue-800">
                      Primary
                    </Badge>
                  )}
                  <Badge
                    className={
                      m.active_status
                        ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                        : "border-rose-200 bg-rose-50 text-rose-800"
                    }
                  >
                    {m.loading_status}
                  </Badge>
                </div>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div>
                  <span className="text-slate-500">Estimator</span>
                  <p className="font-medium text-slate-800">{m.estimator_type}</p>
                </div>
                <div>
                  <span className="text-slate-500">Format</span>
                  <p className="font-medium text-slate-800">{m.model_format}</p>
                </div>
                <div>
                  <span className="text-slate-500">Threshold / Features</span>
                  <p className="font-medium text-slate-800">
                    T*={m.operating_threshold} ({m.feature_count} features)
                  </p>
                </div>
                <div>
                  <span className="text-slate-500">Benchmark Test F1</span>
                  <p className="font-medium text-slate-800">
                    {m.benchmark_test_f1 !== null ? m.benchmark_test_f1.toFixed(4) : "N/A"}
                  </p>
                </div>
              </div>

              <details className="mt-3">
                <summary className="cursor-pointer font-medium text-blue-700 hover:underline">
                  View Expected Feature Schema ({m.expected_features.length} features)
                </summary>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {m.expected_features.map((f) => (
                    <span
                      key={f}
                      className="rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700"
                    >
                      {f}
                    </span>
                  ))}
                </div>
              </details>
            </div>
          ))}
        </CardContent>
      </Card>
    </div>
  );
}
