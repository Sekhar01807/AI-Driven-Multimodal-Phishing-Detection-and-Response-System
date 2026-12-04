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
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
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
        if (active)
          setError(
            err instanceof Error ? err.message : "Failed to load settings."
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

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold tracking-tight text-slate-900">
          Model Versions &amp; Registry
        </h1>
        <p className="mt-0.5 text-xs text-slate-500">
          Read-only provenance of frozen baseline artifacts, thresholds, and
          system readiness.
        </p>
      </div>

      {error && <AlertBanner tone="error" message={error} />}

      {readiness && (
        <Card>
          <CardHeader
            title="Runtime Readiness & Frozen Policy"
            description="Live health status of database persistence and ML pipelines"
          />
          <CardContent className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-md border border-slate-200 p-3">
              <p className="text-slate-500">Engine Readiness</p>
              <p className="mt-1 font-semibold text-slate-900">
                {readiness.ready ? "READY" : "NOT READY"}
              </p>
            </div>
            <div className="rounded-md border border-slate-200 p-3">
              <p className="text-slate-500">Database Connectivity</p>
              <p className="mt-1 font-semibold text-slate-900">
                {readiness.database_connected ? "Connected" : "Unavailable"}
              </p>
            </div>
            <div className="rounded-md border border-slate-200 p-3">
              <p className="text-slate-500">Offline Policy Thresholds</p>
              <p className="mt-1 font-mono font-semibold text-slate-900">
                T_warn=0.1765 · T_block=0.6097 · T_ref=0.39
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      <div className="space-y-3">
        {models.map((m) => (
          <CollapsibleSection
            key={m.model_id}
            title={m.model_name}
            description={`${m.model_id} · ${m.version} · ${m.artifact_reference}`}
            badge={
              <div className="flex items-center gap-1.5">
                {m.is_primary && (
                  <Badge className="border-blue-200 bg-blue-50 text-blue-700">
                    Primary
                  </Badge>
                )}
                <Badge
                  className={
                    m.active_status
                      ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                      : "border-rose-200 bg-rose-50 text-rose-700"
                  }
                >
                  {m.loading_status}
                </Badge>
              </div>
            }
          >
            <div className="space-y-4 text-xs">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div>
                  <span className="text-slate-500">Estimator</span>
                  <p className="font-medium text-slate-900">
                    {m.estimator_type}
                  </p>
                </div>
                <div>
                  <span className="text-slate-500">Format</span>
                  <p className="font-medium text-slate-900">{m.model_format}</p>
                </div>
                <div>
                  <span className="text-slate-500">Threshold / Features</span>
                  <p className="font-mono font-medium text-slate-900">
                    T*={m.operating_threshold} ({m.feature_count})
                  </p>
                </div>
                <div>
                  <span className="text-slate-500">Benchmark Test F1</span>
                  <p className="font-mono font-medium text-slate-900">
                    {m.benchmark_test_f1 !== null
                      ? m.benchmark_test_f1.toFixed(4)
                      : "—"}
                  </p>
                </div>
              </div>

              <div>
                <p className="mb-1.5 font-medium text-slate-600">
                  Expected Input Feature Schema ({m.expected_features.length})
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {m.expected_features.map((f) => (
                    <span
                      key={f}
                      className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-700"
                    >
                      {f}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </CollapsibleSection>
        ))}
      </div>
    </div>
  );
}
