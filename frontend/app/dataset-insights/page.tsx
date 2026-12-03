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
import {
  AlertBanner,
  Badge,
  Card,
  CardContent,
  CardHeader,
  Skeleton,
} from "@/components/ui/primitives";
import type { DatasetInsightsResponse } from "@/types/api";

export default function DatasetInsightsPage() {
  const [data, setData] = useState<DatasetInsightsResponse | null>(null);
  const [schemaTab, setSchemaTab] = useState<
    "url_features" | "html_features" | "visual_features"
  >("url_features");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .getDatasetInsights()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load dataset insights.");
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
        title="Dataset Insights Unavailable"
        message={error || "Could not load dataset manifests."}
      />
    );
  }

  const mmllmChart = Object.entries(data.mmllm_splits.splits).map(
    ([split, info]) => ({
      split: split.toUpperCase(),
      Legitimate: info.class_counts["0"] ?? 0,
      Phishing: info.class_counts["1"] ?? 0,
    })
  );

  const schemaRows = data.feature_schema[schemaTab] || [];

  return (
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title={data.source_label}
        message="Statistics below are loaded directly from frozen split manifests (data/splits/*/splits_summary.json) and feature_schema.json. Raw dataset archives are never modified."
      />

      {/* Split & Class Distribution */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="MMLLM Split & Class Distribution (Total = 1,853)"
            description={`Stratified 70/15/15 split (seed=${data.mmllm_splits.seed})`}
          />
          <CardContent>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={mmllmChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="split" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="Legitimate" fill="#0f766e" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Phishing" fill="#be123c" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader
            title="Audited HTML Representation Limits & Governance"
            description="Critical structural findings documented in Phases 2, 7, and 8"
          />
          <CardContent className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3">
                <p className="text-amber-800">Constant HTML Features</p>
                <p className="mt-1 text-xl font-bold text-amber-950">
                  {data.html_representation_audit.constant_features_across_all_splits} /{" "}
                  {data.html_representation_audit.total_features}
                </p>
              </div>
              <div className="rounded-lg border border-blue-200 bg-blue-50/70 p-3">
                <p className="text-blue-800">Total Engineered Features</p>
                <p className="mt-1 text-xl font-bold text-blue-950">
                  {data.feature_counts.total} (30 URL / 25 HTML / 33 Visual)
                </p>
              </div>
            </div>
            <ul className="space-y-1.5 rounded-lg border border-slate-200 bg-slate-50 p-3 text-slate-700">
              {data.governance_notes.map((n, i) => (
                <li key={i}>• {n}</li>
              ))}
            </ul>
          </CardContent>
        </Card>
      </div>

      {/* Feature Schema Explorer */}
      <Card>
        <CardHeader
          title="Canonical 88-Feature Schema Explorer"
          description="Exact input schema preserved across training and unified live inference"
          action={
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  ["url_features", "URL (30)"],
                  ["html_features", "HTML (25)"],
                  ["visual_features", "Visual (33)"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSchemaTab(key)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium ${
                    schemaTab === key
                      ? "bg-blue-700 text-white"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          }
        />
        <CardContent className="max-h-96 overflow-y-auto p-0">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-50 text-slate-600">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Feature Name</th>
                <th className="px-4 py-2.5 font-semibold">Type</th>
                <th className="px-4 py-2.5 font-semibold">Description</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {schemaRows.map((row) => (
                <tr key={row.name}>
                  <td className="px-4 py-2 font-mono font-medium text-slate-900">
                    {row.name}
                  </td>
                  <td className="px-4 py-2">
                    <Badge className="border-slate-200 bg-slate-50 text-slate-700">
                      {row.type}
                    </Badge>
                  </td>
                  <td className="px-4 py-2 text-slate-600">{row.desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
    </div>
  );
}
