"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, FileText } from "lucide-react";
import { apiClient } from "@/lib/api";
import { formatDateTime } from "@/lib/utils";
import {
  AlertBanner,
  Card,
  CardContent,
  CardHeader,
  EmptyState,
  Skeleton,
} from "@/components/ui/primitives";
import type { AnalysisSummaryItem, ReportMetadata } from "@/types/api";

export default function ReportsPage() {
  const [reports, setReports] = useState<ReportMetadata[]>([]);
  const [scans, setScans] = useState<AnalysisSummaryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiClient.getReports(),
      apiClient.getHistory({ page: 1, page_size: 20 }),
    ])
      .then(([rep, hist]) => {
        if (!active) return;
        setReports(rep);
        setScans(hist.items);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load reports.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <Skeleton className="h-80 w-full rounded-xl" />;
  if (error) return <AlertBanner tone="error" message={error} />;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Generate & Download PDF Analysis Reports"
          description="Reports contain verified modality scores, policy outcomes, SHAP drivers, and explicit scientific limitations"
        />
        <CardContent>
          {scans.length === 0 ? (
            <EmptyState
              icon={FileText}
              title="No scans available for reporting"
              description="Run a URL or multimodal analysis first to generate downloadable PDF reports."
              action={
                <Link
                  href="/analyze"
                  className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-xs font-medium text-white hover:bg-blue-800"
                >
                  Analyse Webpage
                </Link>
              }
            />
          ) : (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Analysis ID</th>
                    <th className="px-4 py-3 font-semibold">Submitted URL</th>
                    <th className="px-4 py-3 font-semibold">Decision</th>
                    <th className="px-4 py-3 font-semibold">Created</th>
                    <th className="px-4 py-3 font-semibold">PDF Report</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {scans.map((s) => (
                    <tr key={s.analysis_id}>
                      <td className="px-4 py-3 font-mono text-slate-700">
                        <Link
                          href={`/analysis/${s.analysis_id}`}
                          className="text-blue-700 hover:underline"
                        >
                          {s.analysis_id}
                        </Link>
                      </td>
                      <td className="max-w-xs truncate px-4 py-3 text-slate-800">
                        {s.submitted_url}
                      </td>
                      <td className="px-4 py-3 font-medium">{s.decision}</td>
                      <td className="px-4 py-3 text-slate-500">
                        {formatDateTime(s.created_at)}
                      </td>
                      <td className="px-4 py-3">
                        <a
                          href={apiClient.getReportDownloadUrl(s.analysis_id)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-800"
                        >
                          <Download className="h-3.5 w-3.5" /> Download PDF
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>

      {reports.length > 0 && (
        <Card>
          <CardHeader
            title="Previously Generated Report Records"
            description="Persisted report metadata stored in PostgreSQL"
          />
          <CardContent className="divide-y divide-slate-100 p-0 text-xs">
            {reports.map((r) => (
              <div
                key={r.id}
                className="flex items-center justify-between px-5 py-3"
              >
                <div>
                  <span className="font-mono font-medium text-slate-800">
                    {r.analysis_id}
                  </span>
                  <span className="ml-3 text-slate-500">
                    Generated {formatDateTime(r.generated_at)}
                  </span>
                </div>
                <a
                  href={apiClient.getReportDownloadUrl(r.analysis_id)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-blue-700 hover:underline"
                >
                  Download PDF
                </a>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
