"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, FileText } from "lucide-react";
import { apiClient } from "@/lib/api";
import { decisionBadgeStyle, formatDateTime } from "@/lib/utils";
import {
  AlertBanner,
  Badge,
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
        if (active)
          setError(
            err instanceof Error ? err.message : "Failed to load reports."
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
          Investigation Reports
        </h1>
        <p className="mt-0.5 text-xs text-slate-500">
          Generate and download audit-ready PDF summaries for any investigation.
        </p>
      </div>

      <Card>
        <CardHeader
          title="Downloadable Investigation PDFs"
          description="Includes modality scores, policy outcomes, TreeSHAP contributors, and calibration disclosures"
        />
        <CardContent>
          {scans.length === 0 ? (
            <EmptyState
              icon={FileText}
              title="No investigations available"
              description="Analyse a webpage first to generate downloadable PDF investigation reports."
              action={
                <Link
                  href="/analyze"
                  className="inline-flex h-8 items-center rounded-md bg-blue-700 px-3 text-xs font-medium text-white hover:bg-blue-800"
                >
                  Analyse Webpage
                </Link>
              }
            />
          ) : (
            <div className="overflow-x-auto rounded-md border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-2.5 font-semibold">Investigation ID</th>
                    <th className="px-4 py-2.5 font-semibold">Target URL</th>
                    <th className="px-4 py-2.5 font-semibold">Decision</th>
                    <th className="px-4 py-2.5 font-semibold">Submitted</th>
                    <th className="px-4 py-2.5 font-semibold">Report</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {scans.map((s) => (
                    <tr key={s.analysis_id} className="hover:bg-slate-50/70">
                      <td className="px-4 py-2.5 font-mono">
                        <Link
                          href={`/analysis/${s.analysis_id}`}
                          className="text-blue-700 hover:underline"
                        >
                          {s.analysis_id}
                        </Link>
                      </td>
                      <td className="max-w-xs truncate px-4 py-2.5 text-slate-800">
                        {s.submitted_url}
                      </td>
                      <td className="px-4 py-2.5">
                        <Badge className={decisionBadgeStyle(s.decision)}>
                          {s.decision}
                        </Badge>
                      </td>
                      <td className="px-4 py-2.5 text-slate-500">
                        {formatDateTime(s.created_at)}
                      </td>
                      <td className="px-4 py-2.5">
                        <a
                          href={apiClient.getReportDownloadUrl(s.analysis_id)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex h-7 items-center gap-1.5 rounded-md bg-blue-700 px-2.5 text-xs font-medium text-white hover:bg-blue-800"
                        >
                          <Download className="h-3.5 w-3.5" /> PDF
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
            title="Generated PDF Archive"
            description="Records persisted in database"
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
                  className="font-medium text-blue-700 hover:underline"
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
