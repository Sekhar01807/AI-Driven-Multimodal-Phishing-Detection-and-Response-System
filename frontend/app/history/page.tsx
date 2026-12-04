"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  flexRender,
  getCoreRowModel,
  useReactTable,
  type ColumnDef,
} from "@tanstack/react-table";
import { Download, ExternalLink, History, Search } from "lucide-react";
import { apiClient } from "@/lib/api";
import {
  analysisModeLabel,
  decisionBadgeStyle,
  decisionDisplayLabel,
  formatDateTime,
  formatScore,
} from "@/lib/utils";
import {
  AlertBanner,
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  EmptyState,
  Skeleton,
} from "@/components/ui/primitives";
import type { AnalysisListResponse, AnalysisSummaryItem } from "@/types/api";

export default function HistoryPage() {
  const [data, setData] = useState<AnalysisListResponse | null>(null);
  const [q, setQ] = useState("");
  const [decision, setDecision] = useState("");
  const [mode, setMode] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    apiClient
      .getHistory({
        q: q || undefined,
        decision: decision || undefined,
        analysis_mode: mode || undefined,
        date_from: dateFrom ? new Date(dateFrom).toISOString() : undefined,
        date_to: dateTo
          ? new Date(`${dateTo}T23:59:59`).toISOString()
          : undefined,
        page,
        page_size: 15,
      })
      .then((res) => {
        setData(res);
        setError(null);
      })
      .catch((err) => {
        setError(
          err instanceof Error ? err.message : "Failed to load investigations."
        );
      })
      .finally(() => setLoading(false));
  }, [q, decision, mode, dateFrom, dateTo, page]);

  useEffect(() => {
    load();
  }, [load]);

  const columns = useMemo<ColumnDef<AnalysisSummaryItem>[]>(
    () => [
      {
        header: "Target URL",
        accessorKey: "submitted_url",
        cell: ({ row }) => (
          <div className="max-w-xs">
            <Link
              href={`/analysis/${row.original.analysis_id}`}
              className="block truncate font-medium text-blue-700 hover:underline"
            >
              {row.original.submitted_url}
            </Link>
            <span className="font-mono text-[11px] text-slate-400">
              {row.original.analysis_id}
            </span>
          </div>
        ),
      },
      {
        header: "Mode",
        accessorKey: "analysis_mode",
        cell: ({ row }) => (
          <span className="text-xs text-slate-700">
            {analysisModeLabel(row.original.analysis_mode)}
          </span>
        ),
      },
      {
        header: "Fused Score",
        accessorKey: "final_model_score",
        cell: ({ row }) => (
          <span className="font-mono text-xs tabular-nums text-slate-800">
            {row.original.final_model_score !== null
              ? formatScore(row.original.final_model_score)
              : "Unfused"}
          </span>
        ),
      },
      {
        header: "Decision",
        accessorKey: "decision",
        cell: ({ row }) => (
          <Badge className={decisionBadgeStyle(row.original.decision)}>
            {decisionDisplayLabel(row.original.decision)}
          </Badge>
        ),
      },
      {
        header: "Timestamp",
        accessorKey: "created_at",
        cell: ({ row }) => (
          <span className="text-xs text-slate-500">
            {formatDateTime(row.original.created_at)}
          </span>
        ),
      },
      {
        header: "Actions",
        id: "actions",
        cell: ({ row }) => (
          <div className="flex items-center gap-2">
            <Link
              href={`/analysis/${row.original.analysis_id}`}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Inspect <ExternalLink className="h-3 w-3" />
            </Link>
            <a
              href={apiClient.getReportDownloadUrl(row.original.analysis_id)}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              aria-label={`Download PDF report for ${row.original.analysis_id}`}
            >
              <Download className="h-3 w-3" /> PDF
            </a>
          </div>
        ),
      },
    ],
    []
  );

  const table = useReactTable({
    data: data?.items ?? [],
    columns,
    getCoreRowModel: getCoreRowModel(),
  });

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-slate-900">
            Security Investigations
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Search, filter, and inspect persisted phishing scans and evidence.
          </p>
        </div>
        <Link
          href="/review-queue"
          className="inline-flex h-8 items-center rounded-md border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          View Review Queue
        </Link>
      </div>

      <Card>
        <CardHeader
          title="Investigation Log"
          description="Persisted URL and multimodal analyses"
        />
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
            <div className="relative lg:col-span-2">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={q}
                onChange={(e) => {
                  setPage(1);
                  setQ(e.target.value);
                }}
                placeholder="Search URL or investigation ID..."
                aria-label="Search scan history"
                className="h-9 w-full rounded-md border border-slate-300 bg-white pl-8 pr-3 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <select
              value={decision}
              onChange={(e) => {
                setPage(1);
                setDecision(e.target.value);
              }}
              aria-label="Filter by decision"
              className="h-9 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-800"
            >
              <option value="">All Decisions</option>
              <option value="ALLOW">ALLOW</option>
              <option value="WARN">WARN</option>
              <option value="SIMULATE_BLOCK">SIMULATE_BLOCK</option>
              <option value="REVIEW_REQUIRED">REVIEW_REQUIRED</option>
            </select>

            <select
              value={mode}
              onChange={(e) => {
                setPage(1);
                setMode(e.target.value);
              }}
              aria-label="Filter by analysis mode"
              className="h-9 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-800"
            >
              <option value="">All Modes</option>
              <option value="full_multimodal">Full Multimodal</option>
              <option value="url_only">URL-Only</option>
              <option value="partial_multimodal">Partial Multimodal</option>
            </select>

            <div className="flex gap-2">
              <input
                type="date"
                value={dateFrom}
                onChange={(e) => {
                  setPage(1);
                  setDateFrom(e.target.value);
                }}
                aria-label="From date"
                className="h-9 w-full rounded-md border border-slate-300 bg-white px-2 text-xs text-slate-700"
              />
              <input
                type="date"
                value={dateTo}
                onChange={(e) => {
                  setPage(1);
                  setDateTo(e.target.value);
                }}
                aria-label="To date"
                className="h-9 w-full rounded-md border border-slate-300 bg-white px-2 text-xs text-slate-700"
              />
            </div>
          </div>

          {error && <AlertBanner tone="error" message={error} />}

          {loading ? (
            <Skeleton className="h-64 w-full" />
          ) : !data || data.items.length === 0 ? (
            <EmptyState
              icon={History}
              title="No matching investigations"
              description="Adjust your search or filter criteria, or run a new webpage analysis."
              action={
                <Link
                  href="/analyze"
                  className="inline-flex h-8 items-center rounded-md bg-blue-700 px-3 text-xs font-medium text-white hover:bg-blue-800"
                >
                  New Analysis
                </Link>
              }
            />
          ) : (
            <>
              <div className="overflow-x-auto rounded-md border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    {table.getHeaderGroups().map((hg) => (
                      <tr key={hg.id}>
                        {hg.headers.map((header) => (
                          <th key={header.id} className="px-4 py-2.5 font-semibold">
                            {flexRender(
                              header.column.columnDef.header,
                              header.getContext()
                            )}
                          </th>
                        ))}
                      </tr>
                    ))}
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {table.getRowModel().rows.map((row) => (
                      <tr key={row.id} className="hover:bg-slate-50/70">
                        {row.getVisibleCells().map((cell) => (
                          <td key={cell.id} className="px-4 py-2.5">
                            {flexRender(
                              cell.column.columnDef.cell,
                              cell.getContext()
                            )}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>
                  Page {data.page} of {data.total_pages} ({data.total} investigations)
                </span>
                <div className="flex gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    Previous
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={page >= data.total_pages}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    Next
                  </Button>
                </div>
              </div>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
