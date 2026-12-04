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
  formatDateTime,
  formatScore,
} from "@/lib/utils";
import {
  AlertBanner,
  Badge,
  Button,
  Card,
  CardContent,
  EmptyState,
  Skeleton,
} from "@/components/ui/primitives";
import type { AnalysisListResponse, AnalysisSummaryItem } from "@/types/api";

export default function HistoryPage() {
  const [data, setData] = useState<AnalysisListResponse | null>(null);
  const [q, setQ] = useState("");
  const [decision, setDecision] = useState("");
  const [mode, setMode] = useState("");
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
  }, [q, decision, mode, page]);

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
        header: "Score",
        accessorKey: "final_model_score",
        cell: ({ row }) => (
          <span className="font-mono text-xs tabular-nums text-slate-800">
            {formatScore(row.original.final_model_score)}
          </span>
        ),
      },
      {
        header: "Decision",
        accessorKey: "decision",
        cell: ({ row }) => (
          <Badge className={decisionBadgeStyle(row.original.decision)}>
            {row.original.decision}
          </Badge>
        ),
      },
      {
        header: "Time",
        accessorKey: "created_at",
        cell: ({ row }) => (
          <span className="text-xs text-slate-500">
            {formatDateTime(row.original.created_at)}
          </span>
        ),
      },
      {
        header: "",
        id: "actions",
        cell: ({ row }) => (
          <div className="flex items-center justify-end gap-2">
            <Link
              href={`/analysis/${row.original.analysis_id}`}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              View <ExternalLink className="h-3 w-3" />
            </Link>
            <a
              href={apiClient.getReportDownloadUrl(row.original.analysis_id)}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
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
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex gap-1 rounded-lg border border-slate-200 bg-white p-1">
          <Link
            href="/history"
            className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white"
          >
            All Investigations
          </Link>
          <Link
            href="/review-queue"
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
          >
            Review Queue
          </Link>
        </div>
      </div>

      <Card>
        <CardContent className="space-y-4 p-5">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-4">
            <div className="relative sm:col-span-2">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={q}
                onChange={(e) => {
                  setPage(1);
                  setQ(e.target.value);
                }}
                placeholder="Search URL or ID..."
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
          </div>

          {error && <AlertBanner tone="error" message={error} />}

          {loading ? (
            <Skeleton className="h-56 w-full" />
          ) : !data || data.items.length === 0 ? (
            <EmptyState
              icon={History}
              title="No matching investigations"
              description="Adjust your search or submit a new webpage analysis."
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
                  Page {data.page} of {data.total_pages} ({data.total} total)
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
