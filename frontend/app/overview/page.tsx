"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Loader2, Paperclip, ScanSearch } from "lucide-react";
import { apiClient, ApiError } from "@/lib/api";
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
  CardHeader,
  EmptyState,
  Skeleton,
} from "@/components/ui/primitives";
import type { OverviewStatsResponse, ReviewQueueItem } from "@/types/api";

export default function OverviewPage() {
  const router = useRouter();
  const [overview, setOverview] = useState<OverviewStatsResponse | null>(null);
  const [reviewQueue, setReviewQueue] = useState<ReviewQueueItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [quickUrl, setQuickUrl] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([apiClient.getOverview(), apiClient.getReviewQueue("pending")])
      .then(([ov, rq]) => {
        if (!active) return;
        setOverview(ov);
        setReviewQueue(rq);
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

  async function handleQuickScan(e: React.FormEvent) {
    e.preventDefault();
    setScanError(null);
    const trimmed = quickUrl.trim();
    if (!trimmed) {
      setScanError("Enter a webpage URL to analyse.");
      return;
    }
    if (/\s/.test(trimmed)) {
      setScanError("URL must not contain whitespace.");
      return;
    }
    setSubmitting(true);
    try {
      const res = await apiClient.analyzeWebpage({ url: trimmed });
      router.push(`/analysis/${res.analysis_id}`);
    } catch (err) {
      setScanError(
        err instanceof ApiError ? err.message : "Unable to run URL analysis."
      );
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Quick URL Scanner */}
      <Card>
        <CardContent className="p-6">
          <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900">
                Analyse suspicious webpage
              </h1>
              <p className="mt-0.5 text-xs text-slate-500">
                Inspect phishing risk, supporting evidence and security investigations.
              </p>
            </div>
            <Link
              href="/analyze"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline"
            >
              <Paperclip className="h-3.5 w-3.5" />
              Upload HTML / Screenshot
            </Link>
          </div>

          <form
            onSubmit={handleQuickScan}
            className="mt-4 flex flex-col gap-2.5 sm:flex-row"
          >
            <input
              type="text"
              value={quickUrl}
              onChange={(e) => setQuickUrl(e.target.value)}
              placeholder="https://example-login.com/signin"
              aria-label="Suspicious webpage URL"
              className="h-10 flex-1 rounded-md border border-slate-300 bg-white px-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />
            <Button type="submit" size="lg" disabled={submitting}>
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analysing...
                </>
              ) : (
                <>
                  <ScanSearch className="h-4 w-4" />
                  Analyse URL
                </>
              )}
            </Button>
          </form>

          {scanError && (
            <div className="mt-3">
              <AlertBanner tone="error" message={scanError} />
            </div>
          )}
        </CardContent>
      </Card>

      {loading ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {[...Array(4)].map((_, i) => (
              <Skeleton key={i} className="h-20 w-full rounded-lg" />
            ))}
          </div>
          <Skeleton className="h-56 w-full rounded-lg" />
        </div>
      ) : error || !overview ? (
        <AlertBanner
          tone="error"
          title="Backend Unavailable"
          message={error || "Could not connect to FastAPI service."}
        />
      ) : (
        <>
          {/* 4 Minimal Operational KPIs */}
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {[
              { label: "Total Scans", value: overview.total_analyses },
              {
                label: "Flagged",
                value: overview.warn_count + overview.simulate_block_count,
              },
              { label: "Allowed", value: overview.allow_count },
              { label: "Needs Review", value: overview.review_required_count },
            ].map((kpi) => (
              <Card key={kpi.label}>
                <CardContent className="p-4">
                  <p className="text-xs font-medium text-slate-500">
                    {kpi.label}
                  </p>
                  <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                    {kpi.value}
                  </p>
                </CardContent>
              </Card>
            ))}
          </div>

          {/* Recent Investigations & Review Queue */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <Card className="lg:col-span-2">
              <CardHeader
                title="Recent Investigations"
                action={
                  <Link
                    href="/history"
                    className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:underline"
                  >
                    View all <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                }
              />
              <CardContent className="p-0">
                {overview.recent_analyses.length === 0 ? (
                  <div className="p-5">
                    <EmptyState
                      icon={ScanSearch}
                      title="No investigations yet"
                      description="Submit a URL above to run your first phishing check."
                    />
                  </div>
                ) : (
                  <div className="divide-y divide-slate-100">
                    {overview.recent_analyses.slice(0, 6).map((item) => (
                      <Link
                        key={item.analysis_id}
                        href={`/analysis/${item.analysis_id}`}
                        className="flex items-center justify-between gap-3 px-5 py-3 transition-colors hover:bg-slate-50/80"
                      >
                        <div className="min-w-0">
                          <p className="truncate text-sm font-medium text-slate-900">
                            {item.submitted_url}
                          </p>
                          <p className="mt-0.5 text-[11px] text-slate-400">
                            {analysisModeLabel(item.analysis_mode)} ·{" "}
                            {formatDateTime(item.created_at)}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2.5">
                          <span className="font-mono text-xs tabular-nums text-slate-600">
                            {formatScore(item.final_model_score)}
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

            <Card>
              <CardHeader
                title="Cases Requiring Review"
                action={
                  <Link
                    href="/review-queue"
                    className="text-xs font-medium text-blue-700 hover:underline"
                  >
                    Queue
                  </Link>
                }
              />
              <CardContent className="p-0">
                {reviewQueue.length === 0 ? (
                  <p className="p-6 text-center text-xs text-slate-400">
                    No pending reviews.
                  </p>
                ) : (
                  <div className="divide-y divide-slate-100">
                    {reviewQueue.slice(0, 5).map((item) => (
                      <Link
                        key={item.analysis_id}
                        href={`/analysis/${item.analysis_id}`}
                        className="block px-5 py-3 transition-colors hover:bg-slate-50/80"
                      >
                        <p className="truncate text-xs font-medium text-slate-900">
                          {item.submitted_url}
                        </p>
                        <p className="mt-0.5 text-[11px] text-slate-400">
                          URL {formatScore(item.url_score)} ·{" "}
                          {analysisModeLabel(item.analysis_mode)}
                        </p>
                      </Link>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
