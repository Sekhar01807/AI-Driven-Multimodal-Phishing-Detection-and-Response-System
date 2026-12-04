"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  Loader2,
  Paperclip,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/api";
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
      setScanError("Enter a webpage URL to run an investigation.");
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
      {/* Primary Product Action: Quick URL Scanner */}
      <Card>
        <CardContent className="p-6">
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                Inspect a suspicious webpage
              </h1>
              <p className="mt-0.5 text-xs text-slate-500">
                Analyse suspicious webpages, understand phishing risk, inspect
                supporting evidence and manage security investigations.
              </p>
            </div>
            <Link
              href="/analyze"
              className="inline-flex shrink-0 items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-800"
            >
              <Paperclip className="h-3.5 w-3.5" />
              Add HTML &amp; screenshot evidence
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
              placeholder="https://suspicious-domain.com/signin?token=..."
              aria-label="Suspicious webpage URL"
              className="h-10 flex-1 rounded-md border border-slate-300 bg-white px-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />
            <Button
              type="submit"
              size="lg"
              disabled={submitting}
              className="shrink-0"
            >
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

          <p className="mt-2.5 text-[11px] text-slate-400">
            URL-only scans run the URL XGBoost model and route to analyst review
            (REVIEW_REQUIRED). Supply HTML and screenshot in{" "}
            <Link href="/analyze" className="text-slate-600 underline">
              Analyse
            </Link>{" "}
            for full multimodal scoring. URLs are never fetched remotely.
          </p>
        </CardContent>
      </Card>

      {loading ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            {[...Array(4)].map((_, i) => (
              <Skeleton key={i} className="h-24 w-full rounded-lg" />
            ))}
          </div>
          <Skeleton className="h-64 w-full rounded-lg" />
        </div>
      ) : error || !overview ? (
        <AlertBanner
          tone="error"
          title="Security Operations Backend Unavailable"
          message={
            error ||
            "Could not load live investigation summaries. Verify the FastAPI service and database."
          }
        />
      ) : (
        <>
          {/* Compact Operational Detection Summary */}
          <section aria-label="Detection Summary">
            <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-4">
              <Card>
                <CardContent className="flex items-center justify-between p-4">
                  <div>
                    <p className="text-xs font-medium text-slate-500">
                      Total Investigations
                    </p>
                    <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                      {overview.total_analyses}
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      {overview.full_multimodal_count} multimodal ·{" "}
                      {overview.url_only_count} URL-only
                    </p>
                  </div>
                  <ShieldCheck className="h-5 w-5 text-slate-400" />
                </CardContent>
              </Card>

              <Card>
                <CardContent className="flex items-center justify-between p-4">
                  <div>
                    <p className="text-xs font-medium text-slate-500">
                      Flagged Risk
                    </p>
                    <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                      {overview.warn_count + overview.simulate_block_count}
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      {overview.warn_count} WARN ·{" "}
                      {overview.simulate_block_count} SIMULATE_BLOCK
                    </p>
                  </div>
                  <ShieldAlert className="h-5 w-5 text-amber-600" />
                </CardContent>
              </Card>

              <Card>
                <CardContent className="flex items-center justify-between p-4">
                  <div>
                    <p className="text-xs font-medium text-slate-500">
                      Cleared (ALLOW)
                    </p>
                    <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                      {overview.allow_count}
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      Below policy warning cutoff
                    </p>
                  </div>
                  <CheckCircle2 className="h-5 w-5 text-emerald-600" />
                </CardContent>
              </Card>

              <Card>
                <CardContent className="flex items-center justify-between p-4">
                  <div>
                    <p className="text-xs font-medium text-slate-500">
                      Cases Requiring Review
                    </p>
                    <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
                      {overview.review_required_count}
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      {reviewQueue.length} pending analyst triage
                    </p>
                  </div>
                  <ClipboardCheck className="h-5 w-5 text-blue-700" />
                </CardContent>
              </Card>
            </div>
          </section>

          {/* Recent Investigations + Cases Requiring Review */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <Card className="lg:col-span-2">
              <CardHeader
                title="Recent Investigations"
                description="Latest submitted URLs and multimodal evidence scans"
                action={
                  <Link
                    href="/history"
                    className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:underline"
                  >
                    All investigations <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                }
              />
              <CardContent className="p-0">
                {overview.recent_analyses.length === 0 ? (
                  <div className="p-5">
                    <EmptyState
                      icon={ScanSearch}
                      title="No investigations recorded yet"
                      description="Submit a URL above or attach HTML and screenshot evidence on the Analyse page to create your first investigation."
                      action={
                        <Link
                          href="/analyze"
                          className="inline-flex h-8 items-center gap-1.5 rounded-md bg-blue-700 px-3 text-xs font-medium text-white hover:bg-blue-800"
                        >
                          Open Analyse Workflow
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
                        className="flex flex-col gap-2 px-5 py-3 transition-colors hover:bg-slate-50/80 sm:flex-row sm:items-center sm:justify-between"
                      >
                        <div className="min-w-0">
                          <p className="truncate text-sm font-medium text-slate-900">
                            {item.submitted_url}
                          </p>
                          <p className="mt-0.5 text-[11px] text-slate-500">
                            <span className="font-mono">{item.analysis_id}</span>{" "}
                            · {analysisModeLabel(item.analysis_mode)} ·{" "}
                            {formatDateTime(item.created_at)}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2.5">
                          <span className="font-mono text-xs tabular-nums text-slate-600">
                            {item.final_model_score !== null
                              ? formatScore(item.final_model_score)
                              : "Unfused"}
                          </span>
                          <Badge className={decisionBadgeStyle(item.decision)}>
                            {decisionDisplayLabel(item.decision)}
                          </Badge>
                        </div>
                      </Link>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Cases Requiring Review & Recent Activity */}
            <Card>
              <CardHeader
                title="Cases Requiring Review"
                description="Pending REVIEW_REQUIRED triage items"
                action={
                  <Link
                    href="/review-queue"
                    className="text-xs font-medium text-blue-700 hover:underline"
                  >
                    Open queue
                  </Link>
                }
              />
              <CardContent className="p-0">
                {reviewQueue.length === 0 ? (
                  <div className="p-5 text-center text-xs text-slate-500">
                    No pending investigations require manual triage.
                  </div>
                ) : (
                  <div className="divide-y divide-slate-100">
                    {reviewQueue.slice(0, 6).map((item) => (
                      <Link
                        key={item.analysis_id}
                        href={`/analysis/${item.analysis_id}`}
                        className="block px-5 py-3 transition-colors hover:bg-slate-50/80"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-xs font-medium text-slate-900">
                            {item.submitted_url}
                          </span>
                          <Badge className="shrink-0 border-slate-200 bg-slate-100 text-slate-700">
                            {analysisModeLabel(item.analysis_mode)}
                          </Badge>
                        </div>
                        <p className="mt-1 text-[11px] text-slate-500">
                          URL score: {formatScore(item.url_score)} ·{" "}
                          {formatDateTime(item.created_at)}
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
