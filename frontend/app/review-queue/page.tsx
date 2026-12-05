"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ClipboardCheck, Download, ExternalLink, Save } from "lucide-react";
import { apiClient, ApiError } from "@/lib/api";
import {
  analysisModeLabel,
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
import type { ReviewQueueItem } from "@/types/api";

const REVIEW_STATUSES = [
  "pending",
  "in_review",
  "confirmed_suspicious",
  "confirmed_benign",
  "escalated",
];

export default function ReviewQueuePage() {
  const [items, setItems] = useState<ReviewQueueItem[]>([]);
  const [filterStatus, setFilterStatus] = useState("");
  const [notesDraft, setNotesDraft] = useState<Record<string, string>>({});
  const [statusDraft, setStatusDraft] = useState<Record<string, string>>({});
  const [savingId, setSavingId] = useState<string | null>(null);
  const [analystKey, setAnalystKey] = useState("");
  const [needsAnalystKey, setNeedsAnalystKey] = useState(false);
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    apiClient
      .getReviewQueue(filterStatus || undefined)
      .then((res) => {
        setItems(res);
        const notesMap: Record<string, string> = {};
        const statusMap: Record<string, string> = {};
        for (const item of res) {
          notesMap[item.analysis_id] = item.reviewer_notes ?? "";
          statusMap[item.analysis_id] = item.review_status;
        }
        setNotesDraft(notesMap);
        setStatusDraft(statusMap);
        setError(null);
      })
      .catch((err) => {
        setError(
          err instanceof Error ? err.message : "Failed to load review queue."
        );
      })
      .finally(() => setLoading(false));
  }, [filterStatus]);

  useEffect(() => {
    load();
  }, [load]);

  async function handleSave(analysisId: string) {
    setSavingId(analysisId);
    setMessage(null);
    setError(null);
    try {
      await apiClient.updateReviewRecord(
        analysisId,
        {
          review_status: statusDraft[analysisId] || "in_review",
          reviewer_notes: notesDraft[analysisId] || "",
        },
        analystKey
      );
      setNeedsAnalystKey(false);
      setMessage(`Saved analyst triage record for ${analysisId}.`);
      load();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setNeedsAnalystKey(true);
        setError("Enter a valid X-Analyst-Key token to save triage updates.");
      } else {
        setError(err instanceof Error ? err.message : "Failed to save review.");
      }
    } finally {
      setSavingId(null);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex gap-1 rounded-lg border border-slate-200 bg-white p-1">
          <Link
            href="/history"
            className="rounded-md px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
          >
            All Investigations
          </Link>
          <Link
            href="/review-queue"
            className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white"
          >
            Review Queue
          </Link>
        </div>
      </div>

      <Card>
        <CardHeader
          title="REVIEW_REQUIRED Triage Queue"
          description="Human triage notes never alter ML model predictions"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={filterStatus}
                onChange={(e) => setFilterStatus(e.target.value)}
                aria-label="Filter review status"
                className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-800"
              >
                <option value="">All Statuses</option>
                {REVIEW_STATUSES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <a
                href={apiClient.getReviewExportUrl("csv")}
                className="inline-flex h-8 items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> CSV
              </a>
              <a
                href={apiClient.getReviewExportUrl("json")}
                className="inline-flex h-8 items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> JSON
              </a>
            </div>
          }
        />
        <CardContent className="space-y-4">
          {needsAnalystKey && (
            <input
              type="password"
              value={analystKey}
              onChange={(e) => setAnalystKey(e.target.value)}
              placeholder="Enter X-Analyst-Key token..."
              aria-label="Analyst access token"
              className="h-8 w-full max-w-xs rounded-md border border-slate-300 bg-white px-3 text-xs text-slate-900"
            />
          )}
          {message && <AlertBanner tone="success" message={message} />}
          {error && <AlertBanner tone="error" message={error} />}

          {loading ? (
            <Skeleton className="h-64 w-full" />
          ) : items.length === 0 ? (
            <EmptyState
              icon={ClipboardCheck}
              title="Review queue is empty"
              description="URL-only and partial multimodal investigations automatically appear here for human triage."
            />
          ) : (
            <div className="space-y-3.5">
              {items.map((item) => (
                <div
                  key={item.analysis_id}
                  className="rounded-lg border border-slate-200 bg-white p-4"
                >
                  <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge className="border-slate-300 bg-slate-100 text-slate-700">
                          {item.decision}
                        </Badge>
                        <Badge className="border-slate-200 bg-white text-slate-600">
                          {analysisModeLabel(item.analysis_mode)}
                        </Badge>
                        <span className="font-mono text-[11px] text-slate-400">
                          {item.analysis_id}
                        </span>
                      </div>
                      <p className="break-all text-sm font-semibold text-slate-900">
                        {item.submitted_url}
                      </p>
                      <p className="text-[11px] tabular-nums text-slate-500">
                        {formatDateTime(item.created_at)} · URL{" "}
                        {formatScore(item.url_score)} · HTML{" "}
                        {formatScore(item.html_score)} · Visual{" "}
                        {formatScore(item.visual_score)}
                      </p>
                      <p className="text-xs text-slate-600">{item.rationale}</p>
                    </div>

                    <Link
                      href={`/analysis/${item.analysis_id}`}
                      className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md border border-slate-200 px-3 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Inspect <ExternalLink className="h-3.5 w-3.5" />
                    </Link>
                  </div>

                  <div className="mt-3.5 grid grid-cols-1 gap-3 border-t border-slate-100 pt-3 sm:grid-cols-4">
                    <div>
                      <label className="block text-[11px] font-medium text-slate-600">
                        Triage Status
                      </label>
                      <select
                        value={
                          statusDraft[item.analysis_id] || item.review_status
                        }
                        onChange={(e) =>
                          setStatusDraft((prev) => ({
                            ...prev,
                            [item.analysis_id]: e.target.value,
                          }))
                        }
                        className="mt-1 h-8 w-full rounded-md border border-slate-300 bg-white px-2.5 text-xs"
                      >
                        {REVIEW_STATUSES.map((s) => (
                          <option key={s} value={s}>
                            {s}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="sm:col-span-2">
                      <label className="block text-[11px] font-medium text-slate-600">
                        Analyst Notes
                      </label>
                      <input
                        type="text"
                        value={notesDraft[item.analysis_id] ?? ""}
                        onChange={(e) =>
                          setNotesDraft((prev) => ({
                            ...prev,
                            [item.analysis_id]: e.target.value,
                          }))
                        }
                        placeholder="Record verification findings..."
                        className="mt-1 h-8 w-full rounded-md border border-slate-300 bg-white px-3 text-xs"
                      />
                    </div>

                    <div className="flex items-end justify-end">
                      <Button
                        size="sm"
                        disabled={savingId === item.analysis_id}
                        onClick={() => handleSave(item.analysis_id)}
                      >
                        <Save className="h-3.5 w-3.5" />
                        {savingId === item.analysis_id ? "Saving..." : "Save"}
                      </Button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
