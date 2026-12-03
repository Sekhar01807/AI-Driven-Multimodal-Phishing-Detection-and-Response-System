"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ClipboardCheck, Download, ExternalLink, Save } from "lucide-react";
import { apiClient } from "@/lib/api";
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
        setError(err instanceof Error ? err.message : "Failed to load review queue.");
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
      await apiClient.updateReviewRecord(analysisId, {
        review_status: statusDraft[analysisId] || "in_review",
        reviewer_notes: notesDraft[analysisId] || "",
      });
      setMessage(`Saved human review metadata for ${analysisId}.`);
      load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save review.");
    } finally {
      setSavingId(null);
    }
  }

  return (
    <div className="space-y-6">
      <AlertBanner
        tone="info"
        title="Human Analyst Triage Queue (REVIEW_REQUIRED)"
        message="URL-only and partial multimodal submissions are quarantined here for analyst review. Saving review notes records human triage metadata only and never alters the underlying ML model prediction or label."
      />

      <Card>
        <CardHeader
          title="Pending & Triaged REVIEW_REQUIRED Scans"
          description="Inspect incomplete evidence, record analyst findings, or export queue logs"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={filterStatus}
                onChange={(e) => setFilterStatus(e.target.value)}
                aria-label="Filter review status"
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="">All Review Statuses</option>
                {REVIEW_STATUSES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <a
                href={apiClient.getReviewExportUrl("csv")}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> Export CSV
              </a>
              <a
                href={apiClient.getReviewExportUrl("json")}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> Export JSON
              </a>
            </div>
          }
        />
        <CardContent className="space-y-4">
          {message && <AlertBanner tone="success" message={message} />}
          {error && <AlertBanner tone="error" message={error} />}

          {loading ? (
            <Skeleton className="h-64 w-full" />
          ) : items.length === 0 ? (
            <EmptyState
              icon={ClipboardCheck}
              title="Review queue is empty"
              description="Analyses marked REVIEW_REQUIRED (such as URL-only or partial multimodal submissions) appear here automatically."
            />
          ) : (
            <div className="space-y-4">
              {items.map((item) => (
                <div
                  key={item.analysis_id}
                  className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs"
                >
                  <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge className="border-indigo-200 bg-indigo-50 text-indigo-800">
                          {item.decision}
                        </Badge>
                        <Badge className="border-slate-200 bg-slate-50 text-slate-700">
                          {analysisModeLabel(item.analysis_mode)}
                        </Badge>
                        <span className="font-mono text-[11px] text-slate-400">
                          {item.analysis_id}
                        </span>
                      </div>
                      <p className="break-all text-sm font-semibold text-slate-900">
                        {item.submitted_url}
                      </p>
                      <p className="text-xs text-slate-500">
                        Submitted {formatDateTime(item.created_at)} • URL:{" "}
                        {formatScore(item.url_score)} | HTML:{" "}
                        {formatScore(item.html_score)} | Visual:{" "}
                        {formatScore(item.visual_score)}
                      </p>
                      <p className="text-xs text-slate-600">{item.rationale}</p>
                    </div>

                    <Link
                      href={`/analysis/${item.analysis_id}`}
                      className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Inspect Evidence <ExternalLink className="h-3.5 w-3.5" />
                    </Link>
                  </div>

                  <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-100 pt-3 sm:grid-cols-4">
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600">
                        Review Status
                      </label>
                      <select
                        value={statusDraft[item.analysis_id] || item.review_status}
                        onChange={(e) =>
                          setStatusDraft((prev) => ({
                            ...prev,
                            [item.analysis_id]: e.target.value,
                          }))
                        }
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      >
                        {REVIEW_STATUSES.map((s) => (
                          <option key={s} value={s}>
                            {s}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="sm:col-span-2">
                      <label className="block text-[11px] font-semibold text-slate-600">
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
                        placeholder="Add verification notes..."
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
                      />
                    </div>

                    <div className="flex items-end justify-end">
                      <Button
                        size="sm"
                        disabled={savingId === item.analysis_id}
                        onClick={() => handleSave(item.analysis_id)}
                      >
                        <Save className="h-3.5 w-3.5" />
                        {savingId === item.analysis_id ? "Saving..." : "Save Triage"}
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
