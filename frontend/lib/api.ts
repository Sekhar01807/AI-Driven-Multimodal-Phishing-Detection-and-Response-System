import type {
  AnalysisListResponse,
  AnalysisResponse,
  BenchmarkMetricsResponse,
  DatasetInsightsResponse,
  HealthResponse,
  ModelVersionInfo,
  OverviewStatsResponse,
  ReadinessResponse,
  ReportMetadata,
  ReviewQueueItem,
  ReviewRecord,
  RobustnessResponse,
} from "@/types/api";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      cache: "no-store",
    });
  } catch {
    throw new ApiError(
      "Unable to reach FastAPI backend. Ensure the API server is running.",
      0
    );
  }

  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload?.detail) detail = payload.detail;
    } catch {
      // keep default message
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getReadiness: async (): Promise<ReadinessResponse> => {
    const url = `${API_BASE_URL}/ready`;
    try {
      const res = await fetch(url, { cache: "no-store" });
      return (await res.json()) as ReadinessResponse;
    } catch {
      return {
        ready: false,
        database_connected: false,
        database_error: "Backend unreachable",
        models_loaded: false,
        model_statuses: {},
        startup_errors: ["Unable to reach FastAPI backend."],
      };
    }
  },
  getOverview: () => requestJson<OverviewStatsResponse>("/api/v1/overview"),
  analyzeWebpage: async (params: {
    url: string;
    htmlFile?: File | null;
    screenshotFile?: File | null;
  }): Promise<AnalysisResponse> => {
    const formData = new FormData();
    formData.append("url", params.url);
    if (params.htmlFile) {
      formData.append("html_file", params.htmlFile);
    }
    if (params.screenshotFile) {
      formData.append("screenshot_file", params.screenshotFile);
    }
    return requestJson<AnalysisResponse>("/api/v1/analyze", {
      method: "POST",
      body: formData,
    });
  },
  getHistory: (params?: {
    q?: string;
    decision?: string;
    analysis_mode?: string;
    date_from?: string;
    date_to?: string;
    page?: number;
    page_size?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.q) qs.set("q", params.q);
    if (params?.decision) qs.set("decision", params.decision);
    if (params?.analysis_mode) qs.set("analysis_mode", params.analysis_mode);
    if (params?.date_from) qs.set("date_from", params.date_from);
    if (params?.date_to) qs.set("date_to", params.date_to);
    if (params?.page) qs.set("page", String(params.page));
    if (params?.page_size) qs.set("page_size", String(params.page_size));
    const query = qs.toString();
    return requestJson<AnalysisListResponse>(
      `/api/v1/history${query ? `?${query}` : ""}`
    );
  },
  getAnalysisDetail: (analysisId: string) =>
    requestJson<AnalysisResponse>(`/api/v1/history/${encodeURIComponent(analysisId)}`),
  getModels: () => requestJson<ModelVersionInfo[]>("/api/v1/models"),
  getMetrics: () => requestJson<BenchmarkMetricsResponse>("/api/v1/metrics"),
  getRobustness: () => requestJson<RobustnessResponse>("/api/v1/robustness"),
  getDatasetInsights: () =>
    requestJson<DatasetInsightsResponse>("/api/v1/dataset-insights"),
  getReviewQueue: (reviewStatus?: string) => {
    const qs = reviewStatus ? `?review_status=${encodeURIComponent(reviewStatus)}` : "";
    return requestJson<ReviewQueueItem[]>(`/api/v1/review-queue${qs}`);
  },
  updateReviewRecord: (
    analysisId: string,
    payload: { review_status: string; reviewer_notes?: string },
    analystKey?: string
  ) => {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (analystKey?.trim()) {
      headers["X-Analyst-Key"] = analystKey.trim();
    }
    return requestJson<ReviewRecord>(
      `/api/v1/review-queue/${encodeURIComponent(analysisId)}`,
      {
        method: "PATCH",
        headers,
        body: JSON.stringify(payload),
      }
    );
  },
  getReports: () => requestJson<ReportMetadata[]>("/api/v1/reports"),
  getReportDownloadUrl: (analysisId: string) =>
    `${API_BASE_URL}/api/v1/reports/${encodeURIComponent(analysisId)}`,
  getScreenshotUrl: (analysisId: string) =>
    `${API_BASE_URL}/api/v1/history/${encodeURIComponent(analysisId)}/screenshot`,
  getReviewExportUrl: (format: "csv" | "json") =>
    `${API_BASE_URL}/api/v1/review-queue?export=${format}`,
};
