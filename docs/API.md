# API Reference (FastAPI Backend)

Base URL: `http://localhost:8000` (interactive Swagger docs available at `/docs`).

## System Endpoints
- `GET /health` — Process liveness check (`status`, `app_name`, `version`, `timestamp`).
- `GET /ready` — Readiness probe verifying database connectivity (`SELECT 1`) and loaded ML pipelines. Returns `503` if models or database are unavailable.

## Analysis & History
- `POST /api/v1/analyze` — `multipart/form-data` with required `url` field and optional `html_file` (`.html`/`.htm`/`.txt`, max 2 MB) and `screenshot_file` (`.png`/`.jpg`/`.jpeg`/`.webp`, max 10 MB). Returns `AnalysisResponse` (`201 Created`) and persists scan records.
- `GET /api/v1/overview` — Live application database counts (`total_analyses`, decision breakdown, mode breakdown, recent scans).
- `GET /api/v1/history` — Paginated scan history supporting `q`, `decision`, `analysis_mode`, `date_from`, `date_to`, `page`, `page_size`.
- `GET /api/v1/history/{analysis_id}` — Full scan detail including modality scores, fusion outputs, SHAP explanations, extracted indicators, review status, and report metadata.
- `GET /api/v1/history/{analysis_id}/screenshot` — Streams the stored uploaded screenshot image if present.

## Research Benchmarks & Models (Read-Only)
- `GET /api/v1/models` — Lists loaded baseline model versions, estimators, thresholds, and expected feature schemas.
- `GET /api/v1/models/{model_id}` — Single model provenance record.
- `GET /api/v1/metrics` — Frozen MMLLM test metrics (Phase 6/9), paired bootstrap & McNemar audit, and global SHAP importance.
- `GET /api/v1/robustness` — Frozen Phase 9 perturbations, modality ablations, shared misses, and domain overlap summary.
- `GET /api/v1/dataset-insights` — MMLLM/D1 split summaries, 88-feature schema, and audited HTML representation limits.

## Review Queue & PDF Reports
- `GET /api/v1/review-queue` — Lists `REVIEW_REQUIRED` analyses. Supports `?review_status=...` and `?export=csv|json`.
- `PATCH /api/v1/review-queue/{analysis_id}` — Updates human triage status (`pending`, `in_review`, `confirmed_suspicious`, `confirmed_benign`, `escalated`) and `reviewer_notes`. Does not alter ML predictions.
- `GET /api/v1/reports` — Lists generated PDF report records.
- `GET /api/v1/reports/{analysis_id}` — Generates (if needed) and downloads a structured PDF analysis report (`application/pdf`).
