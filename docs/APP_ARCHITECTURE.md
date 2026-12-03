# Full-Stack Application Architecture

## Overview

The application layer extends the frozen ML research framework (`src/`, `models/`, `data/`, `experiments/`, `reports/`) with a decoupled three-tier web architecture:

```
┌───────────────────────────┐
│   Next.js App Router UI   │  (frontend/, port 3000)
│   TypeScript + Tailwind   │  Recharts, TanStack Table, Lucide
└─────────────┬─────────────┘
              │ HTTP / JSON / Multipart FormData
              ▼
┌───────────────────────────┐
│      FastAPI Backend      │  (backend/app/, port 8000)
│  UnifiedPhishingPredictor │──► Frozen .joblib Pipelines (models/)
│  ReportLab PDF Generator  │──► Existing Extractors & Policy (src/)
└─────────────┬─────────────┘
              │ SQLAlchemy 2.0 + Alembic
              ▼
┌───────────────────────────┐
│        PostgreSQL         │  analyses, modality_results, explanations,
│  (SQLite fallback in dev) │  model_versions, review_records, reports
└───────────────────────────┘
```

## Key Architectural Principles

1. **Strict Research Preservation:** `src/`, `models/`, `data/`, and baseline `reports/*.json|md` are consumed read-only. No models are retrained or reweighted.
2. **Startup Model Registry (`backend/app/inference/registry.py`):** Loads all `.joblib` scikit-learn pipelines, `policy_configuration.json`, and TreeSHAP explainers once at application startup.
3. **Explicit Analysis Modes:** `full_multimodal`, `url_only`, and `partial_multimodal` are tracked explicitly. Incomplete submissions route to `REVIEW_REQUIRED` without zero-filling or weight renormalization.
4. **Controlled Artifact Storage:** Uploaded HTML and screenshots are validated by size/signature and written under opaque UUID references in `backend/storage/uploads/` rather than storing binary blobs in PostgreSQL.
