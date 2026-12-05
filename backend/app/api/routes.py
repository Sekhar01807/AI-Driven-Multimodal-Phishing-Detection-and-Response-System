"""
FastAPI REST API routes for phishing analysis, history, review queue,
research benchmark metrics, dataset insights, robustness results, and PDF reports.
"""

from __future__ import annotations

import csv
import io
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.database.session import check_database_health
from backend.app.models.entities import ModelVersion
from backend.app.repositories.analysis_repo import AnalysisRepository
from backend.app.schemas.analysis import (
    AnalysisListResponse,
    AnalysisResponse,
    HealthResponse,
    OverviewStatsResponse,
    ReadinessResponse,
    ReportMetadataSchema,
    ReviewQueueItemSchema,
    ReviewRecordSchema,
    ReviewUpdateRequest,
)
from backend.app.schemas.research import (
    BenchmarkMetricsResponse,
    DatasetInsightsResponse,
    ModelVersionSchema,
    RobustnessResponse,
)
from backend.app.security.rate_limit import check_analyst_key, get_client_ip
from backend.app.security.uploads import resolve_controlled_artifact
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.report_generator import generate_analysis_pdf_report
from backend.app.services.research_data import ResearchDataService

root_router = APIRouter()
api_router = APIRouter()


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db_dep(request: Request):
    session_factory = request.app.state.session_factory
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def get_analysis_service(request: Request) -> AnalysisService:
    return request.app.state.analysis_service


def get_research_service(request: Request) -> ResearchDataService:
    return request.app.state.research_service


def enforce_analyze_rate_limit(request: Request) -> None:
    limiter = getattr(request.app.state, "analyze_limiter", None)
    if limiter is None:
        return
    allowed, retry_after = limiter.allow(get_client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded for webpage analysis. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )


def require_analyst_access(
    request: Request,
    settings: Settings = Depends(get_settings_dep),
) -> None:
    check_analyst_key(request, settings)


# ---------------------------------------------------------------------------
# Health & Readiness
# ---------------------------------------------------------------------------


@root_router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(settings: Settings = Depends(get_settings_dep)) -> HealthResponse:
    """Process liveness endpoint."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        timestamp=datetime.now(timezone.utc),
    )


@root_router.get("/ready", response_model=ReadinessResponse, tags=["System"])
def readiness_check(request: Request) -> JSONResponse:
    """Readiness probe verifying both database connectivity and model registry."""
    registry = request.app.state.registry
    engine = request.app.state.engine
    db_ok, db_err = check_database_health(engine)

    model_statuses = {
        meta.model_id: meta.loading_status
        for meta in registry.metadata.values()
    }
    ready = bool(db_ok and registry.is_ready)

    payload = ReadinessResponse(
        ready=ready,
        database_connected=db_ok,
        database_error="Database connection unavailable." if not db_ok and db_err else None,
        models_loaded=registry.is_ready,
        model_statuses=model_statuses,
        startup_errors=list(registry.startup_errors),
    )
    code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload.model_dump())


# ---------------------------------------------------------------------------
# Live Phishing Analysis
# ---------------------------------------------------------------------------


@api_router.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Analysis"],
    dependencies=[Depends(enforce_analyze_rate_limit)],
)
async def analyze_webpage(
    request: Request,
    url: str = Form(..., description="Submitted URL to analyze (not fetched automatically)."),
    html_file: Optional[UploadFile] = File(default=None),
    screenshot_file: Optional[UploadFile] = File(default=None),
    session: Session = Depends(get_db_dep),
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResponse:
    """
    Execute the saved ML models on a submitted URL and optional HTML/screenshot files.
    """
    if not request.app.state.registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference models are not ready.",
        )

    try:
        return await service.execute_analysis(
            session=session,
            url=url,
            html_file=html_file,
            screenshot_file=screenshot_file,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


# ---------------------------------------------------------------------------
# Overview & Scan History
# ---------------------------------------------------------------------------


@api_router.get("/overview", response_model=OverviewStatsResponse, tags=["Overview"])
def get_overview_stats(
    session: Session = Depends(get_db_dep),
    service: AnalysisService = Depends(get_analysis_service),
) -> OverviewStatsResponse:
    """Return live application scan statistics from PostgreSQL/SQLAlchemy."""
    repo = AnalysisRepository(session)
    counts = repo.get_overview_stats()
    recent, _ = repo.list_analyses(page=1, page_size=8)
    return OverviewStatsResponse(
        **counts,
        recent_analyses=[service.to_summary_item(a) for a in recent],
    )


@api_router.get("/history", response_model=AnalysisListResponse, tags=["History"])
def list_history(
    q: Optional[str] = Query(default=None, max_length=200),
    decision: Optional[str] = Query(default=None),
    analysis_mode: Optional[str] = Query(default=None),
    date_from: Optional[datetime] = Query(default=None),
    date_to: Optional[datetime] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_db_dep),
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisListResponse:
    repo = AnalysisRepository(session)
    items, total = repo.list_analyses(
        q=q,
        decision=decision,
        analysis_mode=analysis_mode,
        date_from=date_from,
        date_to=date_to,
        page=page,
        page_size=page_size,
    )
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return AnalysisListResponse(
        items=[service.to_summary_item(a) for a in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@api_router.get("/history/{analysis_id}", response_model=AnalysisResponse, tags=["History"])
def get_analysis_detail(
    analysis_id: str,
    session: Session = Depends(get_db_dep),
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResponse:
    repo = AnalysisRepository(session)
    analysis = repo.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    return service.to_analysis_response(analysis)


@api_router.get("/history/{analysis_id}/screenshot", tags=["History"])
def get_analysis_screenshot(
    analysis_id: str,
    session: Session = Depends(get_db_dep),
    settings: Settings = Depends(get_settings_dep),
) -> FileResponse:
    repo = AnalysisRepository(session)
    analysis = repo.get_analysis(analysis_id)
    if analysis is None or not analysis.screenshot_storage_ref:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screenshot not found.")

    path = resolve_controlled_artifact(settings.uploads_dir, analysis.screenshot_storage_ref)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screenshot file unavailable.")
    return FileResponse(path=str(path))


# ---------------------------------------------------------------------------
# Model Versions (Read-Only)
# ---------------------------------------------------------------------------


def _model_row_to_schema(row: ModelVersion) -> ModelVersionSchema:
    meta = row.metadata_json or {}
    return ModelVersionSchema(
        model_id=row.model_id,
        model_name=row.model_name,
        modality=row.modality,
        version=row.version,
        artifact_reference=row.artifact_reference,
        model_format=str(meta.get("model_format", "joblib")),
        estimator_type=str(meta.get("estimator_type", "unknown")),
        preprocessing_version=str(meta.get("preprocessing_version", "unknown")),
        operating_threshold=float(meta.get("operating_threshold", 0.5)),
        expected_features=list(meta.get("expected_features", [])),
        feature_count=int(meta.get("feature_count", 0)),
        is_primary=bool(meta.get("is_primary", False)),
        active_status=row.active_status,
        loading_status=str(meta.get("loading_status", "unknown")),
        benchmark_test_f1=meta.get("benchmark_test_f1"),
        created_at=row.created_at,
    )


@api_router.get("/models", response_model=List[ModelVersionSchema], tags=["Models"])
def list_models(session: Session = Depends(get_db_dep)) -> List[ModelVersionSchema]:
    repo = AnalysisRepository(session)
    return [_model_row_to_schema(m) for m in repo.list_model_versions()]


@api_router.get("/models/{model_id}", response_model=ModelVersionSchema, tags=["Models"])
def get_model_detail(model_id: str, session: Session = Depends(get_db_dep)) -> ModelVersionSchema:
    repo = AnalysisRepository(session)
    row = repo.get_model_version(model_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found.")
    return _model_row_to_schema(row)


# ---------------------------------------------------------------------------
# Frozen Research Benchmarks, Robustness & Dataset Insights
# ---------------------------------------------------------------------------


@api_router.get("/metrics", response_model=BenchmarkMetricsResponse, tags=["Research"])
def get_research_metrics(
    research: ResearchDataService = Depends(get_research_service),
) -> BenchmarkMetricsResponse:
    return BenchmarkMetricsResponse(**research.get_benchmark_metrics())


@api_router.get("/dataset-insights", response_model=DatasetInsightsResponse, tags=["Research"])
def get_dataset_insights(
    research: ResearchDataService = Depends(get_research_service),
) -> DatasetInsightsResponse:
    return DatasetInsightsResponse(**research.get_dataset_insights())


@api_router.get("/robustness", response_model=RobustnessResponse, tags=["Research"])
def get_robustness_results(
    research: ResearchDataService = Depends(get_research_service),
) -> RobustnessResponse:
    return RobustnessResponse(**research.get_robustness_results())


# ---------------------------------------------------------------------------
# Review Queue (REVIEW_REQUIRED Triage)
# ---------------------------------------------------------------------------


def _build_review_item(a: Any) -> ReviewQueueItemSchema:
    scores = {m.modality: m.score for m in a.modality_results if m.available}
    return ReviewQueueItemSchema(
        analysis_id=a.id,
        submitted_url=a.submitted_url,
        analysis_mode=a.analysis_mode,
        created_at=a.created_at,
        model_version=a.model_version,
        decision=a.decision,
        evidence_quality=a.evidence_quality,
        rationale=a.rationale,
        reason_codes=list(a.reason_codes_json or []),
        url_score=scores.get("url"),
        html_score=scores.get("html"),
        visual_score=scores.get("visual"),
        review_status=a.review_record.review_status if a.review_record else "pending",
        reviewer_notes=a.review_record.reviewer_notes if a.review_record else None,
        reviewed_at=a.review_record.reviewed_at if a.review_record else None,
    )


@api_router.get("/review-queue", tags=["Review Queue"])
def get_review_queue(
    review_status: Optional[str] = Query(default=None),
    export: Optional[str] = Query(default=None, pattern="^(json|csv)$"),
    session: Session = Depends(get_db_dep),
):
    repo = AnalysisRepository(session)
    items = [_build_review_item(a) for a in repo.list_review_queue(review_status=review_status)]

    if export == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "analysis_id",
                "submitted_url",
                "analysis_mode",
                "created_at",
                "decision",
                "evidence_quality",
                "url_score",
                "html_score",
                "visual_score",
                "review_status",
                "reviewer_notes",
                "reviewed_at",
            ]
        )
        for it in items:
            writer.writerow(
                [
                    it.analysis_id,
                    it.submitted_url,
                    it.analysis_mode,
                    it.created_at.isoformat(),
                    it.decision,
                    it.evidence_quality,
                    it.url_score,
                    it.html_score,
                    it.visual_score,
                    it.review_status,
                    it.reviewer_notes or "",
                    it.reviewed_at.isoformat() if it.reviewed_at else "",
                ]
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="review_queue.csv"'},
        )

    if export == "json":
        return JSONResponse(
            content=[it.model_dump(mode="json") for it in items],
            headers={"Content-Disposition": 'attachment; filename="review_queue.json"'},
        )

    return items


@api_router.patch(
    "/review-queue/{analysis_id}",
    response_model=ReviewRecordSchema,
    tags=["Review Queue"],
    dependencies=[Depends(require_analyst_access)],
)
def update_review_status(
    analysis_id: str,
    payload: ReviewUpdateRequest,
    session: Session = Depends(get_db_dep),
) -> ReviewRecordSchema:
    repo = AnalysisRepository(session)
    updated = repo.update_review_record(
        analysis_id=analysis_id,
        review_status=payload.review_status,
        reviewer_notes=payload.reviewer_notes,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    return ReviewRecordSchema(
        review_status=updated.review_status,
        reviewer_notes=updated.reviewer_notes,
        reviewed_at=updated.reviewed_at,
        updated_at=updated.updated_at,
    )


# ---------------------------------------------------------------------------
# PDF Reports
# ---------------------------------------------------------------------------


@api_router.get("/reports", response_model=List[ReportMetadataSchema], tags=["Reports"])
def list_generated_reports(
    session: Session = Depends(get_db_dep),
    settings: Settings = Depends(get_settings_dep),
) -> List[ReportMetadataSchema]:
    repo = AnalysisRepository(session)
    rows = repo.list_reports()
    return [
        ReportMetadataSchema(
            id=r.id,
            analysis_id=r.analysis_id,
            report_format=r.report_format,
            generated_at=r.generated_at,
            download_url=f"{settings.api_prefix}/reports/{r.analysis_id}",
        )
        for r in rows
    ]


@api_router.get("/reports/{analysis_id}", tags=["Reports"])
def download_analysis_report(
    analysis_id: str,
    session: Session = Depends(get_db_dep),
    settings: Settings = Depends(get_settings_dep),
) -> FileResponse:
    """Generate (if needed) and stream a downloadable PDF analysis report."""
    repo = AnalysisRepository(session)
    analysis = repo.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")

    # Reuse existing PDF if still on disk, else generate a fresh PDF
    pdf_path = None
    if analysis.reports:
        latest = sorted(analysis.reports, key=lambda r: r.generated_at, reverse=True)[0]
        candidate = (settings.generated_reports_dir / latest.file_reference).resolve()
        if settings.generated_reports_dir.resolve() in candidate.parents and candidate.is_file():
            pdf_path = candidate

    if pdf_path is None:
        filename = generate_analysis_pdf_report(analysis, settings.generated_reports_dir)
        repo.add_report_record(analysis_id=analysis.id, file_reference=filename)
        pdf_path = (settings.generated_reports_dir / filename).resolve()

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"phishing_analysis_{analysis.id}.pdf",
    )
