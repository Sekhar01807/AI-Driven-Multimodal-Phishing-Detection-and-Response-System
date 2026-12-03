"""
Typed Pydantic schemas for health, phishing analysis, history, review queue, and reports.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    timestamp: datetime


class ReadinessResponse(BaseModel):
    ready: bool
    database_connected: bool
    database_error: Optional[str] = None
    models_loaded: bool
    model_statuses: Dict[str, str]
    startup_errors: List[str] = Field(default_factory=list)


class FeatureContributionSchema(BaseModel):
    feature_name: str
    feature_value: Optional[float] = None
    contribution: float
    direction: str
    rank: int


class ModalityOutputSchema(BaseModel):
    available: bool
    score: Optional[float] = None
    threshold: Optional[float] = None
    branch_prediction: Optional[int] = None
    model_id: Optional[str] = None
    explanation_available: bool = False
    explanation_note: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    indicators: Dict[str, Any] = Field(default_factory=dict)


class FusionOutputSchema(BaseModel):
    available: bool
    model_score: Optional[float] = None
    threshold: Optional[float] = None
    prediction: Optional[int] = None
    risk_score: Optional[float] = None
    weights: Dict[str, float]
    contributions: Dict[str, Optional[float]] = Field(default_factory=dict)


class ReviewRecordSchema(BaseModel):
    review_status: str
    reviewer_notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    updated_at: datetime


class ReportMetadataSchema(BaseModel):
    id: int
    analysis_id: str
    report_format: str
    generated_at: datetime
    download_url: str


class AnalysisResponse(BaseModel):
    analysis_id: str
    submitted_url: str
    created_at: datetime
    model_version: str
    policy_version: str
    is_simulation: bool = True
    analysis_mode: str
    status: str = "completed"
    modalities: Dict[str, ModalityOutputSchema]
    fusion: FusionOutputSchema
    decision: str
    evidence_quality: str
    dominant_modality: Optional[str] = None
    reason_codes: List[str] = Field(default_factory=list)
    rationale: str
    explanations: Dict[str, List[FeatureContributionSchema]]
    warnings: List[str] = Field(default_factory=list)
    has_screenshot: bool = False
    has_html: bool = False
    screenshot_url: Optional[str] = None
    review: Optional[ReviewRecordSchema] = None
    reports: List[ReportMetadataSchema] = Field(default_factory=list)


class AnalysisSummaryItem(BaseModel):
    analysis_id: str
    submitted_url: str
    analysis_mode: str
    created_at: datetime
    model_version: str
    final_model_score: Optional[float] = None
    risk_score: Optional[float] = None
    decision: str
    evidence_quality: str
    dominant_modality: Optional[str] = None
    review_status: Optional[str] = None


class AnalysisListResponse(BaseModel):
    items: List[AnalysisSummaryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class ReviewUpdateRequest(BaseModel):
    review_status: Literal[
        "pending",
        "in_review",
        "confirmed_suspicious",
        "confirmed_benign",
        "escalated",
    ]
    reviewer_notes: Optional[str] = Field(default=None, max_length=4000)


class ReviewQueueItemSchema(BaseModel):
    analysis_id: str
    submitted_url: str
    analysis_mode: str
    created_at: datetime
    model_version: str
    decision: str
    evidence_quality: str
    rationale: str
    reason_codes: List[str]
    url_score: Optional[float] = None
    html_score: Optional[float] = None
    visual_score: Optional[float] = None
    review_status: str
    reviewer_notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None


class OverviewStatsResponse(BaseModel):
    source_label: str = "Live Application Database"
    total_analyses: int
    phishing_flagged_count: int
    legitimate_allowed_count: int
    warn_count: int
    review_required_count: int
    simulate_block_count: int
    allow_count: int
    full_multimodal_count: int
    url_only_count: int
    partial_multimodal_count: int
    recent_analyses: List[AnalysisSummaryItem]
