"""
SQLAlchemy ORM entities for analysis persistence, explainability, review triage,
model version provenance, and generated PDF reports.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Analysis(Base):
    """Persisted phishing scan record."""

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    submitted_url: Mapped[str] = mapped_column(Text, nullable=False)
    analysis_mode: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False, index=True
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    final_model_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    decision: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    evidence_quality: Mapped[str] = mapped_column(String(32), nullable=False)
    dominant_modality: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    reason_codes_json: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    warnings_json: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    fusion_weights_json: Mapped[Dict[str, float]] = mapped_column(JSON, nullable=False, default=dict)
    fusion_contributions_json: Mapped[Dict[str, Optional[float]]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    html_storage_ref: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    screenshot_storage_ref: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    modality_results: Mapped[List["ModalityResult"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )
    explanations: Mapped[List["Explanation"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )
    review_record: Mapped[Optional["ReviewRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", uselist=False
    )
    reports: Mapped[List["Report"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )


class ModalityResult(Base):
    """Per-modality prediction score and extracted indicator metadata."""

    __tablename__ = "modality_results"
    __table_args__ = (
        UniqueConstraint("analysis_id", "modality", name="uq_analysis_modality"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    available: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    branch_prediction: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    model_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    explanation_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    explanation_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prediction_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    analysis: Mapped["Analysis"] = relationship(back_populates="modality_results")


class Explanation(Base):
    """Persisted SHAP feature attribution entry for a modality prediction."""

    __tablename__ = "explanations"
    __table_args__ = (
        Index("ix_explanations_analysis_modality", "analysis_id", "modality"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_name: Mapped[str] = mapped_column(String(128), nullable=False)
    feature_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    contribution: Mapped[float] = mapped_column(Float, nullable=False)
    direction: Mapped[str] = mapped_column(String(32), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)

    analysis: Mapped["Analysis"] = relationship(back_populates="explanations")


class ModelVersion(Base):
    """Read-only registry record of loaded research baseline model versions."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_id", "version", name="uq_model_id_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_reference: Mapped[str] = mapped_column(String(255), nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    active_status: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class ReviewRecord(Base):
    """Human analyst triage metadata for REVIEW_REQUIRED analyses."""

    __tablename__ = "review_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    analysis: Mapped["Analysis"] = relationship(back_populates="review_record")


class Report(Base):
    """Metadata record for generated downloadable PDF reports."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    file_reference: Mapped[str] = mapped_column(String(255), nullable=False)
    report_format: Mapped[str] = mapped_column(String(16), nullable=False, default="pdf")
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    analysis: Mapped["Analysis"] = relationship(back_populates="reports")
