"""
SQLAlchemy repository handling persistence and querying for analyses,
modality results, explanations, model versions, review records, and reports.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.inference.predictor import UnifiedPredictionResult
from backend.app.inference.registry import LoadedModelMetadata
from backend.app.models.entities import (
    Analysis,
    Explanation,
    ModalityResult,
    ModelVersion,
    Report,
    ReviewRecord,
)


class AnalysisRepository:
    """Data-access layer for phishing scan persistence and queries."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def sync_model_versions(self, metadata_map: Dict[str, LoadedModelMetadata]) -> None:
        """Upsert loaded model version metadata into model_versions table."""
        for meta in metadata_map.values():
            stmt = select(ModelVersion).where(
                ModelVersion.model_id == meta.model_id,
                ModelVersion.version == meta.model_version,
            )
            existing = self.session.execute(stmt).scalar_one_or_none()
            payload = {
                "model_format": meta.model_format,
                "estimator_type": meta.estimator_type,
                "preprocessing_version": meta.preprocessing_version,
                "operating_threshold": meta.operating_threshold,
                "expected_features": meta.expected_features,
                "feature_count": len(meta.expected_features),
                "is_primary": meta.is_primary,
                "loading_status": meta.loading_status,
                "error_message": meta.error_message,
                "benchmark_test_f1": meta.benchmark_test_f1,
            }
            if existing is None:
                self.session.add(
                    ModelVersion(
                        model_id=meta.model_id,
                        model_name=meta.model_name,
                        modality=meta.modality,
                        version=meta.model_version,
                        artifact_reference=meta.artifact_relative_path,
                        metadata_json=payload,
                        active_status=(meta.loading_status == "loaded"),
                    )
                )
            else:
                existing.model_name = meta.model_name
                existing.artifact_reference = meta.artifact_relative_path
                existing.metadata_json = payload
                existing.active_status = meta.loading_status == "loaded"
        self.session.commit()

    def list_model_versions(self) -> List[ModelVersion]:
        stmt = select(ModelVersion).order_by(ModelVersion.id.asc())
        return list(self.session.execute(stmt).scalars().all())

    def get_model_version(self, model_id: str) -> Optional[ModelVersion]:
        stmt = select(ModelVersion).where(ModelVersion.model_id == model_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def save_prediction(
        self,
        result: UnifiedPredictionResult,
        html_storage_ref: Optional[str] = None,
        screenshot_storage_ref: Optional[str] = None,
    ) -> Analysis:
        """Persist an analysis run, its modality results, explanations, and review record."""
        analysis = Analysis(
            id=result.analysis_id,
            submitted_url=result.submitted_url,
            analysis_mode=result.analysis_mode,
            model_version=result.model_version,
            policy_version=result.policy_version,
            status="completed",
            final_model_score=result.fusion_score,
            risk_score=result.risk_score,
            decision=result.decision,
            evidence_quality=result.evidence_quality,
            dominant_modality=result.dominant_modality,
            rationale=result.rationale,
            reason_codes_json=list(result.reason_codes),
            warnings_json=list(result.warnings),
            fusion_weights_json=dict(result.fusion_weights),
            fusion_contributions_json=dict(result.fusion_contributions),
            html_storage_ref=html_storage_ref,
            screenshot_storage_ref=screenshot_storage_ref,
        )
        self.session.add(analysis)

        for mod_key, mod_out in result.modalities.items():
            # Sanitize numeric features for JSON metadata (convert NaN to None)
            clean_indicators = {}
            for k, v in mod_out.features.items():
                if isinstance(v, float) and (v != v):
                    clean_indicators[k] = None
                else:
                    clean_indicators[k] = v

            self.session.add(
                ModalityResult(
                    analysis_id=result.analysis_id,
                    modality=mod_key,
                    available=mod_out.available,
                    score=mod_out.score,
                    threshold=mod_out.threshold,
                    branch_prediction=mod_out.branch_prediction,
                    model_id=mod_out.model_id,
                    explanation_available=mod_out.explanation_available,
                    explanation_note=mod_out.explanation_note,
                    prediction_metadata={
                        "image_metadata": mod_out.metadata,
                        "indicators": clean_indicators,
                    },
                )
            )

            for contrib in mod_out.explanations:
                self.session.add(
                    Explanation(
                        analysis_id=result.analysis_id,
                        modality=mod_key,
                        feature_name=contrib.feature_name,
                        feature_value=contrib.feature_value,
                        contribution=contrib.contribution,
                        direction=contrib.direction,
                        rank=contrib.rank,
                    )
                )

        if result.decision == "REVIEW_REQUIRED":
            self.session.add(
                ReviewRecord(
                    analysis_id=result.analysis_id,
                    review_status="pending",
                    reviewer_notes=None,
                )
            )

        self.session.commit()
        return self.get_analysis(result.analysis_id)  # type: ignore[return-value]

    def get_analysis(self, analysis_id: str) -> Optional[Analysis]:
        stmt = (
            select(Analysis)
            .where(Analysis.id == analysis_id)
            .options(
                selectinload(Analysis.modality_results),
                selectinload(Analysis.explanations),
                selectinload(Analysis.review_record),
                selectinload(Analysis.reports),
            )
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_analyses(
        self,
        q: Optional[str] = None,
        decision: Optional[str] = None,
        analysis_mode: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[Analysis], int]:
        stmt = select(Analysis).options(selectinload(Analysis.review_record))
        count_stmt = select(func.count()).select_from(Analysis)

        filters = []
        if q:
            pattern = f"%{q.strip()}%"
            filters.append(Analysis.submitted_url.ilike(pattern) | Analysis.id.ilike(pattern))
        if decision:
            filters.append(Analysis.decision == decision)
        if analysis_mode:
            filters.append(Analysis.analysis_mode == analysis_mode)
        if date_from:
            filters.append(Analysis.created_at >= date_from)
        if date_to:
            filters.append(Analysis.created_at <= date_to)

        for flt in filters:
            stmt = stmt.where(flt)
            count_stmt = count_stmt.where(flt)

        total = int(self.session.execute(count_stmt).scalar_one())
        offset = (page - 1) * page_size
        stmt = stmt.order_by(Analysis.created_at.desc()).offset(offset).limit(page_size)
        items = list(self.session.execute(stmt).scalars().all())
        return items, total

    def get_overview_stats(self) -> Dict[str, int]:
        rows = self.session.execute(
            select(Analysis.decision, Analysis.analysis_mode)
        ).all()
        counts = {
            "total_analyses": len(rows),
            "allow_count": 0,
            "warn_count": 0,
            "simulate_block_count": 0,
            "review_required_count": 0,
            "full_multimodal_count": 0,
            "url_only_count": 0,
            "partial_multimodal_count": 0,
        }
        for dec, mode in rows:
            if dec == "ALLOW":
                counts["allow_count"] += 1
            elif dec == "WARN":
                counts["warn_count"] += 1
            elif dec == "SIMULATE_BLOCK":
                counts["simulate_block_count"] += 1
            elif dec == "REVIEW_REQUIRED":
                counts["review_required_count"] += 1

            if mode == "full_multimodal":
                counts["full_multimodal_count"] += 1
            elif mode == "url_only":
                counts["url_only_count"] += 1
            elif mode == "partial_multimodal":
                counts["partial_multimodal_count"] += 1

        counts["phishing_flagged_count"] = counts["simulate_block_count"] + counts["warn_count"]
        counts["legitimate_allowed_count"] = counts["allow_count"]
        return counts

    def list_review_queue(
        self, review_status: Optional[str] = None
    ) -> List[Analysis]:
        stmt = (
            select(Analysis)
            .where(Analysis.decision == "REVIEW_REQUIRED")
            .options(
                selectinload(Analysis.modality_results),
                selectinload(Analysis.review_record),
            )
            .order_by(Analysis.created_at.desc())
        )
        items = list(self.session.execute(stmt).scalars().all())
        if review_status:
            items = [
                a
                for a in items
                if (a.review_record and a.review_record.review_status == review_status)
                or (not a.review_record and review_status == "pending")
            ]
        return items

    def update_review_record(
        self,
        analysis_id: str,
        review_status: str,
        reviewer_notes: Optional[str],
    ) -> Optional[ReviewRecord]:
        analysis = self.get_analysis(analysis_id)
        if analysis is None:
            return None

        now = datetime.now(timezone.utc)
        rec = analysis.review_record
        if rec is None:
            rec = ReviewRecord(
                analysis_id=analysis_id,
                review_status=review_status,
                reviewer_notes=reviewer_notes,
                reviewed_at=now,
                updated_at=now,
            )
            self.session.add(rec)
        else:
            rec.review_status = review_status
            rec.reviewer_notes = reviewer_notes
            rec.reviewed_at = now
            rec.updated_at = now

        self.session.commit()
        self.session.refresh(rec)
        return rec

    def add_report_record(self, analysis_id: str, file_reference: str) -> Report:
        report = Report(
            analysis_id=analysis_id,
            file_reference=file_reference,
            report_format="pdf",
        )
        self.session.add(report)
        self.session.commit()
        self.session.refresh(report)
        return report

    def list_reports(self, limit: int = 50) -> List[Report]:
        stmt = select(Report).order_by(Report.generated_at.desc()).limit(limit)
        return list(self.session.execute(stmt).scalars().all())
