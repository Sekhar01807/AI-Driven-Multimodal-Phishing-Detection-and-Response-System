"""
Application orchestration service linking upload security, unified ML inference,
database persistence, and schema mapping.
"""

from __future__ import annotations

from typing import Optional

from fastapi import UploadFile
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.inference.predictor import UnifiedPhishingPredictor
from backend.app.models.entities import Analysis
from backend.app.repositories.analysis_repo import AnalysisRepository
from backend.app.schemas.analysis import (
    AnalysisResponse,
    AnalysisSummaryItem,
    FeatureContributionSchema,
    FusionOutputSchema,
    ModalityOutputSchema,
    ReportMetadataSchema,
    ReviewRecordSchema,
)
from backend.app.security.uploads import (
    read_and_validate_html_upload,
    read_and_validate_image_upload,
    save_controlled_artifact,
)


class AnalysisService:
    """Coordinates live phishing analysis execution and persistence."""

    def __init__(self, settings: Settings, predictor: UnifiedPhishingPredictor) -> None:
        self.settings = settings
        self.predictor = predictor

    async def execute_analysis(
        self,
        session: Session,
        url: str,
        html_file: Optional[UploadFile] = None,
        screenshot_file: Optional[UploadFile] = None,
    ) -> AnalysisResponse:
        html_text: Optional[str] = None
        html_bytes: Optional[bytes] = None
        screenshot_bytes: Optional[bytes] = None
        screenshot_ext: Optional[str] = None

        if html_file is not None and (html_file.filename or "").strip():
            html_text, html_bytes = await read_and_validate_html_upload(
                html_file, max_bytes=self.settings.max_html_upload_bytes
            )

        if screenshot_file is not None and (screenshot_file.filename or "").strip():
            screenshot_bytes, screenshot_ext = await read_and_validate_image_upload(
                screenshot_file, max_bytes=self.settings.max_image_upload_bytes
            )

        result = self.predictor.predict(
            url=url,
            html_content=html_text,
            screenshot_bytes=screenshot_bytes,
        )

        html_ref: Optional[str] = None
        screenshot_ref: Optional[str] = None
        if html_bytes is not None:
            html_ref = save_controlled_artifact(
                self.settings.uploads_dir,
                result.analysis_id,
                "html",
                html_bytes,
                ".html",
            )
        if screenshot_bytes is not None and screenshot_ext is not None:
            screenshot_ref = save_controlled_artifact(
                self.settings.uploads_dir,
                result.analysis_id,
                "screenshot",
                screenshot_bytes,
                screenshot_ext,
            )

        repo = AnalysisRepository(session)
        saved = repo.save_prediction(
            result=result,
            html_storage_ref=html_ref,
            screenshot_storage_ref=screenshot_ref,
        )
        return self.to_analysis_response(saved)

    def to_analysis_response(self, analysis: Analysis) -> AnalysisResponse:
        modalities_map: dict[str, ModalityOutputSchema] = {}
        explanations_map: dict[str, list[FeatureContributionSchema]] = {
            "url": [],
            "html": [],
            "visual": [],
        }

        for mod_res in analysis.modality_results:
            meta_dict = mod_res.prediction_metadata or {}
            modalities_map[mod_res.modality] = ModalityOutputSchema(
                available=mod_res.available,
                score=mod_res.score,
                threshold=mod_res.threshold,
                branch_prediction=mod_res.branch_prediction,
                model_id=mod_res.model_id,
                explanation_available=mod_res.explanation_available,
                explanation_note=mod_res.explanation_note,
                metadata=meta_dict.get("image_metadata", {}),
                indicators=meta_dict.get("indicators", {}),
            )

        for mod in ("url", "html", "visual"):
            if mod not in modalities_map:
                modalities_map[mod] = ModalityOutputSchema(available=False)

        for exp in sorted(analysis.explanations, key=lambda x: (x.modality, x.rank)):
            explanations_map.setdefault(exp.modality, []).append(
                FeatureContributionSchema(
                    feature_name=exp.feature_name,
                    feature_value=exp.feature_value,
                    contribution=exp.contribution,
                    direction=exp.direction,
                    rank=exp.rank,
                )
            )

        fusion_available = analysis.analysis_mode == "full_multimodal" and analysis.final_model_score is not None
        fusion_pred: Optional[int] = None
        fusion_thresh: Optional[float] = None
        if fusion_available and analysis.final_model_score is not None:
            fusion_thresh = self.settings.late_fusion_threshold
            fusion_pred = int(analysis.final_model_score >= fusion_thresh)

        review_schema: Optional[ReviewRecordSchema] = None
        if analysis.review_record is not None:
            review_schema = ReviewRecordSchema(
                review_status=analysis.review_record.review_status,
                reviewer_notes=analysis.review_record.reviewer_notes,
                reviewed_at=analysis.review_record.reviewed_at,
                updated_at=analysis.review_record.updated_at,
            )

        report_items = [
            ReportMetadataSchema(
                id=r.id,
                analysis_id=r.analysis_id,
                report_format=r.report_format,
                generated_at=r.generated_at,
                download_url=f"{self.settings.api_prefix}/reports/{analysis.id}",
            )
            for r in sorted(analysis.reports, key=lambda x: x.generated_at, reverse=True)
        ]

        screenshot_url = (
            f"{self.settings.api_prefix}/history/{analysis.id}/screenshot"
            if analysis.screenshot_storage_ref
            else None
        )

        return AnalysisResponse(
            analysis_id=analysis.id,
            submitted_url=analysis.submitted_url,
            created_at=analysis.created_at,
            model_version=analysis.model_version,
            policy_version=analysis.policy_version,
            is_simulation=True,
            analysis_mode=analysis.analysis_mode,
            status=analysis.status,
            modalities=modalities_map,
            fusion=FusionOutputSchema(
                available=fusion_available,
                model_score=analysis.final_model_score,
                threshold=fusion_thresh,
                prediction=fusion_pred,
                risk_score=analysis.risk_score,
                weights=dict(analysis.fusion_weights_json or self.settings.late_fusion_weights),
                contributions=dict(analysis.fusion_contributions_json or {}),
            ),
            decision=analysis.decision,
            evidence_quality=analysis.evidence_quality,
            dominant_modality=analysis.dominant_modality,
            reason_codes=list(analysis.reason_codes_json or []),
            rationale=analysis.rationale,
            explanations=explanations_map,
            warnings=list(analysis.warnings_json or []),
            has_screenshot=bool(analysis.screenshot_storage_ref),
            has_html=bool(analysis.html_storage_ref),
            screenshot_url=screenshot_url,
            review=review_schema,
            reports=report_items,
        )

    @staticmethod
    def to_summary_item(analysis: Analysis) -> AnalysisSummaryItem:
        return AnalysisSummaryItem(
            analysis_id=analysis.id,
            submitted_url=analysis.submitted_url,
            analysis_mode=analysis.analysis_mode,
            created_at=analysis.created_at,
            model_version=analysis.model_version,
            final_model_score=analysis.final_model_score,
            risk_score=analysis.risk_score,
            decision=analysis.decision,
            evidence_quality=analysis.evidence_quality,
            dominant_modality=analysis.dominant_modality,
            review_status=analysis.review_record.review_status if analysis.review_record else None,
        )
