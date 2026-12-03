"""
Unified inference engine executing the existing research ML models,
feature extractors, weighted late fusion, SHAP explanations, and offline response policy.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from backend.app.inference.registry import ModelRegistry
from backend.app.inference.visual_features import extract_classical_visual_features
from src.fusion.models import compute_weighted_late_fusion
from src.html.feature_extractor import extract as extract_html_features
from src.risk_scoring.policy import PolicyOutcome
from src.url.feature_extractor import extract as extract_url_features

logger = logging.getLogger(__name__)

_ALLOWED_SCHEMES = {"http", "https"}
_HOST_PATTERN = re.compile(r"^[A-Za-z0-9.\-:\[\]]+$")


@dataclass
class FeatureContribution:
    """Single feature attribution item for a specific unimodal model."""

    feature_name: str
    feature_value: Optional[float]
    contribution: float
    direction: str  # "increases_phishing_score" | "decreases_phishing_score" | "neutral"
    rank: int


@dataclass
class ModalityInferenceOutput:
    """Output for a single modality branch (URL, HTML, or Visual)."""

    modality: str
    available: bool
    score: Optional[float] = None
    threshold: Optional[float] = None
    branch_prediction: Optional[int] = None
    model_id: Optional[str] = None
    features: Dict[str, Any] = field(default_factory=dict)
    explanations: List[FeatureContribution] = field(default_factory=list)
    explanation_available: bool = False
    explanation_note: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UnifiedPredictionResult:
    """Complete structured output from the unified phishing predictor."""

    analysis_id: str
    submitted_url: str
    analysis_mode: str  # "full_multimodal" | "url_only" | "partial_multimodal"
    model_version: str
    policy_version: str
    is_simulation: bool
    modalities: Dict[str, ModalityInferenceOutput]
    fusion_available: bool
    fusion_score: Optional[float]
    fusion_threshold: Optional[float]
    fusion_prediction: Optional[int]
    fusion_weights: Dict[str, float]
    fusion_contributions: Dict[str, Optional[float]]
    risk_score: Optional[float]
    decision: str
    evidence_quality: str
    reason_codes: List[str]
    rationale: str
    dominant_modality: Optional[str]
    warnings: List[str] = field(default_factory=list)


def validate_submitted_url(raw_url: str, max_length: int = 2048) -> str:
    """
    Validate submitted URL string without fetching remote resources.
    Rejects empty strings, control characters, oversized inputs, and unsafe schemes.
    """
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a string.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"URL exceeds maximum permitted length ({max_length} characters).")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("URL contains disallowed control characters.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("URL must not contain whitespace.")

    head = cleaned.split("/", 1)[0]
    if "://" not in cleaned and ":" in head:
        prefix, rest = head.split(":", 1)
        if not rest.isdigit():
            raise ValueError(
                f"Unsupported URL scheme '{prefix}'. Only http and https are permitted."
            )

    candidate = cleaned if "://" in cleaned else f"http://{cleaned}"
    parsed = urlparse(candidate)
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme '{scheme}'. Only http and https are permitted.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("URL must contain a valid hostname.")
    if not _HOST_PATTERN.match(parsed.hostname):
        raise ValueError("URL hostname contains invalid characters.")
    return cleaned


class UnifiedPhishingPredictor:
    """
    Executes the frozen multimodal phishing detection pipeline against new inputs.
    """

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def predict(
        self,
        url: str,
        html_content: Optional[str] = None,
        screenshot_bytes: Optional[bytes] = None,
        analysis_id: Optional[str] = None,
    ) -> UnifiedPredictionResult:
        """
        Run inference for a submitted URL and optional HTML / screenshot artifacts.
        Never fabricates scores or silently renormalizes weights on missing modalities.
        """
        if not self.registry.is_ready:
            raise RuntimeError("Model registry is not ready; required model artifacts failed to load.")

        settings = self.registry.settings
        cleaned_url = validate_submitted_url(url, max_length=settings.max_url_length)
        run_id = analysis_id or f"scan-{uuid.uuid4().hex[:12]}"

        has_html = html_content is not None and len(html_content.strip()) > 0
        has_visual = screenshot_bytes is not None and len(screenshot_bytes) > 0

        if has_html and has_visual:
            analysis_mode = "full_multimodal"
        elif not has_html and not has_visual:
            analysis_mode = "url_only"
        else:
            analysis_mode = "partial_multimodal"

        warnings: List[str] = [
            "Model scores are uncalibrated research indices (Phase 8 test ECE = 15.01%), not verified real-world phishing probabilities.",
            "Response decisions are offline simulations (SIMULATE_BLOCK never executes real network blocking).",
        ]

        # 1. URL branch (always required and executed)
        url_output = self._run_url_branch(cleaned_url, run_id)

        # 2. HTML branch (only if HTML provided)
        if has_html:
            html_output = self._run_html_branch(html_content, cleaned_url, run_id)
        else:
            html_output = ModalityInferenceOutput(
                modality="html",
                available=False,
                explanation_note="HTML artifact not submitted.",
            )

        # 3. Visual branch (only if screenshot provided)
        if has_visual:
            visual_output = self._run_visual_branch(screenshot_bytes, run_id)
        else:
            visual_output = ModalityInferenceOutput(
                modality="visual",
                available=False,
                explanation_note="Screenshot artifact not submitted.",
            )

        modalities = {
            "url": url_output,
            "html": html_output,
            "visual": visual_output,
        }

        weights = dict(settings.late_fusion_weights)
        policy_cfg = self.registry.policy_config
        assert policy_cfg is not None
        assert self.registry.risk_scorer is not None
        assert self.registry.response_policy is not None
        assert self.registry.late_fusion_explainer is not None

        # 4. Multimodal fusion & response policy
        if analysis_mode == "full_multimodal":
            assert url_output.score is not None
            assert html_output.score is not None
            assert visual_output.score is not None

            fused_arr = compute_weighted_late_fusion(
                p_url=np.array([url_output.score], dtype=float),
                p_html=np.array([html_output.score], dtype=float),
                p_vis=np.array([visual_output.score], dtype=float),
                weights=(weights["url"], weights["html"], weights["visual"]),
            )
            p_fused = float(fused_arr[0])

            contrib_df = self.registry.late_fusion_explainer.compute_modality_contributions(
                p_url=[url_output.score],
                p_html=[html_output.score],
                p_vis=[visual_output.score],
                sample_ids=[run_id],
            )
            c_url = float(contrib_df["c_url"].iloc[0])
            c_html = float(contrib_df["c_html"].iloc[0])
            c_vis = float(contrib_df["c_vis"].iloc[0])

            risk_record = self.registry.risk_scorer.compute_sample_risk(
                sample_id=run_id,
                p_fused=p_fused,
                p_url=url_output.score,
                p_html=html_output.score,
                p_vis=visual_output.score,
            )
            policy_decision = self.registry.response_policy.evaluate_record(risk_record)

            fusion_prediction = int(p_fused >= settings.late_fusion_threshold)

            return UnifiedPredictionResult(
                analysis_id=run_id,
                submitted_url=cleaned_url,
                analysis_mode=analysis_mode,
                model_version=settings.baseline_model_version,
                policy_version=policy_cfg.policy_version,
                is_simulation=policy_cfg.is_simulation,
                modalities=modalities,
                fusion_available=True,
                fusion_score=p_fused,
                fusion_threshold=settings.late_fusion_threshold,
                fusion_prediction=fusion_prediction,
                fusion_weights=weights,
                fusion_contributions={
                    "url": c_url,
                    "html": c_html,
                    "visual": c_vis,
                },
                risk_score=float(policy_decision.risk_score),
                decision=policy_decision.policy_outcome.value,
                evidence_quality=policy_decision.evidence_quality,
                reason_codes=list(policy_decision.reason_codes),
                rationale=policy_decision.rationale,
                dominant_modality=policy_decision.dominant_modality,
                warnings=warnings,
            )

        # URL-only or partial multimodal -> strictly REVIEW_REQUIRED, no fabricated fusion
        missing_mods = [m for m, out in modalities.items() if not out.available]
        if analysis_mode == "url_only":
            warnings.append(
                "Analysis executed in URL-only mode. HTML and Visual modalities were not supplied; "
                "full late fusion was not performed and the result is routed to REVIEW_REQUIRED."
            )
            rationale = (
                f"URL-only submission evaluated with URL XGBoost (score={url_output.score:.4f}, "
                f"branch_threshold={url_output.threshold:.2f}). Because no independently validated "
                f"URL-only response policy exists and HTML/Visual modalities are absent, decision is "
                f"set to REVIEW_REQUIRED."
            )
            reason_codes = ["MODE_URL_ONLY", "MISSING_HTML", "MISSING_VISUAL", "DECISION_REVIEW_REQUIRED"]
        else:
            missing_str = ", ".join(m.upper() for m in missing_mods)
            warnings.append(
                f"Partial multimodal submission (missing: {missing_str}). Fusion weights were NOT "
                f"renormalized and full multimodal thresholds were NOT applied; routed to REVIEW_REQUIRED."
            )
            rationale = (
                f"Partial multimodal input missing {missing_str}. Per repository safeguards, missing "
                f"modalities are never zero-filled or renormalized; routed to REVIEW_REQUIRED."
            )
            reason_codes = ["MODE_PARTIAL_MULTIMODAL"] + [
                f"MISSING_{m.upper()}" for m in missing_mods
            ] + ["DECISION_REVIEW_REQUIRED"]

        return UnifiedPredictionResult(
            analysis_id=run_id,
            submitted_url=cleaned_url,
            analysis_mode=analysis_mode,
            model_version=settings.baseline_model_version,
            policy_version=policy_cfg.policy_version,
            is_simulation=policy_cfg.is_simulation,
            modalities=modalities,
            fusion_available=False,
            fusion_score=None,
            fusion_threshold=None,
            fusion_prediction=None,
            fusion_weights=weights,
            fusion_contributions={"url": None, "html": None, "visual": None},
            risk_score=None,
            decision=PolicyOutcome.REVIEW_REQUIRED.value,
            evidence_quality="MISSING_MODALITY",
            reason_codes=reason_codes,
            rationale=rationale,
            dominant_modality=None,
            warnings=warnings,
        )

    def _run_url_branch(self, url: str, run_id: str) -> ModalityInferenceOutput:
        meta = self.registry.metadata["url"]
        pipeline = self.registry.pipelines["url"]
        raw_features = extract_url_features(url)
        df = pd.DataFrame([raw_features])[meta.expected_features]
        prob = float(pipeline.predict_proba(df)[:, 1][0])
        pred = int(prob >= meta.operating_threshold)

        contribs, exp_avail, exp_note = self._compute_shap("url", df, raw_features, run_id)
        return ModalityInferenceOutput(
            modality="url",
            available=True,
            score=prob,
            threshold=meta.operating_threshold,
            branch_prediction=pred,
            model_id=meta.model_id,
            features=raw_features,
            explanations=contribs,
            explanation_available=exp_avail,
            explanation_note=exp_note,
        )

    def _run_html_branch(self, html_content: str, base_url: str, run_id: str) -> ModalityInferenceOutput:
        meta = self.registry.metadata["html"]
        pipeline = self.registry.pipelines["html"]
        raw_features = extract_html_features(
            html_content,
            base_url=base_url,
            max_bytes=self.registry.settings.max_html_upload_bytes,
        )
        df = pd.DataFrame([raw_features])[meta.expected_features]
        prob = float(pipeline.predict_proba(df)[:, 1][0])
        pred = int(prob >= meta.operating_threshold)

        contribs, exp_avail, exp_note = self._compute_shap("html", df, raw_features, run_id)
        return ModalityInferenceOutput(
            modality="html",
            available=True,
            score=prob,
            threshold=meta.operating_threshold,
            branch_prediction=pred,
            model_id=meta.model_id,
            features=raw_features,
            explanations=contribs,
            explanation_available=exp_avail,
            explanation_note=exp_note,
        )

    def _run_visual_branch(self, screenshot_bytes: bytes, run_id: str) -> ModalityInferenceOutput:
        meta = self.registry.metadata["visual"]
        pipeline = self.registry.pipelines["visual"]
        raw_features, img_meta = extract_classical_visual_features(screenshot_bytes)
        df = pd.DataFrame([raw_features])[meta.expected_features]
        prob = float(pipeline.predict_proba(df)[:, 1][0])
        pred = int(prob >= meta.operating_threshold)

        contribs, exp_avail, exp_note = self._compute_shap("visual", df, raw_features, run_id)
        return ModalityInferenceOutput(
            modality="visual",
            available=True,
            score=prob,
            threshold=meta.operating_threshold,
            branch_prediction=pred,
            model_id=meta.model_id,
            features=raw_features,
            explanations=contribs,
            explanation_available=exp_avail,
            explanation_note=exp_note,
            metadata=img_meta,
        )

    def _compute_shap(
        self,
        modality: str,
        df: pd.DataFrame,
        raw_features: Dict[str, Any],
        run_id: str,
    ) -> tuple[List[FeatureContribution], bool, Optional[str]]:
        explainer = self.registry.explainers.get(modality)
        if explainer is None:
            return (
                [],
                False,
                self.registry.explainer_errors.get(modality, "SHAP explainer not initialized."),
            )

        try:
            shap_res = explainer.explain(df, sample_ids=[run_id])
            row_vals = shap_res.shap_values[0]
            top_k = self.registry.settings.shap_top_k

            indexed = sorted(
                zip(shap_res.feature_names, row_vals),
                key=lambda item: abs(float(item[1])),
                reverse=True,
            )[:top_k]

            contribs: List[FeatureContribution] = []
            for idx, (fname, val) in enumerate(indexed, start=1):
                c_val = float(val)
                f_val = raw_features.get(fname)
                numeric_fval: Optional[float]
                if f_val is None or (isinstance(f_val, float) and np.isnan(f_val)):
                    numeric_fval = None
                else:
                    numeric_fval = float(f_val)

                if c_val > 1e-9:
                    direction = "increases_phishing_score"
                elif c_val < -1e-9:
                    direction = "decreases_phishing_score"
                else:
                    direction = "neutral"

                contribs.append(
                    FeatureContribution(
                        feature_name=fname,
                        feature_value=numeric_fval,
                        contribution=c_val,
                        direction=direction,
                        rank=idx,
                    )
                )

            note = (
                f"Probability-space TreeSHAP attributions (reconstruction error "
                f"{shap_res.max_reconstruction_error:.2e}; base value {float(shap_res.base_values[0]):.4f})."
            )
            return contribs, True, note
        except Exception as exc:
            logger.warning("SHAP computation failed for %s: %s", modality, exc)
            return [], False, f"SHAP computation error: {exc}"
