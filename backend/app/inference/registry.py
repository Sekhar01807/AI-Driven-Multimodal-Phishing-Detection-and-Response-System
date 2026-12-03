"""
Managed model & explainer registry for the unified inference engine.
Loads frozen research model pipelines once at startup and verifies artifact integrity.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.app.core.config import Settings
from src.explainability.late_fusion_explainer import LateFusionExplainer
from src.explainability.shap_explainer import PipelineShapExplainer
from src.risk_scoring.policy import PolicyConfiguration, ResponsePolicy
from src.risk_scoring.scorer import RiskScorer
from src.url.models import get_url_feature_columns

logger = logging.getLogger(__name__)


@dataclass
class LoadedModelMetadata:
    """Provenance and schema metadata for a loaded model artifact."""

    model_id: str
    model_name: str
    modality: str
    model_version: str
    artifact_relative_path: str
    model_format: str
    estimator_type: str
    preprocessing_version: str
    expected_features: List[str]
    operating_threshold: float
    is_primary: bool
    loading_status: str  # "loaded" | "failed"
    error_message: Optional[str] = None
    benchmark_test_f1: Optional[float] = None


@dataclass
class ModelRegistry:
    """Thread-safe container holding loaded baseline models, explainers, and policy."""

    settings: Settings
    pipelines: Dict[str, Pipeline] = field(default_factory=dict)
    metadata: Dict[str, LoadedModelMetadata] = field(default_factory=dict)
    explainers: Dict[str, PipelineShapExplainer] = field(default_factory=dict)
    explainer_errors: Dict[str, str] = field(default_factory=dict)
    late_fusion_explainer: Optional[LateFusionExplainer] = None
    risk_scorer: Optional[RiskScorer] = None
    response_policy: Optional[ResponsePolicy] = None
    policy_config: Optional[PolicyConfiguration] = None
    is_ready: bool = False
    startup_errors: List[str] = field(default_factory=list)

    @classmethod
    def load(cls, settings: Settings) -> "ModelRegistry":
        """Load all configured frozen model artifacts, explainers, and policy rules."""
        registry = cls(settings=settings)

        specs = [
            {
                "model_id": "url_xgboost_mmllm",
                "key": "url",
                "model_name": "URL XGBoost (MMLLM)",
                "modality": "url",
                "path": settings.url_model_path,
                "rel_path": "models/url/mmllm_xgboost.joblib",
                "threshold": settings.url_threshold,
                "is_primary": True,
                "benchmark_test_f1": 0.6585,
            },
            {
                "model_id": "html_rf_mmllm",
                "key": "html",
                "model_name": "HTML Random Forest (MMLLM)",
                "modality": "html",
                "path": settings.html_model_path,
                "rel_path": "models/html/mmllm_random_forest.joblib",
                "threshold": settings.html_threshold,
                "is_primary": True,
                "benchmark_test_f1": 0.3478,
            },
            {
                "model_id": "visual_rf_mmllm",
                "key": "visual",
                "model_name": "Visual Random Forest (MMLLM)",
                "modality": "visual",
                "path": settings.visual_model_path,
                "rel_path": "models/vision/mmllm_random_forest.joblib",
                "threshold": settings.visual_threshold,
                "is_primary": True,
                "benchmark_test_f1": 0.2703,
            },
            {
                "model_id": "early_fusion_rf_mmllm",
                "key": "early_fusion",
                "model_name": "Early Fusion Random Forest (MMLLM)",
                "modality": "early_fusion",
                "path": settings.early_fusion_model_path,
                "rel_path": "models/fusion/early_fusion_random_forest.joblib",
                "threshold": 0.46,
                "is_primary": False,
                "benchmark_test_f1": 0.5867,
            },
        ]

        for spec in specs:
            key = spec["key"]
            path: Path = spec["path"]
            try:
                if not path.is_file():
                    raise FileNotFoundError(f"Artifact missing: {spec['rel_path']}")

                pipeline = joblib.load(path)
                if not isinstance(pipeline, Pipeline):
                    raise TypeError(f"Expected sklearn Pipeline, got {type(pipeline).__name__}")

                if "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
                    raise ValueError("Pipeline missing 'preprocessor' or 'classifier' step.")

                expected_features = [str(c) for c in getattr(pipeline, "feature_names_in_", [])]
                if not expected_features:
                    raise ValueError("Pipeline missing feature_names_in_ metadata.")

                clf_name = type(pipeline.named_steps["classifier"]).__name__
                prep_name = type(pipeline.named_steps["preprocessor"]).__name__

                registry.pipelines[key] = pipeline
                registry.metadata[key] = LoadedModelMetadata(
                    model_id=spec["model_id"],
                    model_name=spec["model_name"],
                    modality=spec["modality"],
                    model_version=settings.baseline_model_version,
                    artifact_relative_path=spec["rel_path"],
                    model_format="joblib (sklearn.pipeline.Pipeline)",
                    estimator_type=clf_name,
                    preprocessing_version=f"{prep_name}(SimpleImputer[median]+StandardScaler)",
                    expected_features=expected_features,
                    operating_threshold=float(spec["threshold"]),
                    is_primary=bool(spec["is_primary"]),
                    loading_status="loaded",
                    benchmark_test_f1=spec["benchmark_test_f1"],
                )
                logger.info("Loaded model '%s' (%s, %d features)", key, clf_name, len(expected_features))
            except Exception as exc:
                err_msg = f"Failed to load {spec['model_id']}: {exc}"
                logger.error(err_msg)
                registry.startup_errors.append(err_msg)
                registry.metadata[key] = LoadedModelMetadata(
                    model_id=spec["model_id"],
                    model_name=spec["model_name"],
                    modality=spec["modality"],
                    model_version=settings.baseline_model_version,
                    artifact_relative_path=spec["rel_path"],
                    model_format="joblib",
                    estimator_type="unknown",
                    preprocessing_version="unknown",
                    expected_features=[],
                    operating_threshold=float(spec["threshold"]),
                    is_primary=bool(spec["is_primary"]),
                    loading_status="failed",
                    error_message=str(exc),
                    benchmark_test_f1=spec["benchmark_test_f1"],
                )

        # Load frozen policy configuration
        try:
            if settings.policy_config_path.is_file():
                registry.policy_config = PolicyConfiguration.load_json(settings.policy_config_path)
            else:
                raise FileNotFoundError(f"Policy configuration missing: {settings.policy_config_path.name}")
            registry.risk_scorer = RiskScorer(weights=dict(settings.late_fusion_weights))
            registry.response_policy = ResponsePolicy(registry.policy_config)
            registry.late_fusion_explainer = LateFusionExplainer(
                weights=dict(settings.late_fusion_weights),
                threshold=settings.late_fusion_threshold,
            )
        except Exception as exc:
            err_msg = f"Failed to initialize policy/fusion components: {exc}"
            logger.error(err_msg)
            registry.startup_errors.append(err_msg)

        # Initialize TreeSHAP explainers for primary unimodal models
        registry._init_shap_explainers()

        primary_loaded = all(
            k in registry.pipelines for k in ("url", "html", "visual")
        )
        policy_loaded = (
            registry.risk_scorer is not None
            and registry.response_policy is not None
            and registry.late_fusion_explainer is not None
        )
        registry.is_ready = primary_loaded and policy_loaded
        return registry

    def _init_shap_explainers(self) -> None:
        """Initialize PipelineShapExplainer instances matching Phase 7 setup."""
        # 1. URL XGBoost requires training split background data (N=100, seed=42)
        if "url" in self.pipelines:
            try:
                bg_df = self._load_url_background_data()
                url_meta = self.metadata["url"]
                self.explainers["url"] = PipelineShapExplainer(
                    pipeline=self.pipelines["url"],
                    model_name="url_xgboost",
                    feature_names=url_meta.expected_features,
                    background_data=bg_df,
                    n_background_samples=self.settings.shap_background_samples,
                    random_state=self.settings.shap_random_state,
                )
            except Exception as exc:
                self.explainer_errors["url"] = f"URL SHAP explainer unavailable: {exc}"
                logger.warning(self.explainer_errors["url"])

        # 2. HTML Random Forest (path-dependent TreeExplainer, no background data needed)
        if "html" in self.pipelines:
            try:
                html_meta = self.metadata["html"]
                self.explainers["html"] = PipelineShapExplainer(
                    pipeline=self.pipelines["html"],
                    model_name="html_random_forest",
                    feature_names=html_meta.expected_features,
                )
            except Exception as exc:
                self.explainer_errors["html"] = f"HTML SHAP explainer unavailable: {exc}"
                logger.warning(self.explainer_errors["html"])

        # 3. Visual Random Forest (path-dependent TreeExplainer)
        if "visual" in self.pipelines:
            try:
                vis_meta = self.metadata["visual"]
                self.explainers["visual"] = PipelineShapExplainer(
                    pipeline=self.pipelines["visual"],
                    model_name="visual_random_forest",
                    feature_names=vis_meta.expected_features,
                )
            except Exception as exc:
                self.explainer_errors["visual"] = f"Visual SHAP explainer unavailable: {exc}"
                logger.warning(self.explainer_errors["visual"])

    def _load_url_background_data(self) -> pd.DataFrame:
        """Load strictly training-split URL features for XGBoost TreeExplainer background."""
        train_path = self.settings.mmllm_train_split_path
        feat_path = self.settings.mmllm_url_features_path
        if not train_path.is_file() or not feat_path.is_file():
            raise FileNotFoundError(
                "Training split or URL feature CSV missing for XGBoost SHAP background."
            )
        train_manifest = pd.read_csv(train_path, usecols=["sample_id"])
        train_manifest["sample_id"] = train_manifest["sample_id"].astype(str)
        url_feats = pd.read_csv(feat_path)
        url_feats["sample_id"] = url_feats["sample_id"].astype(str)
        merged = train_manifest.merge(url_feats, on="sample_id", how="inner")
        cols = get_url_feature_columns(merged)
        return merged[cols]
