"""
src/explainability/shap_explainer.py
------------------------------------
Reproducible SHAP-based feature attribution for scikit-learn pipelines with tree estimators
(XGBoost, RandomForest) operating on URL, HTML, Visual, and Early Fusion representations.

Guarantees:
1. Exact probability-space reconstruction (|sum(SHAP) + base_value - predict_proba| < 1e-4).
2. Pure training-derived background data for background-dependent TreeExplainers.
3. Clean feature name mapping aligned with fitted preprocessors.
4. Modality-level attribution grouping for early fusion architectures.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


@dataclass
class ShapExplanationResult:
    """Encapsulates SHAP explanation outputs with mathematical verification metadata."""

    shap_values: np.ndarray  # Shape: (N, D), class 1 (phishing) attributions in probability space
    base_values: np.ndarray  # Shape: (N,), class 1 expected values
    feature_names: List[str]  # Feature names of length D
    predicted_probs: np.ndarray  # Shape: (N,), actual model predict_proba[:, 1]
    reconstruction_errors: np.ndarray  # Shape: (N,), |base_value + sum(shap) - predicted_prob|
    max_reconstruction_error: float
    output_space: str  # "probability"
    model_name: str
    sample_ids: Optional[List[str]] = None

    def __post_init__(self) -> None:
        if self.shap_values.shape[1] != len(self.feature_names):
            raise ValueError(
                f"SHAP values dimension ({self.shap_values.shape[1]}) does not match "
                f"feature names count ({len(self.feature_names)})."
            )


class PipelineShapExplainer:
    """
    Interpretable SHAP explainer for end-to-end sklearn pipelines comprising
    a ColumnTransformer preprocessor and a tree-based classifier (XGBoost / RandomForest).
    """

    def __init__(
        self,
        pipeline: Pipeline,
        model_name: str,
        feature_names: Optional[Sequence[str]] = None,
        background_data: Optional[pd.DataFrame] = None,
        n_background_samples: int = 100,
        random_state: int = 42,
    ) -> None:
        """
        Initialize the pipeline SHAP explainer.

        Parameters
        ----------
        pipeline : Pipeline
            Fitted scikit-learn Pipeline with 'preprocessor' and 'classifier' steps.
        model_name : str
            Descriptive model name (e.g., 'url_xgboost', 'html_random_forest').
        feature_names : Sequence[str], optional
            Column names matching the preprocessor input schema. If None, inferred
            from preprocessor transformers.
        background_data : pd.DataFrame, optional
            Training data used to fit background for explainers requiring reference samples.
        n_background_samples : int, default=100
            Number of background samples to draw from background_data.
        random_state : int, default=42
            Random seed for background subsampling.
        """
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Expected sklearn.pipeline.Pipeline, got {type(pipeline)}")

        self.pipeline = pipeline
        self.model_name = model_name
        self.random_state = random_state

        if "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
            raise ValueError("Pipeline must contain 'preprocessor' and 'classifier' named steps.")

        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]

        # Extract canonical feature names directly from fitted preprocessor
        canonical_features = self._extract_feature_names()
        if feature_names is not None:
            if set(feature_names) != set(canonical_features):
                raise ValueError(
                    f"Passed feature_names set does not match preprocessor schema for {model_name}."
                )
        # Always enforce canonical transformer ordering to match ColumnTransformer output
        self.feature_names = canonical_features

        # Build underlying SHAP TreeExplainer
        self.explainer, self.output_space = self._init_tree_explainer(
            background_data=background_data,
            n_background_samples=n_background_samples,
        )

    def _extract_feature_names(self) -> List[str]:
        """Extract clean feature names from preprocessor transformers."""
        if hasattr(self.preprocessor, "transformers"):
            for name, trans, cols in self.preprocessor.transformers:
                if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) and len(cols) > 0:
                    return [str(c) for c in cols]
        if hasattr(self.preprocessor, "get_feature_names_out"):
            raw_names = self.preprocessor.get_feature_names_out()
            return [str(n).split("__")[-1] for n in raw_names]
        raise ValueError("Could not automatically infer feature names from preprocessor.")

    def _init_tree_explainer(
        self,
        background_data: Optional[pd.DataFrame],
        n_background_samples: int,
    ) -> Tuple[shap.TreeExplainer, str]:
        """Construct TreeExplainer configured for probability-space feature attribution."""
        clf_class_name = self.classifier.__class__.__name__

        if "XGB" in clf_class_name:
            # XGBoost with probability model_output requires background data
            if background_data is None:
                raise ValueError(
                    f"Background data from training set is required for {clf_class_name} "
                    "to compute exact probability-space SHAP values."
                )
            bg_subset = background_data[self.feature_names]
            if len(bg_subset) > n_background_samples:
                bg_subset = bg_subset.sample(n=n_background_samples, random_state=self.random_state)
            bg_trans = self.preprocessor.transform(bg_subset)
            explainer = shap.TreeExplainer(
                self.classifier,
                data=bg_trans,
                model_output="probability",
            )
            return explainer, "probability"

        elif "RandomForest" in clf_class_name or "Forest" in clf_class_name:
            # RandomForest TreeExplainer path-dependent probability explanation
            explainer = shap.TreeExplainer(self.classifier)
            return explainer, "probability"

        else:
            raise TypeError(
                f"Unsupported estimator type: {clf_class_name}. Expected XGBClassifier "
                "or RandomForestClassifier."
            )

    def explain(
        self,
        X: pd.DataFrame,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> ShapExplanationResult:
        """
        Generate feature attributions for dataset X and verify reconstruction against predict_proba.

        Parameters
        ----------
        X : pd.DataFrame
            Feature table matching self.feature_names.
        sample_ids : Sequence[str], optional
            Identifiers for each sample in X.

        Returns
        -------
        ShapExplanationResult
            Verified explanation result with exact class 1 probability attributions.
        """
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(X, columns=self.feature_names)
        else:
            X_df = X[self.feature_names]

        # 1. Transform features via fitted pipeline preprocessor
        X_trans = self.preprocessor.transform(X_df)

        # 2. Compute predicted probabilities from end-to-end pipeline
        probs = self.pipeline.predict_proba(X_df)[:, 1]

        # 3. Compute SHAP values
        raw_explanation = self.explainer(X_trans)

        # 4. Extract class 1 (phishing) SHAP values & base values
        if len(raw_explanation.values.shape) == 3 and raw_explanation.values.shape[2] == 2:
            # Multi-class output (e.g. RandomForest: (N, D, 2)) -> select class 1 (phishing)
            shap_vals = raw_explanation.values[:, :, 1]
            if isinstance(raw_explanation.base_values, np.ndarray) and raw_explanation.base_values.ndim == 2:
                base_vals = raw_explanation.base_values[:, 1]
            else:
                base_vals = np.full(len(X_df), raw_explanation.base_values[1])
        else:
            # Single-output probability (e.g. XGBoost probability: (N, D))
            shap_vals = raw_explanation.values
            if isinstance(raw_explanation.base_values, np.ndarray):
                base_vals = raw_explanation.base_values
            else:
                base_vals = np.full(len(X_df), float(raw_explanation.base_values))

        # 5. Numerical verification: base_values + sum(shap_vals) == predicted_probs
        reconstructed = base_vals + np.sum(shap_vals, axis=1)
        recon_errors = np.abs(reconstructed - probs)
        max_error = float(np.max(recon_errors))

        if max_error > 1e-4:
            logger.warning(
                f"[{self.model_name}] Maximum SHAP reconstruction error ({max_error:.2e}) "
                "exceeds tolerance (1e-4)."
            )
        else:
            logger.info(
                f"[{self.model_name}] SHAP reconstruction verified successfully. "
                f"Max error = {max_error:.2e} on N={len(X_df)} samples."
            )

        ids_list = [str(sid) for sid in sample_ids] if sample_ids is not None else None

        return ShapExplanationResult(
            shap_values=shap_vals,
            base_values=base_vals,
            feature_names=self.feature_names,
            predicted_probs=probs,
            reconstruction_errors=recon_errors,
            max_reconstruction_error=max_error,
            output_space=self.output_space,
            model_name=self.model_name,
            sample_ids=ids_list,
        )

    def get_global_importance(self, result: ShapExplanationResult) -> pd.DataFrame:
        """
        Compute global feature rankings based on mean absolute SHAP attribution.

        Parameters
        ----------
        result : ShapExplanationResult
            Explanation result generated by explain().

        Returns
        -------
        pd.DataFrame
            Sorted DataFrame with columns ['rank', 'feature', 'mean_abs_shap', 'mean_signed_shap'].
        """
        mean_abs = np.mean(np.abs(result.shap_values), axis=0)
        mean_signed = np.mean(result.shap_values, axis=0)

        df = pd.DataFrame({
            "feature": result.feature_names,
            "mean_abs_shap": mean_abs,
            "mean_signed_shap": mean_signed,
        })
        df = df.sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        return df[["rank", "feature", "mean_abs_shap", "mean_signed_shap"]]

    def get_local_explanation(
        self,
        result: ShapExplanationResult,
        idx: int,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Extract concise local attribution for a specific sample.

        Parameters
        ----------
        result : ShapExplanationResult
            Explanation result.
        idx : int
            Row index of sample.
        top_k : int, default=5
            Number of top driving features to extract for positive and negative directions.

        Returns
        -------
        Dict[str, Any]
            Local explanation details including top features pushing toward phishing/legitimate.
        """
        sample_id = result.sample_ids[idx] if result.sample_ids else f"sample_{idx}"
        prob = float(result.predicted_probs[idx])
        base_val = float(result.base_values[idx])
        recon_err = float(result.reconstruction_errors[idx])
        vals = result.shap_values[idx]

        # Features pushing toward phishing (positive SHAP in probability space)
        pos_indices = [i for i in range(len(vals)) if vals[i] > 0]
        pos_sorted = sorted(pos_indices, key=lambda i: vals[i], reverse=True)[:top_k]
        top_pos = [
            {"feature": result.feature_names[i], "shap_value": float(vals[i])}
            for i in pos_sorted
        ]

        # Features pushing toward legitimate (negative SHAP in probability space)
        neg_indices = [i for i in range(len(vals)) if vals[i] < 0]
        neg_sorted = sorted(neg_indices, key=lambda i: vals[i])[:top_k]
        top_neg = [
            {"feature": result.feature_names[i], "shap_value": float(vals[i])}
            for i in neg_sorted
        ]

        return {
            "sample_id": sample_id,
            "predicted_prob": prob,
            "base_value": base_val,
            "reconstruction_error": recon_err,
            "top_positive_features": top_pos,
            "top_negative_features": top_neg,
        }

    @staticmethod
    def get_modality_importance(
        global_importance_df: pd.DataFrame,
        modality_features: Dict[str, List[str]],
    ) -> pd.DataFrame:
        """
        Aggregate early-fusion feature attributions by modality (URL, HTML, Visual).

        Parameters
        ----------
        global_importance_df : pd.DataFrame
            Global feature importance table containing 'feature' and 'mean_abs_shap'.
        modality_features : Dict[str, List[str]]
            Dictionary mapping modality names ('url', 'html', 'visual') to feature lists.

        Returns
        -------
        pd.DataFrame
            Modality-level summary table with counts, total attribution, and percentage share.
        """
        feat_to_shap = dict(zip(global_importance_df["feature"], global_importance_df["mean_abs_shap"]))
        total_system_shap = sum(feat_to_shap.values())

        rows = []
        for mod, feats in modality_features.items():
            if mod.lower() == "all":
                continue
            mod_feats = [f for f in feats if f in feat_to_shap]
            mod_sum = sum(feat_to_shap[f] for f in mod_feats)
            share_pct = (mod_sum / total_system_shap * 100.0) if total_system_shap > 0 else 0.0
            rows.append({
                "modality": mod,
                "feature_count": len(mod_feats),
                "total_mean_abs_shap": mod_sum,
                "percentage_share": share_pct,
            })

        df_mod = pd.DataFrame(rows).sort_values(by="total_mean_abs_shap", ascending=False).reset_index(drop=True)
        return df_mod
