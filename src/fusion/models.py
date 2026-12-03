"""
src/fusion/models.py
--------------------
Model factory, late-fusion optimizers, and paired bootstrap significance testing
for multimodal phishing classification.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

from src.evaluation.metrics import compute_classification_metrics, find_optimal_threshold

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature-Level (Early Fusion) Pipelines
# ---------------------------------------------------------------------------

def build_fusion_preprocessor(feature_names: List[str]) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for early fusion feature preprocessing.
    Imputes missing values with training median and scales with StandardScaler.
    Fitted strictly on training data within the pipeline.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, feature_names),
        ],
        remainder="drop",
    )
    return preprocessor


def build_fusion_pipeline(
    model_type: str,
    feature_names: List[str],
    random_state: int = 42,
    class_weight: Optional[str] = "balanced",
    **kwargs: Any,
) -> Pipeline:
    """
    Factory creating a full preprocessing + classification pipeline for concatenated features.

    Parameters
    ----------
    model_type : 'logistic_regression', 'random_forest', or 'xgboost'.
    feature_names : List of all input feature column names across modalities.
    random_state : Random seed for reproducibility.
    class_weight : Class weighting strategy ('balanced' or None).
    kwargs : Additional hyperparameter overrides passed to the classifier.
    """
    preprocessor = build_fusion_preprocessor(feature_names)
    model_type = model_type.lower()

    if model_type == "logistic_regression":
        clf_params = {
            "C": 1.0,
            "max_iter": 1000,
            "random_state": random_state,
            "class_weight": class_weight,
            "solver": "lbfgs",
        }
        clf_params.update(kwargs)
        classifier = LogisticRegression(**clf_params)

    elif model_type == "random_forest":
        clf_params = {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": random_state,
            "class_weight": class_weight,
            "n_jobs": -1,
        }
        clf_params.update(kwargs)
        classifier = RandomForestClassifier(**clf_params)

    elif model_type == "xgboost":
        if not _XGB_AVAILABLE:
            raise ImportError("XGBoost is not installed in the current environment.")
        clf_params = {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": -1,
        }
        clf_params.update(kwargs)
        classifier = XGBClassifier(**clf_params)

    else:
        raise ValueError(
            f"Unsupported model_type: '{model_type}'. Choose from 'logistic_regression', 'random_forest', 'xgboost'."
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])
    return pipeline


def save_fusion_model_pipeline(pipeline: Pipeline, path: Path | str) -> None:
    """Save fitted pipeline using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Saved fusion model pipeline → %s", path)


def load_fusion_model_pipeline(path: Path | str) -> Pipeline:
    """Load serialized fusion pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    pipeline = joblib.load(path)
    logger.info("Loaded fusion model pipeline from %s", path)
    return pipeline


# ---------------------------------------------------------------------------
# Decision-Level (Late Fusion) Utilities
# ---------------------------------------------------------------------------

def compute_unweighted_late_fusion(
    p_url: np.ndarray,
    p_html: np.ndarray,
    p_vis: np.ndarray,
) -> np.ndarray:
    """Compute simple unweighted ensemble probability average across 3 modalities."""
    return (np.asarray(p_url) + np.asarray(p_html) + np.asarray(p_vis)) / 3.0


def compute_weighted_late_fusion(
    p_url: np.ndarray,
    p_html: np.ndarray,
    p_vis: np.ndarray,
    weights: Tuple[float, float, float],
) -> np.ndarray:
    """Compute convex linear combination of modality probabilities."""
    w_u, w_h, w_v = weights
    assert np.isclose(w_u + w_h + w_v, 1.0, atol=1e-3), f"Weights must sum to 1.0 (got {weights})"
    return (w_u * np.asarray(p_url)) + (w_h * np.asarray(p_html)) + (w_v * np.asarray(p_vis))


def find_optimal_late_fusion_weights(
    y_val: np.ndarray,
    p_url_val: np.ndarray,
    p_html_val: np.ndarray,
    p_vis_val: np.ndarray,
    criterion: str = "f1",
    step: float = 0.05,
) -> Tuple[Tuple[float, float, float], float, Dict[str, Any]]:
    """
    Search probability simplex grid on validation set to find optimal fusion weights
    and decision threshold maximizing validation F1-score.

    Parameters
    ----------
    y_val : Ground truth binary validation labels.
    p_url_val, p_html_val, p_vis_val : Predicted probabilities from unimodal base models.
    criterion : Objective metric to maximize ('f1').
    step : Grid search step size (default 0.05).

    Returns
    -------
    (best_weights, best_threshold, best_val_metrics)
    """
    best_weights = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}

    grid_values = np.arange(0.0, 1.0 + step / 2, step)

    for w_u in grid_values:
        for w_h in grid_values:
            if w_u + w_h > 1.0 + 1e-6:
                continue
            w_v = round(1.0 - w_u - w_h, 4)
            if w_v < -1e-6:
                continue
            w_v = max(0.0, w_v)

            p_comb = (w_u * p_url_val) + (w_h * p_html_val) + (w_v * p_vis_val)
            t_cand, m_cand, _ = find_optimal_threshold(
                y_val, p_comb, criterion=criterion, min_threshold=0.05, max_threshold=0.95, num_points=91
            )

            score = m_cand["f1_score"]
            if score > best_f1 or (np.isclose(score, best_f1) and m_cand["pr_auc"] > best_metrics.get("pr_auc", -1)):
                best_f1 = score
                best_weights = (round(float(w_u), 3), round(float(w_h), 3), round(float(w_v), 3))
                best_threshold = float(t_cand)
                best_metrics = m_cand

    logger.info(
        "Optimal Late Fusion Weights: URL=%.2f, HTML=%.2f, VIS=%.2f | Val F1=%.4f at Threshold=%.2f",
        best_weights[0], best_weights[1], best_weights[2], best_f1, best_threshold,
    )
    return best_weights, best_threshold, best_metrics


# ---------------------------------------------------------------------------
# Paired Bootstrap Confidence Interval Testing
# ---------------------------------------------------------------------------

def compute_paired_bootstrap_ci(
    y_true: np.ndarray,
    p_base: np.ndarray,
    thresh_base: float,
    p_fusion: np.ndarray,
    thresh_fusion: float,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """
    Perform paired non-parametric bootstrap resampling on identical test instances
    to compute empirical 95% confidence intervals for metric differences:
        ΔMetric = Metric(Fusion) - Metric(Base)

    Returns dict mapping metric names to {'ci_lower', 'ci_upper', 'mean_delta', 'p_value'}.
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)

    metrics_keys = ["f1_score", "pr_auc", "roc_auc", "recall", "precision", "fpr"]
    deltas = {k: [] for k in metrics_keys}

    for _ in range(n_bootstraps):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        y_b = y_true[idx]

        # Skip degenerate single-class resamples
        if len(np.unique(y_b)) < 2:
            continue

        m_base = compute_classification_metrics(y_b, p_base[idx], threshold=thresh_base)
        m_fus = compute_classification_metrics(y_b, p_fusion[idx], threshold=thresh_fusion)

        for k in metrics_keys:
            deltas[k].append(m_fus[k] - m_base[k])

    results = {}
    for k in metrics_keys:
        d_arr = np.array(deltas[k])
        ci_lower = float(np.percentile(d_arr, 2.5))
        ci_upper = float(np.percentile(d_arr, 97.5))
        mean_d = float(np.mean(d_arr))
        median_d = float(np.median(d_arr))
        
        # Empirical one-sided p-value against null hypothesis of no improvement
        if mean_d >= 0:
            p_val = float(np.mean(d_arr <= 0))
        else:
            p_val = float(np.mean(d_arr >= 0))

        results[k] = {
            "mean_delta": mean_d,
            "median_delta": median_d,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "p_value_empirical": p_val,
            "significant_at_0_05": bool(ci_lower > 0 if k != "fpr" else ci_upper < 0),
        }

    return results
