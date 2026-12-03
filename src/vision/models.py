"""
src/vision/models.py
--------------------
Model factory and preprocessing pipelines for visual screenshot phishing classifiers.
Implements Option C: Classical visual-feature baseline utilizing image geometry,
color distributions, luminance contrast, texture, and edge statistics.
Encapsulates scikit-learn Pipeline and ColumnTransformer to prevent data leakage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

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

logger = logging.getLogger(__name__)

# Exclude non-feature, target, metadata, and cross-modality columns strictly
EXCLUDED_COLUMNS = {
    "sample_id",
    "id",
    "url",
    "label",
    "typ",
    "target",
    "split",
    "inner_zip_path",
    "hash_dir",
    "screenshot_in_zip",
    "brand_name",
    "source",
    "mode",
    "is_valid",
    "error_msg",
    "dhash",
    "Unnamed: 0",
}

# ---------------------------------------------------------------------------
# Visual Feature Schema (Option C: Classical Visual Features)
# ---------------------------------------------------------------------------

VISUAL_FEATURE_SCHEMA: Dict[str, Dict[str, Any]] = {
    "aspect_ratio":        {"type": "float", "missing": -1.0, "desc": "Original image width-to-height ratio"},
    "log_width":           {"type": "float", "missing": -1.0, "desc": "Natural logarithm of original pixel width"},
    "log_height":          {"type": "float", "missing": -1.0, "desc": "Natural logarithm of original pixel height"},
    "total_pixels":        {"type": "float", "missing": -1.0, "desc": "Total pixel area (width * height)"},
    "mean_r":              {"type": "float", "missing": -1.0, "desc": "Mean red channel intensity (0-255)"},
    "mean_g":              {"type": "float", "missing": -1.0, "desc": "Mean green channel intensity (0-255)"},
    "mean_b":              {"type": "float", "missing": -1.0, "desc": "Mean blue channel intensity (0-255)"},
    "std_r":               {"type": "float", "missing": -1.0, "desc": "Standard deviation of red channel intensity"},
    "std_g":               {"type": "float", "missing": -1.0, "desc": "Standard deviation of green channel intensity"},
    "std_b":               {"type": "float", "missing": -1.0, "desc": "Standard deviation of blue channel intensity"},
    "skew_r":              {"type": "float", "missing": 0.0,  "desc": "Skewness of red channel distribution"},
    "skew_g":              {"type": "float", "missing": 0.0,  "desc": "Skewness of green channel distribution"},
    "skew_b":              {"type": "float", "missing": 0.0,  "desc": "Skewness of blue channel distribution"},
    "brightness_mean":     {"type": "float", "missing": -1.0, "desc": "Mean luminance/grayscale intensity"},
    "brightness_std":      {"type": "float", "missing": -1.0, "desc": "Luminance standard deviation"},
    "contrast_rms":        {"type": "float", "missing": -1.0, "desc": "Root-mean-square (RMS) luminance contrast"},
    "white_pixel_ratio":   {"type": "float", "missing": -1.0, "desc": "Fraction of near-white pixels (R,G,B > 240)"},
    "dark_pixel_ratio":    {"type": "float", "missing": -1.0, "desc": "Fraction of dark pixels (R,G,B < 30)"},
    "color_entropy":       {"type": "float", "missing": -1.0, "desc": "Shannon entropy of grayscale histogram"},
    "edge_density":        {"type": "float", "missing": -1.0, "desc": "Fraction of pixels exceeding gradient threshold"},
    "mean_edge_intensity": {"type": "float", "missing": -1.0, "desc": "Average spatial gradient magnitude"},
    "hist_r_0":            {"type": "float", "missing": 0.0,  "desc": "Red histogram bin 0 (0-63)"},
    "hist_r_1":            {"type": "float", "missing": 0.0,  "desc": "Red histogram bin 1 (64-127)"},
    "hist_r_2":            {"type": "float", "missing": 0.0,  "desc": "Red histogram bin 2 (128-191)"},
    "hist_r_3":            {"type": "float", "missing": 0.0,  "desc": "Red histogram bin 3 (192-255)"},
    "hist_g_0":            {"type": "float", "missing": 0.0,  "desc": "Green histogram bin 0 (0-63)"},
    "hist_g_1":            {"type": "float", "missing": 0.0,  "desc": "Green histogram bin 1 (64-127)"},
    "hist_g_2":            {"type": "float", "missing": 0.0,  "desc": "Green histogram bin 2 (128-191)"},
    "hist_g_3":            {"type": "float", "missing": 0.0,  "desc": "Green histogram bin 3 (192-255)"},
    "hist_b_0":            {"type": "float", "missing": 0.0,  "desc": "Blue histogram bin 0 (0-63)"},
    "hist_b_1":            {"type": "float", "missing": 0.0,  "desc": "Blue histogram bin 1 (64-127)"},
    "hist_b_2":            {"type": "float", "missing": 0.0,  "desc": "Blue histogram bin 2 (128-191)"},
    "hist_b_3":            {"type": "float", "missing": 0.0,  "desc": "Blue histogram bin 3 (192-255)"},
}


def get_visual_feature_columns(df: Optional[pd.DataFrame] = None) -> List[str]:
    """
    Get the canonical list of visual feature columns, strictly excluding targets,
    identifiers, raw strings, cross-modal features, and leakage metadata.
    """
    canonical_schema_cols = sorted(list(VISUAL_FEATURE_SCHEMA.keys()))
    if df is None:
        return canonical_schema_cols

    features = [
        c for c in canonical_schema_cols
        if c in df.columns and c not in EXCLUDED_COLUMNS
    ]
    return features


def build_visual_preprocessor(feature_names: List[str]) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for visual feature preprocessing.
    Missing values imputed with training median; features scaled with StandardScaler.
    All transformers are fitted strictly on training data when the pipeline is fit.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, feature_names),
        ],
        remainder="drop",  # Drop any unexpected columns to enforce strict schema
    )
    return preprocessor


def build_visual_pipeline(
    model_type: str,
    feature_names: List[str],
    random_state: int = 42,
    class_weight: Optional[str] = "balanced",
    **kwargs: Any,
) -> Pipeline:
    """
    Factory creating a full preprocessing + classification pipeline for visual features.

    Parameters
    ----------
    model_type : 'logistic_regression', 'random_forest', or 'xgboost'.
    feature_names : List of input feature column names.
    random_state : Random seed for reproducibility.
    class_weight : Class weighting strategy ('balanced' or None).
    kwargs : Additional hyperparameter overrides passed to the classifier.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    preprocessor = build_visual_preprocessor(feature_names)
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


def save_visual_model_pipeline(pipeline: Pipeline, path: Path | str) -> None:
    """Save fitted visual pipeline using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Saved visual model pipeline → %s", path)


def load_visual_model_pipeline(path: Path | str) -> Pipeline:
    """Load serialized visual pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    pipeline = joblib.load(path)
    logger.info("Loaded visual model pipeline from %s", path)
    return pipeline
