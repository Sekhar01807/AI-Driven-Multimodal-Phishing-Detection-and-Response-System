"""
src/url/models.py
-----------------
Model factory and preprocessing pipelines for URL phishing classifiers.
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

from src.url.feature_extractor import URL_FEATURE_SCHEMA

logger = logging.getLogger(__name__)

# Exclude non-feature and target columns strictly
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
    "Unnamed: 0",
}


def get_url_feature_columns(df: Optional[pd.DataFrame] = None) -> List[str]:
    """
    Get the canonical list of URL feature columns, strictly excluding targets,
    identifiers, raw strings, and leakage metadata.
    """
    canonical_schema_cols = sorted(list(URL_FEATURE_SCHEMA.keys()))
    if df is None:
        return canonical_schema_cols

    # Filter columns that are present in the dataframe and not in excluded
    features = [
        c for c in canonical_schema_cols
        if c in df.columns and c not in EXCLUDED_COLUMNS
    ]
    return features


def build_preprocessor(feature_names: List[str]) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for URL feature preprocessing.
    Missing values imputed with training median; features scaled with StandardScaler.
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


def build_url_pipeline(
    model_type: str,
    feature_names: List[str],
    random_state: int = 42,
    class_weight: Optional[str] = "balanced",
    **kwargs: Any,
) -> Pipeline:
    """
    Factory creating a full preprocessing + classification pipeline.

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
    preprocessor = build_preprocessor(feature_names)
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
            "max_depth": 15,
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
            "max_depth": 6,
            "learning_rate": 0.1,
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": -1,
        }
        clf_params.update(kwargs)
        classifier = XGBClassifier(**clf_params)

    else:
        raise ValueError(f"Unsupported model_type: '{model_type}'. Choose from 'logistic_regression', 'random_forest', 'xgboost'.")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])
    return pipeline


def save_model_pipeline(pipeline: Pipeline, path: Path | str) -> None:
    """Save fitted pipeline using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Saved model pipeline → %s", path)


def load_model_pipeline(path: Path | str) -> Pipeline:
    """Load serialized pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    pipeline = joblib.load(path)
    logger.info("Loaded model pipeline from %s", path)
    return pipeline
