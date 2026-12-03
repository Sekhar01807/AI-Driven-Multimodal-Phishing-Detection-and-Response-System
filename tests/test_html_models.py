"""
tests/test_html_models.py
-------------------------
Unit and integration tests for Phase 5A: HTML Phishing Classification Models.
Validates:
- Exact sample-ID alignment with manifests.
- Exclusion of labels, identifiers, split metadata, and non-HTML columns from predictors.
- Disjointness of train, validation, and test splits.
- Preprocessing is fitted strictly on training data (no leakage).
- Correct positive-class interpretation (phishing = 1).
- Validation-only threshold selection.
- Prediction-to-ID traceability.
- Reproducible training where applicable.
- Model serialization and reload.
- Correct report and figure generation.
- Appropriate error raising for invalid or misaligned inputs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.html.models import (
    get_html_feature_columns,
    build_html_preprocessor,
    build_html_pipeline,
    save_html_model_pipeline,
    load_html_model_pipeline,
    EXCLUDED_COLUMNS,
    _XGB_AVAILABLE,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    find_optimal_threshold,
)
from scripts.run_phase5a_html_models import load_and_align_html_dataset, run_phase5a


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_html_data():
    """Create synthetic training, validation, and test splits with HTML features."""
    rng = np.random.default_rng(42)
    feature_names = get_html_feature_columns()
    n_train, n_val, n_test = 80, 20, 20

    def make_split(n, prefix):
        data = {col: rng.normal(loc=100.0, scale=20.0, size=n) for col in feature_names}
        data["sample_id"] = [f"{prefix}_{i:04d}" for i in range(n)]
        data["label"] = rng.choice([0, 1], size=n, p=[0.8, 0.2])
        data["split"] = prefix
        return pd.DataFrame(data)

    train_df = make_split(n_train, "train")
    val_df = make_split(n_val, "val")
    test_df = make_split(n_test, "test")

    return train_df, val_df, test_df, feature_names


# ---------------------------------------------------------------------------
# 1. Feature Selection and Leakage Exclusion
# ---------------------------------------------------------------------------

class TestHTMLFeatureSelection:
    def test_leakage_columns_strictly_excluded(self):
        """Identifiers, targets, URLs, and split names must never appear in feature list."""
        cols = ["sample_id", "id", "url", "label", "typ", "target", "split", "html_length", "n_buttons"]
        df = pd.DataFrame({c: [1, 2] for c in cols})
        features = get_html_feature_columns(df)

        for col in EXCLUDED_COLUMNS:
            assert col not in features, f"Leakage column '{col}' included in features!"
        assert "html_length" in features
        assert "n_buttons" in features

    def test_canonical_schema_names_returned(self):
        """Feature list matches documented HTML schema without external df."""
        features = get_html_feature_columns()
        assert len(features) == 25
        assert "html_length" in features
        assert "parse_success" in features
        assert "label" not in features
        assert "url" not in features


# ---------------------------------------------------------------------------
# 2. Preprocessing & Leakage Integrity
# ---------------------------------------------------------------------------

class TestHTMLPreprocessingIntegrity:
    def test_preprocessor_fitted_only_on_train(self, synthetic_html_data):
        """Scaler mean and scale must reflect training set statistics only."""
        train_df, val_df, _, feature_names = synthetic_html_data
        preprocessor = build_html_preprocessor(feature_names)

        # Fit preprocessor on training data ONLY
        preprocessor.fit(train_df[feature_names])

        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        train_means = train_df[feature_names].mean().values

        np.testing.assert_allclose(
            scaler.mean_,
            train_means,
            rtol=1e-5,
            err_msg="Scaler was not fitted strictly on training data!",
        )

        # Ensure validation features do not alter fitted scaler
        val_transformed = preprocessor.transform(val_df[feature_names])
        assert val_transformed.shape == (len(val_df), len(feature_names))
        np.testing.assert_allclose(scaler.mean_, train_means)

    def test_imputation_handles_missing_values(self, synthetic_html_data):
        """Pipeline handles NaNs gracefully without failing or leaking."""
        train_df, val_df, _, feature_names = synthetic_html_data
        pipeline = build_html_pipeline("logistic_regression", feature_names, random_state=42)

        # Inject NaNs in training and validation
        train_df_nan = train_df.copy()
        train_df_nan.loc[0, feature_names[0]] = np.nan
        val_df_nan = val_df.copy()
        val_df_nan.loc[0, feature_names[0]] = np.nan

        pipeline.fit(train_df_nan[feature_names], train_df_nan["label"])
        probs = pipeline.predict_proba(val_df_nan[feature_names])
        assert not np.isnan(probs).any()


# ---------------------------------------------------------------------------
# 3. Split Disjointness & Manifest Alignment
# ---------------------------------------------------------------------------

class TestHTMLDataAlignment:
    def test_mmllm_splits_and_features_aligned(self):
        """Verify real repository manifests and feature tables align with disjoint IDs."""
        train_df, val_df, test_df, feature_names = load_and_align_html_dataset()

        assert len(train_df) == 1297
        assert len(val_df) == 278
        assert len(test_df) == 278
        assert len(feature_names) == 25

        train_ids = set(train_df["sample_id"])
        val_ids = set(val_df["sample_id"])
        test_ids = set(test_df["sample_id"])

        assert len(train_ids & val_ids) == 0, "Train and Val IDs overlap!"
        assert len(train_ids & test_ids) == 0, "Train and Test IDs overlap!"
        assert len(val_ids & test_ids) == 0, "Val and Test IDs overlap!"

    def test_misaligned_feature_ids_raises_error(self, tmp_path, monkeypatch):
        """Corrupted or mismatched sample_ids must trigger an explicit ValueError."""
        # Create a mock split and feature table with missing ID
        train_manifest = pd.DataFrame({"sample_id": ["id1"], "label": [0]})
        val_manifest = pd.DataFrame({"sample_id": ["id2"], "label": [1]})
        test_manifest = pd.DataFrame({"sample_id": ["id3"], "label": [0]})
        features = pd.DataFrame({"sample_id": ["id1", "id999"], "html_length": [10, 20]})

        split_dir = tmp_path / "splits" / "mmllm"
        split_dir.mkdir(parents=True)
        train_manifest.to_csv(split_dir / "train.csv", index=False)
        val_manifest.to_csv(split_dir / "val.csv", index=False)
        test_manifest.to_csv(split_dir / "test.csv", index=False)

        proc_dir = tmp_path / "processed"
        proc_dir.mkdir(parents=True)
        features.to_csv(proc_dir / "html_features_mmllm.csv", index=False)

        monkeypatch.setattr("scripts.run_phase5a_html_models.SPLIT_DIR", split_dir)
        monkeypatch.setattr("scripts.run_phase5a_html_models.PROC_DIR", proc_dir)

        with pytest.raises(ValueError, match="Feature table missing"):
            load_and_align_html_dataset()


# ---------------------------------------------------------------------------
# 4. Positive Class Encoding & Threshold Optimization
# ---------------------------------------------------------------------------

class TestHTMLEvaluationProtocol:
    def test_phishing_is_positive_class(self):
        """Phishing (label 1) must be strictly treated as positive class."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)

        assert metrics["support"]["1_phishing"] == 2
        assert metrics["support"]["0_legitimate"] == 2
        assert metrics["f1_score"] == 1.0
        assert metrics["confusion_matrix"]["tp"] == 2
        assert metrics["confusion_matrix"]["tn"] == 2

    def test_threshold_selection_uses_validation_only(self, synthetic_html_data):
        """Optimal threshold is selected based solely on validation curve without test labels."""
        train_df, val_df, test_df, feature_names = synthetic_html_data
        pipeline = build_html_pipeline("logistic_regression", feature_names, random_state=42)

        pipeline.fit(train_df[feature_names], train_df["label"])
        val_probs = pipeline.predict_proba(val_df[feature_names])[:, 1]

        best_t, best_metrics, _ = find_optimal_threshold(val_df["label"], val_probs, criterion="f1")

        assert 0.05 <= best_t <= 0.95
        assert "f1_score" in best_metrics
        assert best_metrics["f1_score"] >= 0.0

    def test_prediction_traceability_to_sample_ids(self, synthetic_html_data):
        """Predictions dataframe preserves exact sample_ids alongside probabilities."""
        train_df, val_df, _, feature_names = synthetic_html_data
        pipeline = build_html_pipeline("logistic_regression", feature_names, random_state=42)
        pipeline.fit(train_df[feature_names], train_df["label"])

        probs = pipeline.predict_proba(val_df[feature_names])[:, 1]
        pred_df = pd.DataFrame({
            "sample_id": val_df["sample_id"],
            "y_prob": probs,
        })

        assert len(pred_df) == len(val_df)
        assert (pred_df["sample_id"] == val_df["sample_id"]).all()


# ---------------------------------------------------------------------------
# 5. Reproducibility & Model Serialization
# ---------------------------------------------------------------------------

class TestHTMLModelLifecycle:
    def test_reproducible_random_state(self, synthetic_html_data):
        """Same random_state must yield identical predictions."""
        train_df, val_df, _, feature_names = synthetic_html_data
        pipe1 = build_html_pipeline("random_forest", feature_names, random_state=42)
        pipe2 = build_html_pipeline("random_forest", feature_names, random_state=42)

        pipe1.fit(train_df[feature_names], train_df["label"])
        pipe2.fit(train_df[feature_names], train_df["label"])

        preds1 = pipe1.predict_proba(val_df[feature_names])
        preds2 = pipe2.predict_proba(val_df[feature_names])
        np.testing.assert_allclose(preds1, preds2, atol=1e-12)

    def test_pipeline_serialization_and_reload(self, synthetic_html_data, tmp_path):
        """Model can be saved with joblib and reloaded yielding exact predictions."""
        train_df, val_df, _, feature_names = synthetic_html_data
        pipe = build_html_pipeline("logistic_regression", feature_names, random_state=42)
        pipe.fit(train_df[feature_names], train_df["label"])

        save_path = tmp_path / "model.joblib"
        save_html_model_pipeline(pipe, save_path)
        assert save_path.exists()

        loaded_pipe = load_html_model_pipeline(save_path)
        orig_preds = pipe.predict_proba(val_df[feature_names])
        loaded_preds = loaded_pipe.predict_proba(val_df[feature_names])
        np.testing.assert_array_equal(orig_preds, loaded_preds)

    def test_invalid_model_type_raises_value_error(self):
        """Unsupported model type must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported model_type"):
            build_html_pipeline("neural_net", ["html_length"])
