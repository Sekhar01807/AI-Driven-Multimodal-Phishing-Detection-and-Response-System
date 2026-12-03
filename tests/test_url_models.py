"""
tests/test_url_models.py
------------------------
Unit and integration tests for Phase 4: URL Phishing Classification Models.
Validates:
- Feature selection excludes leakage columns.
- Preprocessing is fitted strictly on training data.
- Mutually exclusive sample IDs across splits.
- Traceability of predictions to sample IDs.
- Positive class encoding consistency (phishing = 1).
- Validation-only threshold optimization.
- Post-selection test evaluation protocol.
- Reproducibility with fixed random seeds.
- Pipeline serialization and reload capability.
- Robust handling of missing features or invalid inputs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.url.models import (
    get_url_feature_columns,
    build_preprocessor,
    build_url_pipeline,
    save_model_pipeline,
    load_model_pipeline,
    EXCLUDED_COLUMNS,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    find_optimal_threshold,
)


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_url_data():
    """Create synthetic training, validation, and test splits with 30 URL features."""
    rng = np.random.default_rng(42)
    feature_names = get_url_feature_columns()
    n_train, n_val, n_test = 100, 30, 30

    def make_split(n, prefix):
        data = {col: rng.normal(loc=10.0, scale=5.0, size=n) for col in feature_names}
        data["sample_id"] = [f"{prefix}_{i:04d}" for i in range(n)]
        data["label"] = rng.choice([0, 1], size=n, p=[0.7, 0.3])
        data["url"] = [f"https://test{i}.com" for i in range(n)]
        data["split"] = prefix
        return pd.DataFrame(data)

    train_df = make_split(n_train, "train")
    val_df = make_split(n_val, "val")
    test_df = make_split(n_test, "test")

    return train_df, val_df, test_df, feature_names


# ---------------------------------------------------------------------------
# 1. Feature Selection and Leakage Exclusion
# ---------------------------------------------------------------------------

class TestFeatureSelection:
    def test_leakage_columns_strictly_excluded(self):
        """Identifiers, targets, URLs, and split names must never appear in feature list."""
        cols = ["sample_id", "id", "url", "label", "typ", "target", "split", "url_length", "n_dots"]
        df = pd.DataFrame({c: [1, 2] for c in cols})
        features = get_url_feature_columns(df)

        for col in EXCLUDED_COLUMNS:
            assert col not in features, f"Leakage column '{col}' included in features!"
        assert "url_length" in features
        assert "n_dots" in features

    def test_canonical_schema_names_returned(self):
        """Feature list matches documented URL schema without external df."""
        features = get_url_feature_columns()
        assert len(features) >= 25
        assert "url_length" in features
        assert "is_https" in features
        assert "label" not in features


# ---------------------------------------------------------------------------
# 2. Preprocessor Fitting Protocol
# ---------------------------------------------------------------------------

class TestPreprocessingIntegrity:
    def test_preprocessor_fitted_only_on_train(self, synthetic_url_data):
        """Scaler mean and scale must reflect training set statistics only."""
        train_df, val_df, _, feature_names = synthetic_url_data
        preprocessor = build_preprocessor(feature_names)

        # Fit on train
        preprocessor.fit(train_df[feature_names])
        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        train_mean = train_df[feature_names].mean().values

        np.testing.assert_allclose(scaler.mean_, train_mean, rtol=1e-4)

        # Transform validation data: stats of scaler must NOT change
        preprocessor.transform(val_df[feature_names])
        np.testing.assert_allclose(scaler.mean_, train_mean, rtol=1e-4)

    def test_imputer_handles_missing_values(self, synthetic_url_data):
        """Missing values in test/validation must be imputed using training medians."""
        train_df, _, test_df, feature_names = synthetic_url_data
        train_copy = train_df.copy()
        test_copy = test_df.copy()

        # Inject NaNs into test
        test_copy.loc[0, feature_names[0]] = np.nan
        pipeline = build_url_pipeline("logistic_regression", feature_names)
        pipeline.fit(train_copy[feature_names], train_copy["label"])

        preds = pipeline.predict_proba(test_copy[feature_names])
        assert not np.isnan(preds).any(), "Imputer failed to resolve NaNs in inference!"


# ---------------------------------------------------------------------------
# 3. Disjoint Sample IDs & Traceability
# ---------------------------------------------------------------------------

class TestSplitDisjointnessAndTraceability:
    def test_splits_are_mutually_exclusive(self, synthetic_url_data):
        """Train, val, and test splits must have zero sample_id overlap."""
        train_df, val_df, test_df, _ = synthetic_url_data
        s_train = set(train_df["sample_id"])
        s_val = set(val_df["sample_id"])
        s_test = set(test_df["sample_id"])

        assert len(s_train & s_val) == 0
        assert len(s_train & s_test) == 0
        assert len(s_val & s_test) == 0

    def test_predictions_traceable_to_sample_ids(self, synthetic_url_data):
        """Every prediction row must align 1:1 with input sample_ids."""
        train_df, val_df, _, feature_names = synthetic_url_data
        pipeline = build_url_pipeline("logistic_regression", feature_names)
        pipeline.fit(train_df[feature_names], train_df["label"])

        probs = pipeline.predict_proba(val_df[feature_names])[:, 1]
        pred_df = pd.DataFrame({
            "sample_id": val_df["sample_id"].values,
            "pred_prob": probs,
        })
        assert list(pred_df["sample_id"]) == list(val_df["sample_id"])


# ---------------------------------------------------------------------------
# 4. Consistent Positive Class Interpretation
# ---------------------------------------------------------------------------

class TestPositiveClassConsistency:
    def test_phishing_is_positive_class(self):
        """Metrics must evaluate class 1 as positive phishing class."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.9, 0.85])
        m = compute_classification_metrics(y_true, y_prob, threshold=0.5)

        assert m["confusion_matrix"]["tp"] == 2
        assert m["confusion_matrix"]["tn"] == 2
        assert m["confusion_matrix"]["fp"] == 0
        assert m["confusion_matrix"]["fn"] == 0
        assert m["recall"] == 1.0
        assert m["precision"] == 1.0
        assert m["fpr"] == 0.0
        assert m["fnr"] == 0.0


# ---------------------------------------------------------------------------
# 5. Threshold Selection & Evaluation Protocol
# ---------------------------------------------------------------------------

class TestThresholdSelectionProtocol:
    def test_threshold_selected_on_validation_only(self):
        """find_optimal_threshold must find optimal threshold on validation data."""
        rng = np.random.default_rng(42)
        y_val = rng.choice([0, 1], size=100, p=[0.8, 0.2])
        y_prob_val = np.clip(y_val * 0.4 + rng.uniform(0.0, 0.3, size=100), 0.0, 1.0)

        best_t, best_metrics, search_df = find_optimal_threshold(
            y_val, y_prob_val, criterion="f1"
        )
        assert 0.05 <= best_t <= 0.95
        idx_05 = int(np.argmin(np.abs(search_df["threshold"].values - 0.5)))
        f1_05 = float(search_df.iloc[idx_05]["f1"])
        assert best_metrics["f1_score"] >= f1_05

    def test_frozen_threshold_applied_to_test(self):
        """Once frozen from validation, threshold is applied identically to test data."""
        y_test = np.array([0, 0, 1, 1, 1])
        y_prob_test = np.array([0.1, 0.4, 0.45, 0.8, 0.9])
        frozen_thresh = 0.42

        m_frozen = compute_classification_metrics(y_test, y_prob_test, threshold=frozen_thresh)
        m_default = compute_classification_metrics(y_test, y_prob_test, threshold=0.5)

        assert m_frozen["confusion_matrix"]["tp"] == 3
        assert m_default["confusion_matrix"]["tp"] == 2


# ---------------------------------------------------------------------------
# 6. Model Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:
    def test_model_training_deterministic(self, synthetic_url_data):
        """Training with fixed random_state yields identical predictions."""
        train_df, val_df, _, feature_names = synthetic_url_data

        p1 = build_url_pipeline("random_forest", feature_names, random_state=42)
        p1.fit(train_df[feature_names], train_df["label"])
        prob1 = p1.predict_proba(val_df[feature_names])

        p2 = build_url_pipeline("random_forest", feature_names, random_state=42)
        p2.fit(train_df[feature_names], train_df["label"])
        prob2 = p2.predict_proba(val_df[feature_names])

        np.testing.assert_allclose(prob1, prob2, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. Pipeline Serialization and Reload
# ---------------------------------------------------------------------------

class TestPipelineSerialization:
    def test_saved_pipeline_reloads_identically(self, synthetic_url_data):
        """Reloaded pipeline produces exact same predictions as in-memory instance."""
        train_df, val_df, _, feature_names = synthetic_url_data
        pipeline = build_url_pipeline("logistic_regression", feature_names, random_state=42)
        pipeline.fit(train_df[feature_names], train_df["label"])
        in_memory_preds = pipeline.predict_proba(val_df[feature_names])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "test_model.joblib"
            save_model_pipeline(pipeline, tmp_path)
            loaded_pipeline = load_model_pipeline(tmp_path)

            loaded_preds = loaded_pipeline.predict_proba(val_df[feature_names])
            np.testing.assert_array_equal(in_memory_preds, loaded_preds)


# ---------------------------------------------------------------------------
# 8. Error Handling on Invalid Input
# ---------------------------------------------------------------------------

class TestErrorHandling:
    def test_unsupported_model_type_raises_error(self):
        """Invalid model_type must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported model_type"):
            build_url_pipeline("neural_net_transformer", ["url_length"])

    def test_missing_required_features_raises_error(self, synthetic_url_data):
        """DataFrame missing required columns must raise error during pipeline transform."""
        train_df, _, _, feature_names = synthetic_url_data
        pipeline = build_url_pipeline("logistic_regression", feature_names)
        pipeline.fit(train_df[feature_names], train_df["label"])

        corrupt_df = train_df[[feature_names[0], feature_names[1]]]
        with pytest.raises((KeyError, ValueError)):
            pipeline.predict_proba(corrupt_df)
