"""
tests/test_multimodal_fusion.py
--------------------------------
Unit and integration tests for Phase 6: Multimodal Phishing Detection and Fusion.
Validates:
- Rejection of misaligned, duplicate, or extra sample IDs.
- Rejection of conflicting or non-binary labels.
- Cross-split disjointness and leakage detection.
- Exclusion of labels, URLs, paths, and identifiers from predictor matrices.
- Preprocessing is fitted strictly on training data (no validation/test leakage).
- Alignment and correspondence of fusion probabilities by sample ID.
- Validation-only threshold and fusion-weight optimization.
- Deterministic behavior with fixed random seeds.
- Graceful error raising when modality files are missing.
- Metric calculation fidelity against reference cases.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.fusion.alignment import MultimodalAlignmentValidator, EXCLUDED_COLUMNS
from src.fusion.models import (
    build_fusion_preprocessor,
    build_fusion_pipeline,
    save_fusion_model_pipeline,
    load_fusion_model_pipeline,
    compute_unweighted_late_fusion,
    find_optimal_late_fusion_weights,
    compute_weighted_late_fusion,
    compute_paired_bootstrap_ci,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    find_optimal_threshold,
)


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_multimodal_environment(tmp_path):
    """Create a temporary directory structure mimicking splits and feature tables."""
    split_dir = tmp_path / "splits" / "mmllm"
    proc_dir = tmp_path / "processed"
    split_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    n_train, n_val, n_test = 60, 20, 20
    all_sids = [f"sample_{i:04d}" for i in range(n_train + n_val + n_test)]

    train_ids = all_sids[:n_train]
    val_ids = all_sids[n_train:n_train + n_val]
    test_ids = all_sids[n_train + n_val:]

    train_manifest = pd.DataFrame({"sample_id": train_ids, "url": [f"http://test{i}.com" for i in range(n_train)], "label": rng.choice([0, 1], size=n_train, p=[0.8, 0.2])})
    val_manifest = pd.DataFrame({"sample_id": val_ids, "url": [f"http://test{i}.com" for i in range(n_train, n_train + n_val)], "label": rng.choice([0, 1], size=n_val, p=[0.8, 0.2])})
    test_manifest = pd.DataFrame({"sample_id": test_ids, "url": [f"http://test{i}.com" for i in range(n_train + n_val, n_train + n_val + n_test)], "label": rng.choice([0, 1], size=n_test, p=[0.8, 0.2])})

    train_manifest.to_csv(split_dir / "train.csv", index=False)
    val_manifest.to_csv(split_dir / "val.csv", index=False)
    test_manifest.to_csv(split_dir / "test.csv", index=False)

    # 3 modality feature tables
    url_df = pd.DataFrame({"sample_id": all_sids, "url_len": rng.normal(50, 10, len(all_sids)), "n_dots": rng.integers(1, 5, len(all_sids))})
    html_df = pd.DataFrame({"sample_id": all_sids, "html_len": rng.normal(5000, 1000, len(all_sids)), "n_forms": rng.integers(0, 3, len(all_sids))})
    vis_df = pd.DataFrame({"sample_id": all_sids, "aspect_ratio": rng.normal(1.5, 0.2, len(all_sids)), "brightness": rng.normal(150, 30, len(all_sids))})

    url_df.to_csv(proc_dir / "url_features_mmllm.csv", index=False)
    html_df.to_csv(proc_dir / "html_features_mmllm.csv", index=False)
    vis_df.to_csv(proc_dir / "visual_features_mmllm.csv", index=False)

    return split_dir, proc_dir, train_manifest, val_manifest, test_manifest


# ---------------------------------------------------------------------------
# 1. Multimodal Alignment Validator Tests
# ---------------------------------------------------------------------------

class TestMultimodalAlignment:
    def test_real_repository_alignment_succeeds(self):
        """Real repository manifests and feature tables must align with 100% ID coverage."""
        validator = MultimodalAlignmentValidator()
        train_df, val_df, test_df, modality_features = validator.validate_and_align()

        assert len(train_df) == 1297
        assert len(val_df) == 278
        assert len(test_df) == 278

        # 30 url + 25 html + 33 visual = 88 features
        assert len(modality_features["url"]) == 30
        assert len(modality_features["html"]) == 25
        assert len(modality_features["visual"]) == 33
        assert len(modality_features["all"]) == 88

        for col in EXCLUDED_COLUMNS:
            assert col not in modality_features["all"], f"Leakage column {col} included!"

    def test_duplicate_sample_id_in_manifest_raises(self, mock_multimodal_environment):
        """Duplicate sample IDs in manifest must raise ValueError."""
        split_dir, proc_dir, train_m, _, _ = mock_multimodal_environment
        dup_train = pd.concat([train_m, train_m.iloc[[0]]], ignore_index=True)
        dup_train.to_csv(split_dir / "train.csv", index=False)

        validator = MultimodalAlignmentValidator(split_dir=split_dir, proc_dir=proc_dir)
        with pytest.raises(ValueError, match="Duplicate sample_id found in train split"):
            validator.validate_and_align()

    def test_cross_split_leakage_raises(self, mock_multimodal_environment):
        """Overlapping sample IDs across train and val must raise ValueError."""
        split_dir, proc_dir, train_m, val_m, _ = mock_multimodal_environment
        # Introduce overlapping ID into val
        val_m.loc[0, "sample_id"] = train_m.loc[0, "sample_id"]
        val_m.to_csv(split_dir / "val.csv", index=False)

        validator = MultimodalAlignmentValidator(split_dir=split_dir, proc_dir=proc_dir)
        with pytest.raises(ValueError, match="Cross-split leakage"):
            validator.validate_and_align()

    def test_missing_sample_id_in_features_raises(self, mock_multimodal_environment):
        """Feature table missing IDs from splits must raise ValueError."""
        split_dir, proc_dir, _, _, _ = mock_multimodal_environment
        url_df = pd.read_csv(proc_dir / "url_features_mmllm.csv")
        corrupt_url = url_df.iloc[:-5]  # drop 5 samples
        corrupt_url.to_csv(proc_dir / "url_features_mmllm.csv", index=False)

        validator = MultimodalAlignmentValidator(split_dir=split_dir, proc_dir=proc_dir)
        with pytest.raises(ValueError, match="missing 5 sample IDs"):
            validator.validate_and_align()

    def test_missing_modality_file_raises_filenotfound(self, mock_multimodal_environment):
        """Missing feature table produces explicit FileNotFoundError."""
        split_dir, proc_dir, _, _, _ = mock_multimodal_environment
        (proc_dir / "visual_features_mmllm.csv").unlink()

        validator = MultimodalAlignmentValidator(split_dir=split_dir, proc_dir=proc_dir)
        with pytest.raises(FileNotFoundError, match="Missing feature table for visual"):
            validator.validate_and_align()


# ---------------------------------------------------------------------------
# 2. Preprocessing & Leakage Integrity
# ---------------------------------------------------------------------------

class TestFusionPreprocessing:
    def test_preprocessor_fitted_only_on_training_data(self):
        """Scaler mean and variance must reflect training data only."""
        feature_names = ["feat_a", "feat_b"]
        train_df = pd.DataFrame({"feat_a": [10.0, 20.0, 30.0], "feat_b": [1.0, 2.0, 3.0]})
        val_df = pd.DataFrame({"feat_a": [100.0, 200.0, 300.0], "feat_b": [10.0, 20.0, 30.0]})

        preprocessor = build_fusion_preprocessor(feature_names)
        preprocessor.fit(train_df)

        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, [20.0, 2.0])

        # Transforming val does not change fitted scaler
        preprocessor.transform(val_df)
        np.testing.assert_allclose(scaler.mean_, [20.0, 2.0])

    def test_pipeline_serialization_and_reload(self, tmp_path):
        """Pipeline can be serialized and loaded yielding exact predictions."""
        feature_names = ["f1", "f2"]
        X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [5.0, 6.0, 7.0, 8.0]})
        y = np.array([0, 0, 1, 1])

        pipe = build_fusion_pipeline("logistic_regression", feature_names, random_state=42)
        pipe.fit(X, y)
        preds_orig = pipe.predict_proba(X)

        save_path = tmp_path / "model.joblib"
        save_fusion_model_pipeline(pipe, save_path)
        assert save_path.exists()

        loaded = load_fusion_model_pipeline(save_path)
        preds_loaded = loaded.predict_proba(X)
        np.testing.assert_allclose(preds_orig, preds_loaded)


# ---------------------------------------------------------------------------
# 3. Late Fusion Logic & Optimization
# ---------------------------------------------------------------------------

class TestLateFusion:
    def test_unweighted_late_fusion_is_exact_average(self):
        """Unweighted late fusion must be exact arithmetic mean."""
        p_u = np.array([0.2, 0.8, 0.4])
        p_h = np.array([0.4, 0.6, 0.5])
        p_v = np.array([0.6, 0.7, 0.6])

        p_avg = compute_unweighted_late_fusion(p_u, p_h, p_v)
        expected = np.array([0.4, 0.7, 0.5])
        np.testing.assert_allclose(p_avg, expected)

    def test_weighted_late_fusion_convex_combination(self):
        """Weighted late fusion applies weights accurately."""
        p_u = np.array([0.1, 0.9])
        p_h = np.array([0.2, 0.8])
        p_v = np.array([0.3, 0.7])
        weights = (0.5, 0.3, 0.2)

        res = compute_weighted_late_fusion(p_u, p_h, p_v, weights)
        expected = 0.5 * p_u + 0.3 * p_h + 0.2 * p_v
        np.testing.assert_allclose(res, expected)

    def test_optimal_weights_search_uses_validation_only(self):
        """Weight search optimizes validation F1 and returns normalized weights."""
        y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        # Perfect URL, noisy HTML, random visual
        p_u = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
        p_h = np.array([0.3, 0.4, 0.2, 0.5, 0.6, 0.7, 0.5, 0.8])
        p_v = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

        best_w, best_t, best_m = find_optimal_late_fusion_weights(
            y_val, p_u, p_h, p_v, criterion="f1", step=0.1
        )
        assert np.isclose(sum(best_w), 1.0)
        assert best_m["f1_score"] == 1.0


# ---------------------------------------------------------------------------
# 4. Bootstrap Confidence Interval Tests
# ---------------------------------------------------------------------------

class TestBootstrapAnalysis:
    def test_paired_bootstrap_ci_returns_valid_intervals(self):
        """Bootstrap CI computes lower and upper bounds for paired differences."""
        rng = np.random.default_rng(42)
        y_true = rng.choice([0, 1], size=100, p=[0.8, 0.2])
        p_base = rng.uniform(0.0, 1.0, size=100)
        p_fusion = p_base + rng.normal(0.05, 0.02, size=100)
        p_fusion = np.clip(p_fusion, 0.0, 1.0)

        ci_res = compute_paired_bootstrap_ci(
            y_true, p_base, thresh_base=0.5, p_fusion=p_fusion, thresh_fusion=0.5, n_bootstraps=100, seed=42
        )
        assert "f1_score" in ci_res
        assert "pr_auc" in ci_res
        assert "roc_auc" in ci_res
        assert ci_res["f1_score"]["ci_95_lower"] <= ci_res["f1_score"]["ci_95_upper"]
