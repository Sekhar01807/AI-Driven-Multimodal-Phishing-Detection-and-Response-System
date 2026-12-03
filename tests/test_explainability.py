"""
tests/test_explainability.py
----------------------------
Unit and integration tests for Phase 7 Explainability modules:
1. PipelineShapExplainer initialization, feature names extraction, and error handling.
2. Exact probability reconstruction verification (< 1e-4).
3. Determinism of explanations with fixed random seed.
4. Early fusion modality grouping and percentage calculations.
5. LateFusionExplainer score decomposition arithmetic and weight constraints.
6. Local explanation generation for representative test cases.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.explainability.shap_explainer import (
    PipelineShapExplainer,
    ShapExplanationResult,
)
from src.explainability.late_fusion_explainer import LateFusionExplainer


@pytest.fixture
def synthetic_binary_data():
    """Generates synthetic dataset for testing pipeline explainers."""
    rng = np.random.RandomState(42)
    n_train, n_test, n_feats = 150, 40, 5
    feature_names = [f"feat_{i}" for i in range(n_feats)]

    X_train_raw = rng.randn(n_train, n_feats)
    # Target correlated with feat_0 and feat_1
    y_train = ((X_train_raw[:, 0] + X_train_raw[:, 1] > 0.3)).astype(int)

    X_test_raw = rng.randn(n_test, n_feats)
    y_test = ((X_test_raw[:, 0] + X_test_raw[:, 1] > 0.3)).astype(int)

    train_df = pd.DataFrame(X_train_raw, columns=feature_names)
    test_df = pd.DataFrame(X_test_raw, columns=feature_names)
    sample_ids = [f"sample_{i:03d}" for i in range(n_test)]

    return train_df, y_train, test_df, y_test, feature_names, sample_ids


def test_pipeline_shap_explainer_rf(synthetic_binary_data):
    """Test PipelineShapExplainer with RandomForestClassifier."""
    train_df, y_train, test_df, _, feature_names, sample_ids = synthetic_binary_data

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), feature_names)
        ]
    )
    clf = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(train_df, y_train)

    explainer = PipelineShapExplainer(
        pipeline=pipeline,
        model_name="rf_test",
        feature_names=feature_names,
    )

    result = explainer.explain(test_df, sample_ids=sample_ids)

    assert isinstance(result, ShapExplanationResult)
    assert result.shap_values.shape == (len(test_df), len(feature_names))
    assert result.base_values.shape == (len(test_df),)
    assert result.feature_names == feature_names
    assert result.sample_ids == sample_ids
    assert result.max_reconstruction_error < 1e-4

    # Verify global feature importance
    importance_df = explainer.get_global_importance(result)
    assert len(importance_df) == len(feature_names)
    assert list(importance_df.columns) == ["rank", "feature", "mean_abs_shap", "mean_signed_shap"]
    assert importance_df["mean_abs_shap"].iloc[0] >= importance_df["mean_abs_shap"].iloc[-1]

    # Verify local explanation
    local = explainer.get_local_explanation(result, idx=0, top_k=2)
    assert local["sample_id"] == sample_ids[0]
    assert "top_positive_features" in local
    assert "top_negative_features" in local
    assert len(local["top_positive_features"]) <= 2


def test_pipeline_shap_explainer_xgb(synthetic_binary_data):
    """Test PipelineShapExplainer with XGBClassifier and background reference."""
    train_df, y_train, test_df, _, feature_names, sample_ids = synthetic_binary_data

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), feature_names)
        ]
    )
    clf = XGBClassifier(n_estimators=20, max_depth=3, random_state=42, eval_metric="logloss")
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(train_df, y_train)

    # Missing background data should raise ValueError for XGBoost probability
    with pytest.raises(ValueError, match="Background data from training set is required"):
        PipelineShapExplainer(pipeline=pipeline, model_name="xgb_test", background_data=None)

    explainer = PipelineShapExplainer(
        pipeline=pipeline,
        model_name="xgb_test",
        feature_names=feature_names,
        background_data=train_df,
        n_background_samples=50,
        random_state=42,
    )

    result = explainer.explain(test_df, sample_ids=sample_ids)

    assert result.shap_values.shape == (len(test_df), len(feature_names))
    # Check exact probability reconstruction
    assert result.max_reconstruction_error < 1e-4


def test_pipeline_shap_explainer_determinism(synthetic_binary_data):
    """Ensure identical inputs produce identical SHAP values."""
    train_df, y_train, test_df, _, feature_names, _ = synthetic_binary_data

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), feature_names)
        ]
    )
    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(train_df, y_train)

    expl1 = PipelineShapExplainer(pipeline, "det_test", feature_names)
    expl2 = PipelineShapExplainer(pipeline, "det_test", feature_names)

    res1 = expl1.explain(test_df.iloc[:5])
    res2 = expl2.explain(test_df.iloc[:5])

    np.testing.assert_allclose(res1.shap_values, res2.shap_values, atol=1e-12)


def test_modality_importance_grouping():
    """Test modality attribution aggregation for early fusion."""
    global_df = pd.DataFrame({
        "rank": [1, 2, 3, 4, 5],
        "feature": ["url_len", "html_tags", "vis_bright", "url_dots", "html_scripts"],
        "mean_abs_shap": [0.4, 0.3, 0.2, 0.1, 0.05],
        "mean_signed_shap": [0.3, 0.2, 0.1, 0.05, 0.02],
    })

    modality_features = {
        "url": ["url_len", "url_dots"],
        "html": ["html_tags", "html_scripts"],
        "visual": ["vis_bright"],
        "all": ["url_len", "html_tags", "vis_bright", "url_dots", "html_scripts"],
    }

    mod_summary = PipelineShapExplainer.get_modality_importance(global_df, modality_features)

    assert len(mod_summary) == 3
    assert set(mod_summary["modality"]) == {"url", "html", "visual"}
    # Percentage shares must sum to 100%
    assert abs(mod_summary["percentage_share"].sum() - 100.0) < 1e-5
    # url: (0.4 + 0.1) = 0.5; html: (0.3 + 0.05) = 0.35; vis: 0.2 -> total = 1.05
    assert abs(mod_summary.loc[mod_summary["modality"] == "url", "total_mean_abs_shap"].iloc[0] - 0.5) < 1e-6


def test_late_fusion_explainer_validation():
    """Test LateFusionExplainer constraints and arithmetic."""
    # Invalid weights sum
    with pytest.raises(ValueError, match="must sum to 1.0"):
        LateFusionExplainer(weights={"url": 0.5, "html": 0.5, "visual": 0.5})

    explainer = LateFusionExplainer(
        weights={"url": 0.45, "html": 0.25, "visual": 0.30},
        threshold=0.39,
    )

    p_url = [0.80, 0.10, 0.50]
    p_html = [0.60, 0.20, 0.70]
    p_vis = [0.40, 0.05, 0.30]
    sample_ids = ["s1", "s2", "s3"]
    labels = [1, 0, 1]

    df_contrib = explainer.compute_modality_contributions(
        p_url=p_url,
        p_html=p_html,
        p_vis=p_vis,
        sample_ids=sample_ids,
        true_labels=labels,
    )

    assert len(df_contrib) == 3
    # Check exact sum: C_url + C_html + C_vis == p_weighted_late
    for idx, row in df_contrib.iterrows():
        expected_late = 0.45 * row["p_url"] + 0.25 * row["p_html"] + 0.30 * row["p_vis"]
        assert abs(row["p_weighted_late"] - expected_late) < 1e-6
        assert abs((row["c_url"] + row["c_html"] + row["c_vis"]) - row["p_weighted_late"]) < 1e-6

    # Test summary statistics
    summary = explainer.summarize_contributions(df_contrib)
    assert "overall" in summary
    assert "phishing" in summary
    assert "legitimate" in summary
    assert summary["phishing"]["count"] == 2
    assert summary["legitimate"]["count"] == 1

    # Test case explanation
    case_expl = explainer.explain_case(
        sample_id="s1",
        true_label=1,
        p_url=0.80,
        p_html=0.60,
        p_vis=0.40,
        base_explanations={
            "url": {"top_positive_features": [{"feature": "f1", "shap_value": 0.3}]},
        },
    )
    assert case_expl["sample_id"] == "s1"
    assert case_expl["predicted_class"] == "phishing"
    assert case_expl["is_correct"] is True
    assert "level_a_modality_decomposition" in case_expl
    assert "level_b_base_model_attributions" in case_expl
    assert "scientific_caveat" in case_expl


def test_real_model_artifacts_explainability():
    """Integration test: load actual repository models and verify explanations on real test data."""
    from pathlib import Path
    import joblib
    from src.fusion.alignment import MultimodalAlignmentValidator

    root = Path(__file__).resolve().parent.parent
    url_model_path = root / "models" / "url" / "mmllm_xgboost.joblib"
    html_model_path = root / "models" / "html" / "mmllm_random_forest.joblib"
    vis_model_path = root / "models" / "vision" / "mmllm_random_forest.joblib"
    early_model_path = root / "models" / "fusion" / "early_fusion_xgboost.joblib"

    if not (url_model_path.exists() and html_model_path.exists() and vis_model_path.exists() and early_model_path.exists()):
        pytest.skip("Serialized model artifacts not present.")

    validator = MultimodalAlignmentValidator()
    train_df, val_df, test_df, modality_features = validator.validate_and_align()

    # Test sample slice of 10 samples
    test_subset = test_df.iloc[:10]
    sample_ids = test_subset["sample_id"].tolist()

    # 1. URL XGBoost
    pipe_url = joblib.load(url_model_path)
    expl_url = PipelineShapExplainer(
        pipeline=pipe_url,
        model_name="url_xgboost",
        feature_names=modality_features["url"],
        background_data=train_df[modality_features["url"]],
        n_background_samples=50,
    )
    res_url = expl_url.explain(test_subset[modality_features["url"]], sample_ids=sample_ids)
    assert res_url.max_reconstruction_error < 1e-4
    assert res_url.shap_values.shape == (10, 30)

    # 2. HTML RF
    pipe_html = joblib.load(html_model_path)
    expl_html = PipelineShapExplainer(
        pipeline=pipe_html,
        model_name="html_rf",
        feature_names=modality_features["html"],
    )
    res_html = expl_html.explain(test_subset[modality_features["html"]], sample_ids=sample_ids)
    assert res_html.max_reconstruction_error < 1e-4
    assert res_html.shap_values.shape == (10, 25)

    # 3. Vision RF
    pipe_vis = joblib.load(vis_model_path)
    expl_vis = PipelineShapExplainer(
        pipeline=pipe_vis,
        model_name="vis_rf",
        feature_names=modality_features["visual"],
    )
    res_vis = expl_vis.explain(test_subset[modality_features["visual"]], sample_ids=sample_ids)
    assert res_vis.max_reconstruction_error < 1e-4
    assert res_vis.shap_values.shape == (10, 33)

    # 4. Late Fusion Explainer
    late_expl = LateFusionExplainer()
    df_contrib = late_expl.compute_modality_contributions(
        p_url=res_url.predicted_probs,
        p_html=res_html.predicted_probs,
        p_vis=res_vis.predicted_probs,
        sample_ids=sample_ids,
        true_labels=test_subset["label"].to_numpy(),
    )
    assert len(df_contrib) == 10
    assert "p_weighted_late" in df_contrib.columns

