"""
Unit and scientific regression tests for the Unified Inference Engine.
Verifies exact agreement with frozen Phase 4-8 research artifacts.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings
from backend.app.inference.predictor import (
    UnifiedPhishingPredictor,
    validate_submitted_url,
)
from backend.app.inference.registry import ModelRegistry
from backend.app.inference.visual_features import extract_classical_visual_features
from src.fusion.models import compute_weighted_late_fusion
from src.vision.models import VISUAL_FEATURE_SCHEMA


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    settings = Settings(project_root=PROJECT_ROOT)
    return ModelRegistry.load(settings)


@pytest.fixture(scope="module")
def predictor(registry: ModelRegistry) -> UnifiedPhishingPredictor:
    return UnifiedPhishingPredictor(registry)


def _make_png_bytes(width: int = 400, height: int = 300, color=(240, 244, 248)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_registry_loads_all_primary_models_and_explainers(registry: ModelRegistry):
    assert registry.is_ready is True
    assert registry.startup_errors == []
    for key in ("url", "html", "visual", "early_fusion"):
        assert key in registry.pipelines
        assert registry.metadata[key].loading_status == "loaded"
        assert len(registry.metadata[key].expected_features) > 0

    assert len(registry.metadata["url"].expected_features) == 30
    assert len(registry.metadata["html"].expected_features) == 25
    assert len(registry.metadata["visual"].expected_features) == 33
    assert len(registry.metadata["early_fusion"].expected_features) == 88

    for mod in ("url", "html", "visual"):
        assert mod in registry.explainers, f"Missing explainer for {mod}: {registry.explainer_errors}"


def test_url_validation_rejects_invalid_and_unsafe_inputs():
    assert validate_submitted_url("https://example.com/login") == "https://example.com/login"
    assert validate_submitted_url("example.com/path") == "example.com/path"

    for bad in [
        "",
        "   ",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/html,<script>alert(1)</script>",
        "https://example.com/has space",
        "https://example.com/\nnewline",
        "https://" + ("a" * 2100) + ".com",
    ]:
        with pytest.raises(ValueError):
            validate_submitted_url(bad)


def test_visual_feature_extractor_schema_and_validation():
    png_bytes = _make_png_bytes(320, 240)
    feats, meta = extract_classical_visual_features(png_bytes)
    assert set(feats.keys()) == set(VISUAL_FEATURE_SCHEMA.keys())
    assert meta["width"] == 320
    assert meta["height"] == 240

    with pytest.raises(ValueError):
        extract_classical_visual_features(b"not-an-image")


def test_url_only_analysis_returns_review_required(predictor: UnifiedPhishingPredictor):
    res = predictor.predict(url="https://secure-login-example.com/auth/verify?id=12345")
    assert res.analysis_mode == "url_only"
    assert res.fusion_available is False
    assert res.fusion_score is None
    assert res.risk_score is None
    assert res.decision == "REVIEW_REQUIRED"
    assert res.evidence_quality == "MISSING_MODALITY"
    assert res.modalities["url"].available is True
    assert 0.0 <= float(res.modalities["url"].score) <= 1.0
    assert res.modalities["url"].explanation_available is True
    assert len(res.modalities["url"].explanations) > 0
    assert res.modalities["html"].available is False
    assert res.modalities["visual"].available is False


def test_partial_multimodal_never_fabricates_fusion(predictor: UnifiedPhishingPredictor):
    html_doc = "<html><head><title>Login</title></head><body><form><input type='password'/></form></body></html>"
    res_uh = predictor.predict(url="https://example.com/login", html_content=html_doc)
    assert res_uh.analysis_mode == "partial_multimodal"
    assert res_uh.fusion_available is False
    assert res_uh.fusion_score is None
    assert res_uh.decision == "REVIEW_REQUIRED"
    assert res_uh.modalities["url"].available is True
    assert res_uh.modalities["html"].available is True
    assert res_uh.modalities["visual"].available is False

    png_bytes = _make_png_bytes()
    res_uv = predictor.predict(url="https://example.com/login", screenshot_bytes=png_bytes)
    assert res_uv.analysis_mode == "partial_multimodal"
    assert res_uv.fusion_available is False
    assert res_uv.decision == "REVIEW_REQUIRED"
    assert res_uv.modalities["url"].available is True
    assert res_uv.modalities["html"].available is False
    assert res_uv.modalities["visual"].available is True


def test_full_multimodal_analysis_conservation_and_policy(predictor: UnifiedPhishingPredictor):
    html_doc = "<html><head><title>Account Portal</title></head><body><button>Sign In</button></body></html>"
    png_bytes = _make_png_bytes(1280, 720, (250, 250, 250))

    res = predictor.predict(
        url="https://portal.example.org/signin",
        html_content=html_doc,
        screenshot_bytes=png_bytes,
    )
    assert res.analysis_mode == "full_multimodal"
    assert res.fusion_available is True
    assert res.fusion_score is not None
    assert res.risk_score is not None
    assert res.decision in {"ALLOW", "WARN", "SIMULATE_BLOCK"}
    assert res.evidence_quality == "COMPLETE"
    assert res.is_simulation is True

    # Verify exact linear conservation C_url + C_html + C_vis == fusion_score
    c_sum = sum(float(v) for v in res.fusion_contributions.values() if v is not None)
    assert np.isclose(c_sum, res.fusion_score, atol=1e-9)
    assert np.isclose(res.risk_score, 100.0 * res.fusion_score, atol=1e-9)

    for mod in ("url", "html", "visual"):
        assert res.modalities[mod].available is True
        assert res.modalities[mod].explanation_available is True
        assert len(res.modalities[mod].explanations) > 0


def test_scientific_regression_against_frozen_mmllm_test_decisions(
    registry: ModelRegistry,
    predictor: UnifiedPhishingPredictor,
):
    """
    Verify that the loaded registry pipelines, feature orderings, late-fusion weights,
    and ResponsePolicy match the frozen Phase 6 & Phase 8 test outputs within 1e-6.
    Also verify live URL feature extraction reproduces stored MMLLM URL probabilities.
    """
    test_split = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "mmllm" / "test.csv").head(15)
    decisions_df = pd.read_csv(PROJECT_ROOT / "experiments" / "risk_policy" / "test_policy_decisions.csv")
    url_feats = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "url_features_mmllm.csv")
    html_feats = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "html_features_mmllm.csv")
    vis_feats = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "visual_features_mmllm.csv")

    merged = (
        test_split[["sample_id", "url"]]
        .merge(decisions_df, on="sample_id", how="inner")
        .merge(url_feats, on="sample_id", how="inner", suffixes=("", "_u"))
        .merge(html_feats, on="sample_id", how="inner", suffixes=("", "_h"))
        .merge(vis_feats, on="sample_id", how="inner", suffixes=("", "_v"))
    )
    assert len(merged) == 15

    url_cols = registry.metadata["url"].expected_features
    html_cols = registry.metadata["html"].expected_features
    vis_cols = registry.metadata["visual"].expected_features

    p_url = registry.pipelines["url"].predict_proba(merged[url_cols])[:, 1]
    p_html = registry.pipelines["html"].predict_proba(merged[html_cols])[:, 1]
    p_vis = registry.pipelines["visual"].predict_proba(merged[vis_cols])[:, 1]

    weights = registry.settings.late_fusion_weights
    p_late = compute_weighted_late_fusion(
        p_url,
        p_html,
        p_vis,
        weights=(weights["url"], weights["html"], weights["visual"]),
    )

    assert np.allclose(p_url, merged["p_url"].to_numpy(), atol=1e-6)
    assert np.allclose(p_html, merged["p_html"].to_numpy(), atol=1e-6)
    assert np.allclose(p_vis, merged["p_vis"].to_numpy(), atol=1e-6)
    assert np.allclose(p_late, merged["fused_phishing_probability"].to_numpy(), atol=1e-6)

    for idx, row in merged.iterrows():
        record = registry.risk_scorer.compute_sample_risk(
            sample_id=str(row["sample_id"]),
            p_fused=float(p_late[idx]),
            p_url=float(p_url[idx]),
            p_html=float(p_html[idx]),
            p_vis=float(p_vis[idx]),
        )
        decision = registry.response_policy.evaluate_record(record)
        assert decision.policy_outcome.value == row["policy_outcome"]
        assert np.isclose(decision.risk_score, float(row["risk_score"]), atol=1e-5)

        # Also verify live URL extraction through UnifiedPhishingPredictor matches frozen p_url
        live_url_res = predictor.predict(url=str(row["url"]))
        assert np.isclose(float(live_url_res.modalities["url"].score), float(row["p_url"]), atol=1e-6)
