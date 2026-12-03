"""
tests/test_risk_policy.py
-------------------------
Unit and integration tests for Phase 8 Risk Scoring and Offline Response Policy Simulation.
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.risk_scoring.scorer import (
    EvidenceQuality,
    RiskScoreRecord,
    RiskScorer,
)
from src.risk_scoring.policy import (
    PolicyConfiguration,
    PolicyDecision,
    PolicyOutcome,
    ResponsePolicy,
)
from src.risk_scoring.simulator import (
    EnterpriseCostMatrix,
    OfflineResponseSimulator,
    PolicyEvaluationSummary,
)


# ---------------------------------------------------------------------------
# 1. Scorer & Validation Tests
# ---------------------------------------------------------------------------

def test_risk_score_conversion_and_bounds():
    """Verify that risk score is exactly 100 * fused_probability in [0, 100]."""
    scorer = RiskScorer()
    rec = scorer.compute_sample_risk(
        sample_id="test_1",
        p_fused=0.75,
        p_url=0.80,
        p_html=0.70,
        p_vis=0.7166666666666667,
    )
    assert rec.is_valid
    assert rec.evidence_quality == EvidenceQuality.COMPLETE
    assert math.isclose(rec.risk_score, 75.0, abs_tol=1e-5)
    assert rec.sample_id == "test_1"


def test_invalid_and_out_of_range_probabilities():
    """Verify that negative, >1.0, NaN, and Inf probabilities are rejected."""
    scorer = RiskScorer()

    # Out of range fused
    rec_neg = scorer.compute_sample_risk("s_neg", -0.05, 0.1, 0.1, 0.1)
    assert not rec_neg.is_valid

    rec_high = scorer.compute_sample_risk("s_high", 1.25, 0.5, 0.5, 0.5)
    assert not rec_high.is_valid

    rec_nan = scorer.compute_sample_risk("s_nan", float("nan"), 0.5, 0.5, 0.5)
    assert not rec_nan.is_valid
    assert math.isnan(rec_nan.risk_score)

    rec_inf = scorer.compute_sample_risk("s_inf", float("inf"), 0.5, 0.5, 0.5)
    assert not rec_inf.is_valid


def test_missing_modality_never_silently_zero():
    """Verify that missing modality inputs route to MISSING_MODALITY, never silently zero."""
    scorer = RiskScorer()

    # URL missing
    rec_no_url = scorer.compute_sample_risk("s_no_u", 0.5, None, 0.5, 0.5)
    assert not rec_no_url.is_valid
    assert rec_no_url.evidence_quality == EvidenceQuality.MISSING_MODALITY
    assert "ERR_MISSING_MODALITY_URL" in rec_no_url.reason_codes

    # HTML missing
    rec_no_html = scorer.compute_sample_risk("s_no_h", 0.5, 0.5, None, 0.5)
    assert not rec_no_html.is_valid
    assert rec_no_html.evidence_quality == EvidenceQuality.MISSING_MODALITY

    # Visual missing (NaN)
    rec_nan_vis = scorer.compute_sample_risk("s_nan_v", 0.5, 0.5, 0.5, float("nan"))
    assert not rec_nan_vis.is_valid
    assert rec_nan_vis.evidence_quality == EvidenceQuality.MISSING_MODALITY


def test_fusion_arithmetic_conservation():
    """Verify that arithmetic mismatch between fused score and weighted sum is caught."""
    scorer = RiskScorer(weights={"url": 0.45, "html": 0.25, "visual": 0.30})

    # Expected: 0.45*0.90 + 0.25*0.80 + 0.30*0.70 = 0.405 + 0.200 + 0.210 = 0.815
    # Fused provided: 0.500 (mismatch > 1e-4)
    rec_mismatch = scorer.compute_sample_risk("s_bad_sum", 0.50, 0.90, 0.80, 0.70)
    assert not rec_mismatch.is_valid
    assert rec_mismatch.evidence_quality == EvidenceQuality.ARITHMETIC_MISMATCH
    assert "ERR_ARITHMETIC_MISMATCH" in rec_mismatch.reason_codes

    # Correct arithmetic
    rec_correct = scorer.compute_sample_risk("s_good_sum", 0.815, 0.90, 0.80, 0.70)
    assert rec_correct.is_valid
    assert rec_correct.evidence_quality == EvidenceQuality.COMPLETE


# ---------------------------------------------------------------------------
# 2. Policy Engine & Boundary Tests
# ---------------------------------------------------------------------------

def test_policy_threshold_boundaries():
    """Verify exact threshold boundary outcomes: ALLOW, WARN, SIMULATE_BLOCK."""
    config = PolicyConfiguration(warning_threshold=0.20, block_threshold=0.60)
    policy = ResponsePolicy(config)
    scorer = RiskScorer()

    # 1. ALLOW (< 0.20)
    rec_allow = scorer.compute_sample_risk("s_allow", 0.199, 0.199, 0.199, 0.199)
    dec_allow = policy.evaluate_record(rec_allow)
    assert dec_allow.policy_outcome == PolicyOutcome.ALLOW

    # 2. Exact warning threshold -> WARN (>= 0.20)
    rec_warn_edge = scorer.compute_sample_risk("s_warn_edge", 0.20, 0.20, 0.20, 0.20)
    dec_warn_edge = policy.evaluate_record(rec_warn_edge)
    assert dec_warn_edge.policy_outcome == PolicyOutcome.WARN

    # 3. Intermediate WARN
    rec_warn = scorer.compute_sample_risk("s_warn", 0.45, 0.45, 0.45, 0.45)
    dec_warn = policy.evaluate_record(rec_warn)
    assert dec_warn.policy_outcome == PolicyOutcome.WARN

    # 4. Exact block threshold -> SIMULATE_BLOCK (>= 0.60)
    rec_block_edge = scorer.compute_sample_risk("s_block_edge", 0.60, 0.60, 0.60, 0.60)
    dec_block_edge = policy.evaluate_record(rec_block_edge)
    assert dec_block_edge.policy_outcome == PolicyOutcome.SIMULATE_BLOCK

    # 5. High SIMULATE_BLOCK
    rec_block = scorer.compute_sample_risk("s_block", 0.95, 0.95, 0.95, 0.95)
    dec_block = policy.evaluate_record(rec_block)
    assert dec_block.policy_outcome == PolicyOutcome.SIMULATE_BLOCK


def test_corrupted_evidence_routes_to_review_required():
    """Ensure that any corrupted or missing modality is routed to REVIEW_REQUIRED, never ALLOW."""
    config = PolicyConfiguration(warning_threshold=0.20, block_threshold=0.60)
    policy = ResponsePolicy(config)
    scorer = RiskScorer()

    # Missing visual input on a low-score sample (would otherwise be ALLOW)
    rec_missing = scorer.compute_sample_risk("s_corrupt", 0.05, 0.05, 0.05, None)
    dec_missing = policy.evaluate_record(rec_missing)
    assert dec_missing.policy_outcome == PolicyOutcome.REVIEW_REQUIRED
    assert dec_missing.policy_outcome != PolicyOutcome.ALLOW
    assert "DECISION_REVIEW_REQUIRED" in dec_missing.reason_codes


def test_policy_config_serialization(tmp_path):
    """Test JSON serialization and reloading of PolicyConfiguration."""
    cfg = PolicyConfiguration(warning_threshold=0.18, block_threshold=0.62, policy_version="v_test")
    p = tmp_path / "policy_config.json"
    cfg.save_json(p)

    loaded = PolicyConfiguration.load_json(p)
    assert math.isclose(loaded.warning_threshold, 0.18)
    assert math.isclose(loaded.block_threshold, 0.62)
    assert loaded.policy_version == "v_test"
    assert loaded.is_simulation is True


# ---------------------------------------------------------------------------
# 3. Offline Simulator & Evaluation Tests
# ---------------------------------------------------------------------------

def test_label_separation_in_simulation():
    """Verify that decisions are produced purely from scores without labels."""
    sim = OfflineResponseSimulator()
    config = PolicyConfiguration(warning_threshold=0.25, block_threshold=0.65)

    sids = ["s1", "s2", "s3"]
    p_fused = [0.10, 0.40, 0.80]
    p_url = [0.10, 0.40, 0.80]
    p_html = [0.10, 0.40, 0.80]
    p_vis = [0.10, 0.40, 0.80]

    # simulate_decisions does not take labels
    decisions = sim.simulate_decisions(
        sample_ids=sids,
        p_fused=p_fused,
        p_url=p_url,
        p_html=p_html,
        p_vis=p_vis,
        config=config,
    )
    assert len(decisions) == 3
    assert decisions[0].policy_outcome == PolicyOutcome.ALLOW
    assert decisions[1].policy_outcome == PolicyOutcome.WARN
    assert decisions[2].policy_outcome == PolicyOutcome.SIMULATE_BLOCK
    assert all(d.is_simulation for d in decisions)

    # Post-hoc evaluation joins labels
    summary = sim.evaluate_offline(decisions, labels=[0, 1, 1])
    assert summary.total_samples == 3
    assert summary.n_legitimate == 1
    assert summary.n_phishing == 2
    assert summary.phishing_captured_count == 2
    assert summary.phishing_missed_count == 0


def test_outcome_count_conservation():
    """Verify that total outcome counts strictly sum to sample size across both classes."""
    sim = OfflineResponseSimulator()
    config = PolicyConfiguration(warning_threshold=0.25, block_threshold=0.65)

    sids = [f"s_{i}" for i in range(8)]
    # 4 benign, 4 phish
    p = [0.05, 0.30, 0.70, 0.15, 0.10, 0.40, 0.85, 0.90]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]

    decisions = sim.simulate_decisions(sids, p, p, p, p, config=config)
    summary = sim.evaluate_offline(decisions, labels)

    t_df = summary.outcome_table
    assert t_df["total_count"].sum() == 8
    assert t_df["phishing_count"].sum() == 4
    assert t_df["legitimate_count"].sum() == 4


def test_probability_calibration_metrics():
    """Test probability calibration calculation (Brier, Log loss, ECE)."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.15, 0.25, 0.8, 0.85, 0.9, 0.75])

    calib = OfflineResponseSimulator.evaluate_probability_calibration(y_true, y_prob, n_bins=5)
    assert "brier_score" in calib
    assert "log_loss" in calib
    assert "expected_calibration_error" in calib
    assert calib["brier_score"] < calib["brier_score_prevalence_baseline"]


def test_validation_only_threshold_optimization():
    """Verify threshold search operates on validation data and respects boundary constraints."""
    sim = OfflineResponseSimulator()
    p_val = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 0.90])
    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    res = sim.optimize_thresholds_on_validation(
        p_val=p_val,
        y_val=y_val,
        reference_threshold=0.38999999999999996,
        n_grid_steps=10,
    )
    cfg = res["selected_config"]
    assert 0.05 <= cfg.warning_threshold < 0.39
    assert 0.39 < cfg.block_threshold <= 0.90
    assert res["min_validation_cost"] >= 0.0
