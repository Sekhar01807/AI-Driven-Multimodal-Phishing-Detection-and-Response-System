"""
tests/test_response_policy.py
-----------------------------
Unit and integration tests for Phase 8 Risk Scoring and Incident Response Policy Simulation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.policy.risk_scorer import (
    MultiTierRiskScorer,
    TIER_1_LOW,
    TIER_2_MEDIUM,
    TIER_3_HIGH,
    TIER_4_CRITICAL,
)
from src.policy.response_simulator import (
    EnterpriseCostMatrix,
    PolicyEvaluationResult,
    ResponsePolicySimulator,
)


def test_risk_scorer_threshold_validation():
    """Ensure invalid threshold ordering raises ValueError."""
    with pytest.raises(ValueError, match="Thresholds must satisfy"):
        MultiTierRiskScorer(theta_low=0.40, theta_med=0.30, theta_high=0.70)

    with pytest.raises(ValueError, match="Thresholds must satisfy"):
        MultiTierRiskScorer(theta_low=0.20, theta_med=0.50, theta_high=0.45)


def test_risk_scorer_tier_assignment():
    """Verify exact tier boundaries."""
    scorer = MultiTierRiskScorer(theta_low=0.20, theta_med=0.40, theta_high=0.60)

    assert scorer.assign_tier(0.10).tier_id == TIER_1_LOW.tier_id
    assert scorer.assign_tier(0.20).tier_id == TIER_2_MEDIUM.tier_id
    assert scorer.assign_tier(0.35).tier_id == TIER_2_MEDIUM.tier_id
    assert scorer.assign_tier(0.40).tier_id == TIER_3_HIGH.tier_id
    assert scorer.assign_tier(0.55).tier_id == TIER_3_HIGH.tier_id
    assert scorer.assign_tier(0.60).tier_id == TIER_4_CRITICAL.tier_id
    assert scorer.assign_tier(0.95).tier_id == TIER_4_CRITICAL.tier_id


def test_cross_modal_agreement_and_anomaly_flags():
    """Test modal consensus scoring and disagreement flag triggers."""
    scorer = MultiTierRiskScorer(theta_low=0.20, theta_med=0.40, theta_high=0.60, disagreement_threshold=0.25)

    p_fused = [0.15, 0.45, 0.75]
    p_url = [0.10, 0.85, 0.20]  # sample 1: concordant; sample 2: url high, others low; sample 3: url low, html high
    p_html = [0.12, 0.20, 0.85]
    p_vis = [0.11, 0.25, 0.80]

    df = scorer.score_samples(p_fused, p_url, p_html, p_vis, sample_ids=["s1", "s2", "s3"])

    assert len(df) == 3
    assert "modal_std" in df.columns
    assert "modal_agreement" in df.columns
    assert "disagreement_flag" in df.columns

    # Sample 1: concordant low
    assert df.loc[0, "disagreement_flag"] == "CONCORDANT"
    assert df.loc[0, "modal_agreement"] > 0.90

    # Sample 2: URL high, content low -> SUSPICIOUS_URL_BENIGN_CONTENT
    assert "SUSPICIOUS_URL_BENIGN_CONTENT" in df.loc[1, "disagreement_flag"]

    # Sample 3: URL low, content high -> BENIGN_URL_SUSPICIOUS_CONTENT
    assert "BENIGN_URL_SUSPICIOUS_CONTENT" in df.loc[2, "disagreement_flag"]


def test_response_simulator_cost_calculation():
    """Verify cost formula arithmetic."""
    matrix = EnterpriseCostMatrix(
        c_breach_allow=100.0,
        c_breach_mfa=10.0,
        c_analyst_review=2.0,
        c_user_friction_mfa=0.5,
        c_false_block=20.0,
    )
    sim = ResponsePolicySimulator(cost_matrix=matrix)

    # 4 samples:
    # 0: p=0.10, y=1 (FN in Allow) -> 1 * 100 = 100
    # 1: p=0.25, y=1 (FN in MFA) -> 1 * 10 = 10
    # 2: p=0.45, y=0 (Escalate) -> 1 * 2 = 2
    # 3: p=0.80, y=0 (FP Block) -> 1 * 20 = 20
    p = np.array([0.10, 0.25, 0.45, 0.80])
    y = np.array([1, 1, 0, 0])

    cost, breakdown = sim.compute_cost(p, y, theta_low=0.20, theta_med=0.40, theta_high=0.60)
    expected_cost = 100.0 + 10.0 + 2.0 + 20.0
    assert abs(cost - expected_cost) < 1e-6
    assert breakdown["fn_allow_count"] == 1
    assert breakdown["fn_mfa_count"] == 1
    assert breakdown["escalated_count"] == 1
    assert breakdown["fp_block_count"] == 1


def test_validation_only_optimization():
    """Verify that threshold optimization strictly uses validation data."""
    sim = ResponsePolicySimulator()
    p_val = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 0.90])
    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    res = sim.optimize_thresholds_on_validation(p_val, y_val, frozen_theta_med=0.40, n_grid_steps=10)
    assert 0.12 <= res["optimal_theta_low"] < 0.40
    assert 0.40 < res["optimal_theta_high"] <= 0.75
    assert res["frozen_theta_med"] == 0.40
    assert "validation_cost_breakdown" in res


def test_real_predictions_policy_evaluation():
    """Integration test: evaluate real repository validation and test predictions."""
    root = Path(__file__).resolve().parent.parent
    val_pred_path = root / "experiments" / "fusion" / "mmllm_val_predictions.csv"
    test_pred_path = root / "experiments" / "fusion" / "mmllm_test_predictions.csv"

    if not (val_pred_path.exists() and test_pred_path.exists()):
        pytest.skip("Fusion prediction files missing.")

    val_df = pd.read_csv(val_pred_path)
    test_df = pd.read_csv(test_pred_path)

    sim = ResponsePolicySimulator()
    opt = sim.optimize_thresholds_on_validation(
        p_val=val_df["p_weighted_late"],
        y_val=val_df["true_label"],
        frozen_theta_med=0.38999999999999996,
    )

    th_low = opt["optimal_theta_low"]
    th_med = opt["frozen_theta_med"]
    th_high = opt["optimal_theta_high"]

    eval_test = sim.evaluate_policy(
        p=test_df["p_weighted_late"],
        y=test_df["true_label"],
        theta_low=th_low,
        theta_med=th_med,
        theta_high=th_high,
        sample_ids=test_df["sample_id"],
    )

    # Conservation checks
    assert len(eval_test.sample_records) == len(test_df)
    assert eval_test.tier_metrics["traffic_count"].sum() == len(test_df)
    assert eval_test.tier_metrics["phishing_count"].sum() == 43
    assert eval_test.tier_metrics["legitimate_count"].sum() == 235

    # Test comparison against binary cutoff
    bin_test = sim.evaluate_naive_binary_policy(
        p=test_df["p_weighted_late"],
        y=test_df["true_label"],
        threshold=th_med,
    )
    # Tiered policy should achieve significantly lower enterprise loss than naive binary cutoff
    assert eval_test.total_enterprise_cost < bin_test.total_enterprise_cost
