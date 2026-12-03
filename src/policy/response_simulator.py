"""
src/policy/response_simulator.py
--------------------------------
Automated incident response policy simulation and cost-sensitive operational evaluation.

Simulates:
1. Four-tier enterprise response actions: ALLOW, ISOLATE_MFA, SOC_ESCALATE, AUTOMATED_BLOCK.
2. Validation-strictly threshold optimization for enterprise cost minimization.
3. Workload reduction, analyst triage load, and false block auditing.
4. Multimodal vs. Unimodal policy trade-off benchmarking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.policy.risk_scorer import (
    MultiTierRiskScorer,
    TIER_1_LOW,
    TIER_2_MEDIUM,
    TIER_3_HIGH,
    TIER_4_CRITICAL,
)

logger = logging.getLogger(__name__)


@dataclass
class EnterpriseCostMatrix:
    """Configurable unit costs for operational and security events."""
    c_breach_allow: float = 100.0      # Undetected attack in Allow tier (full breach)
    c_breach_mfa: float = 15.0         # Attack in MFA/Isolate tier (partially mitigated)
    c_analyst_review: float = 2.0      # SOC human review cost per escalated sample
    c_user_friction_mfa: float = 0.2   # Legitimate user friction under MFA/isolation
    c_false_block: float = 25.0        # Hard false block of legitimate business site


@dataclass
class PolicyEvaluationResult:
    """Detailed operational evaluation output for a response policy."""
    policy_name: str
    theta_low: float
    theta_med: float
    theta_high: float
    total_samples: int
    n_phishing: int
    n_legitimate: int
    tier_metrics: pd.DataFrame
    cost_breakdown: Dict[str, float]
    total_enterprise_cost: float
    workload_metrics: Dict[str, float]
    sample_records: pd.DataFrame


class ResponsePolicySimulator:
    """
    Simulates enterprise response policies and executes validation-strictly threshold optimization.
    """

    def __init__(self, cost_matrix: Optional[EnterpriseCostMatrix] = None) -> None:
        self.cost_matrix = cost_matrix or EnterpriseCostMatrix()

    def compute_cost(
        self,
        p: np.ndarray,
        y: np.ndarray,
        theta_low: float,
        theta_med: float,
        theta_high: float,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute total enterprise loss under the cost matrix for given thresholds.
        """
        # Tier 1: Allow (p < theta_low)
        fn_allow = np.sum((p < theta_low) & (y == 1))

        # Tier 2: Isolate/MFA (theta_low <= p < theta_med)
        fn_mfa = np.sum(((p >= theta_low) & (p < theta_med)) & (y == 1))
        fp_mfa = np.sum(((p >= theta_low) & (p < theta_med)) & (y == 0))

        # Tier 3: SOC Escalate (theta_med <= p < theta_high)
        n_escalated = np.sum((p >= theta_med) & (p < theta_high))

        # Tier 4: Auto Block (p >= theta_high)
        fp_block = np.sum((p >= theta_high) & (y == 0))
        tp_block = np.sum((p >= theta_high) & (y == 1))

        cost_breach_allow = fn_allow * self.cost_matrix.c_breach_allow
        cost_breach_mfa = fn_mfa * self.cost_matrix.c_breach_mfa
        cost_analyst = n_escalated * self.cost_matrix.c_analyst_review
        cost_friction = fp_mfa * self.cost_matrix.c_user_friction_mfa
        cost_block = fp_block * self.cost_matrix.c_false_block

        total_cost = cost_breach_allow + cost_breach_mfa + cost_analyst + cost_friction + cost_block

        breakdown = {
            "fn_allow_count": int(fn_allow),
            "fn_mfa_count": int(fn_mfa),
            "fp_mfa_count": int(fp_mfa),
            "escalated_count": int(n_escalated),
            "fp_block_count": int(fp_block),
            "tp_block_count": int(tp_block),
            "cost_breach_allow": float(cost_breach_allow),
            "cost_breach_mfa": float(cost_breach_mfa),
            "cost_analyst": float(cost_analyst),
            "cost_friction": float(cost_friction),
            "cost_false_block": float(cost_block),
            "total_cost": float(total_cost),
        }

        return total_cost, breakdown

    def optimize_thresholds_on_validation(
        self,
        p_val: Sequence[float],
        y_val: Sequence[int],
        frozen_theta_med: float = 0.38999999999999996,
        n_grid_steps: int = 25,
    ) -> Dict[str, Any]:
        """
        Select optimal (theta_low, theta_high) using validation data only,
        with theta_med held fixed at the Phase 6 operating threshold.
        """
        p_arr = np.asarray(p_val, dtype=float)
        y_arr = np.asarray(y_val, dtype=int)

        low_candidates = np.linspace(0.12, frozen_theta_med - 0.05, n_grid_steps)
        high_candidates = np.linspace(frozen_theta_med + 0.05, 0.75, n_grid_steps)

        best_cost = float("inf")
        best_low = low_candidates[0]
        best_high = high_candidates[0]
        best_breakdown: Dict[str, float] = {}

        grid_records = []
        for low in low_candidates:
            for high in high_candidates:
                cost, breakdown = self.compute_cost(p_arr, y_arr, low, frozen_theta_med, high)
                grid_records.append({
                    "theta_low": round(low, 4),
                    "theta_high": round(high, 4),
                    "total_cost": round(cost, 2),
                })
                if cost < best_cost:
                    best_cost = cost
                    best_low = low
                    best_high = high
                    best_breakdown = breakdown

        logger.info(
            f"Validation policy optimization completed: best theta_low={best_low:.4f}, "
            f"theta_high={best_high:.4f}, total_cost={best_cost:.2f}"
        )

        return {
            "optimal_theta_low": float(best_low),
            "frozen_theta_med": float(frozen_theta_med),
            "optimal_theta_high": float(best_high),
            "validation_min_cost": float(best_cost),
            "validation_cost_breakdown": best_breakdown,
            "grid_search_records": grid_records,
        }

    def evaluate_policy(
        self,
        p: Sequence[float],
        y: Sequence[int],
        theta_low: float,
        theta_med: float,
        theta_high: float,
        policy_name: str = "Multimodal_Tiered_Policy",
        p_url: Optional[Sequence[float]] = None,
        p_html: Optional[Sequence[float]] = None,
        p_vis: Optional[Sequence[float]] = None,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> PolicyEvaluationResult:
        """
        Evaluate an existing frozen policy on a dataset (validation or held-out test).
        """
        p_arr = np.asarray(p, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n = len(p_arr)
        n_phish = int(np.sum(y_arr == 1))
        n_legit = int(np.sum(y_arr == 0))

        scorer = MultiTierRiskScorer(
            theta_low=theta_low,
            theta_med=theta_med,
            theta_high=theta_high,
        )

        records_df = scorer.score_samples(
            p_fused=p_arr,
            p_url=p_url,
            p_html=p_html,
            p_vis=p_vis,
            sample_ids=sample_ids,
        )
        records_df["true_label"] = y_arr
        records_df["is_phishing"] = (y_arr == 1)

        # Tier breakdown
        tier_summaries = []
        for tier_def in [TIER_1_LOW, TIER_2_MEDIUM, TIER_3_HIGH, TIER_4_CRITICAL]:
            sub = records_df[records_df["tier_id"] == tier_def.tier_id]
            vol = len(sub)
            t_phish = int(np.sum(sub["true_label"] == 1))
            t_legit = int(np.sum(sub["true_label"] == 0))
            density = float(t_phish / vol) if vol > 0 else 0.0

            tier_summaries.append({
                "tier_id": tier_def.tier_id,
                "tier_name": tier_def.name,
                "action_code": tier_def.action_code,
                "action_name": tier_def.action_name,
                "traffic_count": vol,
                "traffic_pct": float(vol / n * 100.0),
                "phishing_count": t_phish,
                "phishing_share_pct": float(t_phish / n_phish * 100.0) if n_phish > 0 else 0.0,
                "legitimate_count": t_legit,
                "legitimate_share_pct": float(t_legit / n_legit * 100.0) if n_legit > 0 else 0.0,
                "phishing_density_pct": float(density * 100.0),
            })

        tier_df = pd.DataFrame(tier_summaries)

        # Cost breakdown
        total_cost, cost_breakdown = self.compute_cost(
            p_arr, y_arr, theta_low, theta_med, theta_high
        )

        # Workload & efficiency metrics
        t1_legit = int(tier_df.loc[tier_df["tier_id"] == 1, "legitimate_count"].iloc[0])
        t3_vol = int(tier_df.loc[tier_df["tier_id"] == 3, "traffic_count"].iloc[0])
        t4_phish = int(tier_df.loc[tier_df["tier_id"] == 4, "phishing_count"].iloc[0])
        t4_legit = int(tier_df.loc[tier_df["tier_id"] == 4, "legitimate_count"].iloc[0])
        t1_phish = int(tier_df.loc[tier_df["tier_id"] == 1, "phishing_count"].iloc[0])

        workload = {
            "frictionless_clear_rate_pct": float(t1_legit / n_legit * 100.0) if n_legit > 0 else 0.0,
            "autonomous_block_rate_pct": float(t4_phish / n_phish * 100.0) if n_phish > 0 else 0.0,
            "soc_analyst_burden_pct": float(t3_vol / n * 100.0),
            "false_block_rate_pct": float(t4_legit / n_legit * 100.0) if n_legit > 0 else 0.0,
            "leakage_rate_pct": float(t1_phish / n_phish * 100.0) if n_phish > 0 else 0.0,
        }

        return PolicyEvaluationResult(
            policy_name=policy_name,
            theta_low=theta_low,
            theta_med=theta_med,
            theta_high=theta_high,
            total_samples=n,
            n_phishing=n_phish,
            n_legitimate=n_legit,
            tier_metrics=tier_df,
            cost_breakdown=cost_breakdown,
            total_enterprise_cost=total_cost,
            workload_metrics=workload,
            sample_records=records_df,
        )

    def evaluate_naive_binary_policy(
        self,
        p: Sequence[float],
        y: Sequence[int],
        threshold: float = 0.38999999999999996,
        policy_name: str = "Naive_Binary_Cutoff",
    ) -> PolicyEvaluationResult:
        """
        Evaluate standard all-or-nothing binary block policy (allow if < threshold, block if >= threshold).
        """
        p_arr = np.asarray(p, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n = len(p_arr)
        n_phish = int(np.sum(y_arr == 1))
        n_legit = int(np.sum(y_arr == 0))

        fn_leak = int(np.sum((p_arr < threshold) & (y_arr == 1)))
        tn_allow = int(np.sum((p_arr < threshold) & (y_arr == 0)))
        tp_block = int(np.sum((p_arr >= threshold) & (y_arr == 1)))
        fp_block = int(np.sum((p_arr >= threshold) & (y_arr == 0)))

        cost = fn_leak * self.cost_matrix.c_breach_allow + fp_block * self.cost_matrix.c_false_block

        tier_df = pd.DataFrame([
            {
                "tier_id": 1,
                "tier_name": "Tier 1: Allow (< T*)",
                "action_code": "ALLOW",
                "action_name": "Direct Access",
                "traffic_count": tn_allow + fn_leak,
                "traffic_pct": (tn_allow + fn_leak) / n * 100.0,
                "phishing_count": fn_leak,
                "phishing_share_pct": fn_leak / n_phish * 100.0 if n_phish > 0 else 0.0,
                "legitimate_count": tn_allow,
                "legitimate_share_pct": tn_allow / n_legit * 100.0 if n_legit > 0 else 0.0,
                "phishing_density_pct": fn_leak / (tn_allow + fn_leak) * 100.0 if (tn_allow + fn_leak) > 0 else 0.0,
            },
            {
                "tier_id": 2,
                "tier_name": "Tier 2: Warn / MFA",
                "action_code": "NONE",
                "action_name": "Unused in Binary",
                "traffic_count": 0,
                "traffic_pct": 0.0,
                "phishing_count": 0,
                "phishing_share_pct": 0.0,
                "legitimate_count": 0,
                "legitimate_share_pct": 0.0,
                "phishing_density_pct": 0.0,
            },
            {
                "tier_id": 3,
                "tier_name": "Tier 3: SOC Escalate",
                "action_code": "NONE",
                "action_name": "Unused in Binary",
                "traffic_count": 0,
                "traffic_pct": 0.0,
                "phishing_count": 0,
                "phishing_share_pct": 0.0,
                "legitimate_count": 0,
                "legitimate_share_pct": 0.0,
                "phishing_density_pct": 0.0,
            },
            {
                "tier_id": 4,
                "tier_name": "Tier 4: Auto Block (>= T*)",
                "action_code": "AUTOMATED_BLOCK",
                "action_name": "Autonomous Block",
                "traffic_count": tp_block + fp_block,
                "traffic_pct": (tp_block + fp_block) / n * 100.0,
                "phishing_count": tp_block,
                "phishing_share_pct": tp_block / n_phish * 100.0 if n_phish > 0 else 0.0,
                "legitimate_count": fp_block,
                "legitimate_share_pct": fp_block / n_legit * 100.0 if n_legit > 0 else 0.0,
                "phishing_density_pct": tp_block / (tp_block + fp_block) * 100.0 if (tp_block + fp_block) > 0 else 0.0,
            },
        ])

        workload = {
            "frictionless_clear_rate_pct": float(tn_allow / n_legit * 100.0) if n_legit > 0 else 0.0,
            "autonomous_block_rate_pct": float(tp_block / n_phish * 100.0) if n_phish > 0 else 0.0,
            "soc_analyst_burden_pct": 0.0,
            "false_block_rate_pct": float(fp_block / n_legit * 100.0) if n_legit > 0 else 0.0,
            "leakage_rate_pct": float(fn_leak / n_phish * 100.0) if n_phish > 0 else 0.0,
        }

        cost_breakdown = {
            "fn_allow_count": fn_leak,
            "fn_mfa_count": 0,
            "fp_mfa_count": 0,
            "escalated_count": 0,
            "fp_block_count": fp_block,
            "tp_block_count": tp_block,
            "cost_breach_allow": float(fn_leak * self.cost_matrix.c_breach_allow),
            "cost_breach_mfa": 0.0,
            "cost_analyst": 0.0,
            "cost_friction": 0.0,
            "cost_false_block": float(fp_block * self.cost_matrix.c_false_block),
            "total_cost": float(cost),
        }

        records_df = pd.DataFrame({
            "p_fused": p_arr,
            "true_label": y_arr,
            "tier_id": np.where(p_arr >= threshold, 4, 1),
            "action_code": np.where(p_arr >= threshold, "AUTOMATED_BLOCK", "ALLOW"),
        })

        return PolicyEvaluationResult(
            policy_name=policy_name,
            theta_low=threshold,
            theta_med=threshold,
            theta_high=threshold,
            total_samples=n,
            n_phishing=n_phish,
            n_legitimate=n_legit,
            tier_metrics=tier_df,
            cost_breakdown=cost_breakdown,
            total_enterprise_cost=cost,
            workload_metrics=workload,
            sample_records=records_df,
        )
