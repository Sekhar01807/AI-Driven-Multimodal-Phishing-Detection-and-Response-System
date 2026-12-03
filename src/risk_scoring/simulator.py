"""
src/risk_scoring/simulator.py
-----------------------------
Offline response simulation, validation-only threshold optimization, and policy benchmarking.

Key principles:
1. Pure offline execution: Zero network calls, zero web requests, zero system modifications.
2. Label separation: Decision engine evaluates samples WITHOUT access to ground-truth labels.
   Ground-truth labels are joined only during post-hoc offline evaluation.
3. Strict validation-only threshold tuning: Thresholds are selected on validation splits,
   frozen, and evaluated once on the test partition.
4. Probability calibration analysis: Brier score, Log loss, ECE, and reliability curves.
5. Standardized policy outcome classification:
   - Phishing: Captured (WARN or SIMULATE_BLOCK) vs. Missed (ALLOW) vs. REVIEW_REQUIRED.
   - Legitimate: Frictionless (ALLOW) vs. Unnecessary Warning (WARN) vs. False Block (SIMULATE_BLOCK) vs. REVIEW_REQUIRED.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.risk_scoring.policy import (
    PolicyConfiguration,
    PolicyDecision,
    PolicyOutcome,
    ResponsePolicy,
)
from src.risk_scoring.scorer import EvidenceQuality, RiskScoreRecord, RiskScorer

logger = logging.getLogger(__name__)


@dataclass
class EnterpriseCostMatrix:
    """Configurable loss parameters for cost-sensitive threshold selection."""
    c_leak_allow: float = 100.0        # Unmitigated phishing breach in ALLOW tier
    c_warn_phish: float = 15.0         # Phishing under WARN (partially mitigated by step-up)
    c_false_block: float = 25.0        # Hard false block of legitimate business site
    c_unnec_warn: float = 0.5          # User friction / unnecessary warning on legitimate site
    c_review: float = 2.0              # Human analyst review cost per sample


@dataclass
class PolicyEvaluationSummary:
    """Consolidated policy evaluation metrics across class cohorts."""
    total_samples: int
    n_phishing: int
    n_legitimate: int
    outcome_table: pd.DataFrame
    cost_breakdown: Dict[str, float]
    total_cost: float
    phishing_captured_count: int
    phishing_captured_pct: float
    phishing_missed_count: int
    phishing_missed_pct: float
    legitimate_frictionless_count: int
    legitimate_frictionless_pct: float
    legitimate_warned_count: int
    legitimate_warned_pct: float
    legitimate_blocked_count: int
    legitimate_blocked_pct: float
    review_required_count: int
    review_required_pct: float
    fpr_block: float
    fpr_warn_or_block: float
    fnr_allow: float
    precision_block: float
    precision_warn_or_block: float
    sample_records: pd.DataFrame


class OfflineResponseSimulator:
    """
    Offline incident response policy simulator and threshold optimization engine.
    """

    def __init__(
        self,
        scorer: Optional[RiskScorer] = None,
        cost_matrix: Optional[EnterpriseCostMatrix] = None,
    ) -> None:
        self.scorer = scorer or RiskScorer()
        self.cost_matrix = cost_matrix or EnterpriseCostMatrix()

    def simulate_decisions(
        self,
        sample_ids: Sequence[str],
        p_fused: Sequence[Any],
        p_url: Optional[Sequence[Any]] = None,
        p_html: Optional[Sequence[Any]] = None,
        p_vis: Optional[Sequence[Any]] = None,
        config: Optional[PolicyConfiguration] = None,
    ) -> List[PolicyDecision]:
        """
        Execute deterministic offline policy decisions.
        CRITICAL: Does NOT take labels as input. Pure prediction-to-decision mapping.
        """
        if config is None:
            raise ValueError("PolicyConfiguration must be provided.")

        records = self.scorer.score_batch(
            sample_ids=sample_ids,
            p_fused=p_fused,
            p_url=p_url,
            p_html=p_html,
            p_vis=p_vis,
        )
        policy = ResponsePolicy(config=config)
        return policy.evaluate_batch(records)

    def evaluate_offline(
        self,
        decisions: Sequence[PolicyDecision],
        labels: Sequence[int],
    ) -> PolicyEvaluationSummary:
        """
        Post-hoc evaluation joining simulated decisions with ground-truth labels.
        """
        if len(decisions) != len(labels):
            raise ValueError(f"Length mismatch: {len(decisions)} decisions vs {len(labels)} labels")

        df = ResponsePolicy.decisions_to_dataframe(decisions)
        df["true_label"] = np.array(labels, dtype=int)
        df["is_phishing"] = df["true_label"] == 1

        n_total = len(df)
        n_phish = int(np.sum(df["true_label"] == 1))
        n_legit = int(np.sum(df["true_label"] == 0))

        # Outcome counts by class
        outcomes = [PolicyOutcome.ALLOW.value, PolicyOutcome.WARN.value,
                    PolicyOutcome.SIMULATE_BLOCK.value, PolicyOutcome.REVIEW_REQUIRED.value]

        rows = []
        for out in outcomes:
            tot = int(np.sum(df["policy_outcome"] == out))
            phish = int(np.sum((df["policy_outcome"] == out) & (df["true_label"] == 1)))
            legit = int(np.sum((df["policy_outcome"] == out) & (df["true_label"] == 0)))
            rows.append({
                "outcome": out,
                "total_count": tot,
                "total_pct": tot / n_total * 100.0 if n_total > 0 else 0.0,
                "phishing_count": phish,
                "phishing_pct_of_class": phish / n_phish * 100.0 if n_phish > 0 else 0.0,
                "legitimate_count": legit,
                "legitimate_pct_of_class": legit / n_legit * 100.0 if n_legit > 0 else 0.0,
                "phishing_density": phish / tot * 100.0 if tot > 0 else 0.0,
            })
        outcome_table = pd.DataFrame(rows)

        # Operational metrics
        phish_allow = int(np.sum((df["policy_outcome"] == PolicyOutcome.ALLOW.value) & (df["true_label"] == 1)))
        phish_warn = int(np.sum((df["policy_outcome"] == PolicyOutcome.WARN.value) & (df["true_label"] == 1)))
        phish_block = int(np.sum((df["policy_outcome"] == PolicyOutcome.SIMULATE_BLOCK.value) & (df["true_label"] == 1)))
        phish_review = int(np.sum((df["policy_outcome"] == PolicyOutcome.REVIEW_REQUIRED.value) & (df["true_label"] == 1)))

        legit_allow = int(np.sum((df["policy_outcome"] == PolicyOutcome.ALLOW.value) & (df["true_label"] == 0)))
        legit_warn = int(np.sum((df["policy_outcome"] == PolicyOutcome.WARN.value) & (df["true_label"] == 0)))
        legit_block = int(np.sum((df["policy_outcome"] == PolicyOutcome.SIMULATE_BLOCK.value) & (df["true_label"] == 0)))
        legit_review = int(np.sum((df["policy_outcome"] == PolicyOutcome.REVIEW_REQUIRED.value) & (df["true_label"] == 0)))

        phish_captured = phish_warn + phish_block
        phish_captured_pct = phish_captured / n_phish * 100.0 if n_phish > 0 else 0.0
        phish_missed_pct = phish_allow / n_phish * 100.0 if n_phish > 0 else 0.0

        legit_frictionless_pct = legit_allow / n_legit * 100.0 if n_legit > 0 else 0.0
        legit_warned_pct = legit_warn / n_legit * 100.0 if n_legit > 0 else 0.0
        legit_blocked_pct = legit_block / n_legit * 100.0 if n_legit > 0 else 0.0

        tot_review = phish_review + legit_review
        tot_review_pct = tot_review / n_total * 100.0 if n_total > 0 else 0.0

        # False positive & false negative rates
        fpr_block = legit_block / n_legit if n_legit > 0 else 0.0
        fpr_warn_or_block = (legit_warn + legit_block) / n_legit if n_legit > 0 else 0.0
        fnr_allow = phish_allow / n_phish if n_phish > 0 else 0.0

        prec_block = phish_block / (phish_block + legit_block) if (phish_block + legit_block) > 0 else 0.0
        prec_warn_or_block = (phish_warn + phish_block) / (phish_warn + phish_block + legit_warn + legit_block) if (phish_warn + phish_block + legit_warn + legit_block) > 0 else 0.0

        # Cost calculation
        cost_leak = phish_allow * self.cost_matrix.c_leak_allow
        cost_warn_phish = phish_warn * self.cost_matrix.c_warn_phish
        cost_fp_block = legit_block * self.cost_matrix.c_false_block
        cost_unnec_warn = legit_warn * self.cost_matrix.c_unnec_warn
        cost_review = tot_review * self.cost_matrix.c_review
        total_cost = cost_leak + cost_warn_phish + cost_fp_block + cost_unnec_warn + cost_review

        cost_breakdown = {
            "cost_leak_allow": cost_leak,
            "cost_warn_phish": cost_warn_phish,
            "cost_false_block": cost_fp_block,
            "cost_unnecessary_warn": cost_unnec_warn,
            "cost_review": cost_review,
            "total_cost": total_cost,
            "phish_allow_count": phish_allow,
            "phish_warn_count": phish_warn,
            "phish_block_count": phish_block,
            "legit_allow_count": legit_allow,
            "legit_warn_count": legit_warn,
            "legit_block_count": legit_block,
            "review_count": tot_review,
        }

        return PolicyEvaluationSummary(
            total_samples=n_total,
            n_phishing=n_phish,
            n_legitimate=n_legit,
            outcome_table=outcome_table,
            cost_breakdown=cost_breakdown,
            total_cost=total_cost,
            phishing_captured_count=phish_captured,
            phishing_captured_pct=phish_captured_pct,
            phishing_missed_count=phish_allow,
            phishing_missed_pct=phish_missed_pct,
            legitimate_frictionless_count=legit_allow,
            legitimate_frictionless_pct=legit_frictionless_pct,
            legitimate_warned_count=legit_warn,
            legitimate_warned_pct=legit_warned_pct,
            legitimate_blocked_count=legit_block,
            legitimate_blocked_pct=legit_blocked_pct,
            review_required_count=tot_review,
            review_required_pct=tot_review_pct,
            fpr_block=fpr_block,
            fpr_warn_or_block=fpr_warn_or_block,
            fnr_allow=fnr_allow,
            precision_block=prec_block,
            precision_warn_or_block=prec_warn_or_block,
            sample_records=df,
        )

    def optimize_thresholds_on_validation(
        self,
        p_val: Sequence[float],
        y_val: Sequence[int],
        sample_ids: Optional[Sequence[str]] = None,
        reference_threshold: float = 0.38999999999999996,
        n_grid_steps: int = 35,
    ) -> Dict[str, Any]:
        """
        Perform 2D grid search over (warning_threshold, block_threshold) STRICTLY on validation data.
        The reference threshold (0.39) serves as the anchor separating warning from high-risk regimes.
        """
        p_arr = np.asarray(p_val, dtype=float)
        y_arr = np.asarray(y_val, dtype=int)
        n = len(p_arr)
        sids = sample_ids if sample_ids is not None else [f"val_{i}" for i in range(n)]

        # Warning candidates: [0.10, reference_threshold - 0.02]
        # Block candidates: [reference_threshold + 0.02, 0.85]
        warn_candidates = np.linspace(0.10, reference_threshold - 0.03, n_grid_steps)
        block_candidates = np.linspace(reference_threshold + 0.03, 0.85, n_grid_steps)

        best_cost = float("inf")
        best_warn = warn_candidates[0]
        best_block = block_candidates[-1]
        grid_records = []

        for tw in warn_candidates:
            for tb in block_candidates:
                # Fast vectorized cost computation
                phish_allow = np.sum((p_arr < tw) & (y_arr == 1))
                phish_warn = np.sum((p_arr >= tw) & (p_arr < tb) & (y_arr == 1))
                legit_block = np.sum((p_arr >= tb) & (y_arr == 0))
                legit_warn = np.sum((p_arr >= tw) & (p_arr < tb) & (y_arr == 0))

                cost = (
                    phish_allow * self.cost_matrix.c_leak_allow
                    + phish_warn * self.cost_matrix.c_warn_phish
                    + legit_block * self.cost_matrix.c_false_block
                    + legit_warn * self.cost_matrix.c_unnec_warn
                )

                grid_records.append({
                    "warning_threshold": float(tw),
                    "block_threshold": float(tb),
                    "total_cost": float(cost),
                    "phish_allow": int(phish_allow),
                    "phish_warn": int(phish_warn),
                    "legit_block": int(legit_block),
                    "legit_warn": int(legit_warn),
                })

                if cost < best_cost:
                    best_cost = cost
                    best_warn = tw
                    best_block = tb

        selected_config = PolicyConfiguration(
            warning_threshold=float(best_warn),
            block_threshold=float(best_block),
            reference_threshold=float(reference_threshold),
            policy_version="v1.0-validation-optimized",
            is_simulation=True,
        )

        logger.info(
            f"Validation optimization complete: best warning_th={best_warn:.4f}, "
            f"block_th={best_block:.4f}, min_val_cost={best_cost:.2f}"
        )

        return {
            "selected_config": selected_config,
            "min_validation_cost": float(best_cost),
            "grid_records": grid_records,
        }

    @staticmethod
    def evaluate_probability_calibration(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Evaluate probability calibration: Brier score, Log loss, and Expected Calibration Error (ECE).
        """
        y_t = np.asarray(y_true, dtype=int)
        y_p = np.asarray(y_prob, dtype=float)

        # Baseline: predicting empirical class prevalence
        prevalence = float(np.mean(y_t))
        p_base = np.full_like(y_p, fill_value=prevalence)

        brier = float(brier_score_loss(y_t, y_p))
        brier_base = float(brier_score_loss(y_t, p_base))

        eps = 1e-15
        p_clipped = np.clip(y_p, eps, 1.0 - eps)
        p_base_clipped = np.clip(p_base, eps, 1.0 - eps)
        ll = float(log_loss(y_t, p_clipped))
        ll_base = float(log_loss(y_t, p_base_clipped))

        # Expected Calibration Error (ECE)
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        bin_details = []
        n_total = len(y_t)

        for i in range(n_bins):
            low, high = bin_edges[i], bin_edges[i + 1]
            if i == n_bins - 1:
                mask = (y_p >= low) & (y_p <= high)
            else:
                mask = (y_p >= low) & (y_p < high)

            count = int(np.sum(mask))
            if count > 0:
                acc = float(np.mean(y_t[mask]))
                conf = float(np.mean(y_p[mask]))
                diff = abs(acc - conf)
                weight = count / n_total
                ece += weight * diff
                bin_details.append({
                    "bin_idx": i,
                    "bin_range": [round(float(low), 3), round(float(high), 3)],
                    "sample_count": count,
                    "bin_accuracy": round(acc, 4),
                    "bin_confidence": round(conf, 4),
                    "calibration_gap": round(diff, 4),
                })

        return {
            "brier_score": round(brier, 4),
            "brier_score_prevalence_baseline": round(brier_base, 4),
            "log_loss": round(ll, 4),
            "log_loss_prevalence_baseline": round(ll_base, 4),
            "expected_calibration_error": round(float(ece), 4),
            "n_bins": n_bins,
            "bin_details": bin_details,
        }
