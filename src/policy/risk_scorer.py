"""
src/policy/risk_scorer.py
-------------------------
Multi-tiered risk scoring and cross-modal uncertainty engine for AI-Driven Phishing Detection.

Maps continuous fusion probabilities to:
1. Four operational risk tiers (Low, Medium, High, Critical).
2. Continuous 0-100 Risk Index.
3. Cross-modal consensus metrics and disagreement anomaly flags.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskTierDefinition:
    tier_id: int
    name: str
    action_code: str
    action_name: str
    description: str


TIER_1_LOW = RiskTierDefinition(
    tier_id=1,
    name="Low Risk",
    action_code="ALLOW",
    action_name="Direct Access (Allow)",
    description="Minimal suspicion. Direct delivery without user friction or administrative overhead.",
)

TIER_2_MEDIUM = RiskTierDefinition(
    tier_id=2,
    name="Medium Risk",
    action_code="ISOLATE_MFA",
    action_name="Browser Isolation & MFA Step-Up",
    description="Low-confidence suspicion. Open in Remote Browser Isolation (RBI) and require MFA step-up to prevent credential harvesting.",
)

TIER_3_HIGH = RiskTierDefinition(
    tier_id=3,
    name="High Risk",
    action_code="SOC_ESCALATE",
    action_name="Quarantine & SOC Analyst Escalation",
    description="Substantial phishing suspicion. Quarantine request, trigger sandbox detonation, and dispatch triage ticket to SOC tier-1 analyst.",
)

TIER_4_CRITICAL = RiskTierDefinition(
    tier_id=4,
    name="Critical Risk",
    action_code="AUTOMATED_BLOCK",
    action_name="Autonomous Perimeter Sinkhole",
    description="High-confidence attack. Instant autonomous block, domain added to enterprise perimeter/EDR revocation list.",
)


class MultiTierRiskScorer:
    """
    Computes calibrated risk tiers, risk index, and cross-modal consensus.
    """

    def __init__(
        self,
        theta_low: float = 0.17,
        theta_med: float = 0.38999999999999996,  # 0.39 frozen threshold
        theta_high: float = 0.61,
        disagreement_threshold: float = 0.25,
    ) -> None:
        """
        Initialize the risk scorer with validated threshold boundaries.

        Parameters
        ----------
        theta_low : float
            Boundary between Tier 1 (Allow) and Tier 2 (Isolate/MFA).
        theta_med : float
            Boundary between Tier 2 and Tier 3 (Escalate). Anchored to Phase 6 frozen cutoff.
        theta_high : float
            Boundary between Tier 3 and Tier 4 (Auto Block).
        disagreement_threshold : float
            Standard deviation across modalities indicating cross-modal conflict.
        """
        if not (0.0 < theta_low < theta_med < theta_high < 1.0):
            raise ValueError(
                f"Thresholds must satisfy 0 < theta_low < theta_med < theta_high < 1. "
                f"Got ({theta_low}, {theta_med}, {theta_high})"
            )

        self.theta_low = float(theta_low)
        self.theta_med = float(theta_med)
        self.theta_high = float(theta_high)
        self.disagreement_threshold = float(disagreement_threshold)

    def assign_tier(self, probability: float) -> RiskTierDefinition:
        """Map a single continuous fused probability to its RiskTierDefinition."""
        p = float(probability)
        if p < self.theta_low:
            return TIER_1_LOW
        elif p < self.theta_med:
            return TIER_2_MEDIUM
        elif p < self.theta_high:
            return TIER_3_HIGH
        else:
            return TIER_4_CRITICAL

    def score_samples(
        self,
        p_fused: Sequence[float],
        p_url: Optional[Sequence[float]] = None,
        p_html: Optional[Sequence[float]] = None,
        p_vis: Optional[Sequence[float]] = None,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """
        Score a population of samples and generate complete policy decision records.

        Parameters
        ----------
        p_fused : Sequence[float]
            Fused late probability scores.
        p_url : Sequence[float], optional
            URL base model probabilities.
        p_html : Sequence[float], optional
            HTML base model probabilities.
        p_vis : Sequence[float], optional
            Visual base model probabilities.
        sample_ids : Sequence[str], optional
            Sample identifiers.

        Returns
        -------
        pd.DataFrame
            Scored records containing risk index, tier id, action code, and consensus flags.
        """
        p_arr = np.asarray(p_fused, dtype=float)
        n = len(p_arr)

        tier_ids = np.empty(n, dtype=int)
        tier_names = np.empty(n, dtype=object)
        action_codes = np.empty(n, dtype=object)
        action_names = np.empty(n, dtype=object)

        for i, p in enumerate(p_arr):
            tier = self.assign_tier(p)
            tier_ids[i] = tier.tier_id
            tier_names[i] = tier.name
            action_codes[i] = tier.action_code
            action_names[i] = tier.action_name

        risk_index = np.round(p_arr * 100.0, 1)

        data: Dict[str, Any] = {
            "p_fused": p_arr,
            "risk_index": risk_index,
            "tier_id": tier_ids,
            "tier_name": tier_names,
            "action_code": action_codes,
            "action_name": action_names,
        }

        if sample_ids is not None:
            data["sample_id"] = list(sample_ids)

        # Cross-modal agreement analysis
        if p_url is not None and p_html is not None and p_vis is not None:
            u_arr = np.asarray(p_url, dtype=float)
            h_arr = np.asarray(p_html, dtype=float)
            v_arr = np.asarray(p_vis, dtype=float)

            stacked = np.column_stack([u_arr, h_arr, v_arr])
            modal_std = np.std(stacked, axis=1)
            # Agreement score: 1.0 = identical scores across all modalities, 0.0 = max dispersion
            modal_agreement = np.maximum(0.0, 1.0 - modal_std * 2.0)

            disagreement_flags = []
            for i in range(n):
                flags = []
                if modal_std[i] >= self.disagreement_threshold:
                    flags.append("HIGH_MODAL_DISPERSION")
                if u_arr[i] >= 0.70 and h_arr[i] < 0.30 and v_arr[i] < 0.30:
                    flags.append("SUSPICIOUS_URL_BENIGN_CONTENT")
                elif u_arr[i] < 0.30 and (h_arr[i] >= 0.65 or v_arr[i] >= 0.65):
                    flags.append("BENIGN_URL_SUSPICIOUS_CONTENT")
                disagreement_flags.append(";".join(flags) if flags else "CONCORDANT")

            data["p_url"] = u_arr
            data["p_html"] = h_arr
            data["p_vis"] = v_arr
            data["modal_std"] = np.round(modal_std, 4)
            data["modal_agreement"] = np.round(modal_agreement, 4)
            data["disagreement_flag"] = disagreement_flags

        df = pd.DataFrame(data)
        if sample_ids is not None:
            cols = ["sample_id"] + [c for c in df.columns if c != "sample_id"]
            df = df[cols]

        return df
