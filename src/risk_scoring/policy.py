"""
src/risk_scoring/policy.py
--------------------------
Deterministic offline incident response policy engine for AI-Driven Phishing Detection.

Maps RiskScoreRecords into four well-defined, actionable policy outcomes:
1. ALLOW: score < warning_threshold
   Hypothetical direct delivery. Does NOT prove the site is safe.
2. WARN: warning_threshold <= score < block_threshold
   Hypothetical user warning banner or step-up verification.
3. SIMULATE_BLOCK: score >= block_threshold
   Hypothetical perimeter containment / block. Zero real-world blocking action is taken.
4. REVIEW_REQUIRED:
   Invalid, corrupted, or missing modality evidence; routes to SOC analyst review.
   Never silently forces corrupted or missing evidence into ALLOW.
"""

from __future__ import annotations

import enum
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from src.risk_scoring.scorer import EvidenceQuality, RiskScoreRecord

logger = logging.getLogger(__name__)


class PolicyOutcome(str, enum.Enum):
    """The four deterministic policy decisions specified in Phase 8."""
    ALLOW = "ALLOW"
    WARN = "WARN"
    SIMULATE_BLOCK = "SIMULATE_BLOCK"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


@dataclass(frozen=True)
class PolicyConfiguration:
    """
    Configurable threshold parameters for the offline response policy.

    Parameters
    ----------
    warning_threshold : float
        Cutoff below which samples are ALLOWed, and at or above which they are WARNed.
    block_threshold : float
        Cutoff at or above which samples are assigned SIMULATE_BLOCK.
    reference_threshold : float
        Historical Phase 6 operating threshold (0.39) preserved for reference.
    policy_version : str
        Semantic version identifier for the policy configuration.
    is_simulation : bool
        Explicit safety indicator confirming this is an offline simulation. Always True.
    """
    warning_threshold: float
    block_threshold: float
    reference_threshold: float = 0.38999999999999996
    policy_version: str = "v1.0-phase8"
    is_simulation: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.warning_threshold < self.block_threshold < 1.0):
            raise ValueError(
                f"Thresholds must satisfy 0.0 < warning_threshold < block_threshold < 1.0. "
                f"Got warning={self.warning_threshold}, block={self.block_threshold}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "warning_threshold": self.warning_threshold,
            "block_threshold": self.block_threshold,
            "reference_threshold": self.reference_threshold,
            "policy_version": self.policy_version,
            "is_simulation": self.is_simulation,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicyConfiguration:
        return cls(
            warning_threshold=float(data["warning_threshold"]),
            block_threshold=float(data["block_threshold"]),
            reference_threshold=float(data.get("reference_threshold", 0.38999999999999996)),
            policy_version=str(data.get("policy_version", "v1.0-phase8")),
            is_simulation=bool(data.get("is_simulation", True)),
        )

    def save_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> PolicyConfiguration:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass(frozen=True)
class PolicyDecision:
    """Complete audit record for a single simulated policy decision."""
    sample_id: str
    policy_outcome: PolicyOutcome
    fused_phishing_probability: float
    risk_score: float
    warning_threshold: float
    block_threshold: float
    policy_version: str
    is_simulation: bool
    evidence_quality: str
    reason_codes: List[str]
    rationale: str
    p_url: Optional[float] = None
    p_html: Optional[float] = None
    p_vis: Optional[float] = None
    dominant_modality: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "policy_outcome": self.policy_outcome.value,
            "fused_phishing_probability": self.fused_phishing_probability,
            "risk_score": self.risk_score,
            "warning_threshold": self.warning_threshold,
            "block_threshold": self.block_threshold,
            "policy_version": self.policy_version,
            "is_simulation": self.is_simulation,
            "evidence_quality": self.evidence_quality,
            "reason_codes": list(self.reason_codes),
            "rationale": self.rationale,
            "p_url": self.p_url,
            "p_html": self.p_html,
            "p_vis": self.p_vis,
            "dominant_modality": self.dominant_modality,
        }


class ResponsePolicy:
    """
    Deterministic response policy engine that executes threshold evaluation on RiskScoreRecords.
    """

    def __init__(self, config: PolicyConfiguration) -> None:
        self.config = config

    def evaluate_record(self, record: RiskScoreRecord) -> PolicyDecision:
        """
        Evaluate a single RiskScoreRecord and return an immutable PolicyDecision.
        """
        # Rule 1: Evidence validation failure routes to REVIEW_REQUIRED
        if not record.is_valid or record.evidence_quality != EvidenceQuality.COMPLETE:
            rationale = (
                f"Evidence quality failure ({record.evidence_quality.value}): "
                f"{record.validation_error or 'Incomplete or corrupt modality input'}. "
                f"Routed to manual analyst triage; never automatically cleared."
            )
            return PolicyDecision(
                sample_id=record.sample_id,
                policy_outcome=PolicyOutcome.REVIEW_REQUIRED,
                fused_phishing_probability=record.fused_phishing_probability,
                risk_score=record.risk_score,
                warning_threshold=self.config.warning_threshold,
                block_threshold=self.config.block_threshold,
                policy_version=self.config.policy_version,
                is_simulation=self.config.is_simulation,
                evidence_quality=record.evidence_quality.value,
                reason_codes=list(record.reason_codes) + ["DECISION_REVIEW_REQUIRED"],
                rationale=rationale,
                p_url=record.p_url,
                p_html=record.p_html,
                p_vis=record.p_vis,
                dominant_modality=record.dominant_modality,
            )

        p = record.fused_phishing_probability

        # Rule 2: SIMULATE_BLOCK (score >= block_threshold)
        if p >= self.config.block_threshold:
            outcome = PolicyOutcome.SIMULATE_BLOCK
            rationale = (
                f"Fused phishing score {p:.4f} meets or exceeds block cutoff {self.config.block_threshold:.4f}. "
                f"High-confidence attack indicator; simulated autonomous containment triggered."
            )
            extra_rc = "DECISION_SIMULATE_BLOCK"

        # Rule 3: WARN (warning_threshold <= score < block_threshold)
        elif p >= self.config.warning_threshold:
            outcome = PolicyOutcome.WARN
            rationale = (
                f"Fused phishing score {p:.4f} meets warning cutoff {self.config.warning_threshold:.4f} "
                f"but is below block cutoff {self.config.block_threshold:.4f}. "
                f"Moderate suspicion; simulated interactive warning or step-up scrutiny applied."
            )
            extra_rc = "DECISION_WARN"

        # Rule 4: ALLOW (score < warning_threshold)
        else:
            outcome = PolicyOutcome.ALLOW
            rationale = (
                f"Fused phishing score {p:.4f} falls below warning cutoff {self.config.warning_threshold:.4f}. "
                f"Minimal suspicion; simulated direct delivery granted (does not prove site is safe)."
            )
            extra_rc = "DECISION_ALLOW"

        return PolicyDecision(
            sample_id=record.sample_id,
            policy_outcome=outcome,
            fused_phishing_probability=p,
            risk_score=record.risk_score,
            warning_threshold=self.config.warning_threshold,
            block_threshold=self.config.block_threshold,
            policy_version=self.config.policy_version,
            is_simulation=self.config.is_simulation,
            evidence_quality=record.evidence_quality.value,
            reason_codes=list(record.reason_codes) + [extra_rc],
            rationale=rationale,
            p_url=record.p_url,
            p_html=record.p_html,
            p_vis=record.p_vis,
            dominant_modality=record.dominant_modality,
        )

    def evaluate_batch(self, records: Sequence[RiskScoreRecord]) -> List[PolicyDecision]:
        """Evaluate a sequence of records deterministically."""
        return [self.evaluate_record(rec) for rec in records]

    @staticmethod
    def decisions_to_dataframe(decisions: Sequence[PolicyDecision]) -> pd.DataFrame:
        """Convert a sequence of PolicyDecisions to a pandas DataFrame."""
        rows = [d.to_dict() for d in decisions]
        return pd.DataFrame(rows)
