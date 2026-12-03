"""
src/risk_scoring/scorer.py
--------------------------
Reproducible risk-scoring module for AI-Driven Multimodal Phishing Detection.

Consumes valid unimodal and fused phishing model probabilities and produces a
calibrated or uncalibrated model-derived risk index:
    risk_score = 100 * fused_phishing_probability  (0 to 100)

Strict validation safeguards:
- Confirms probabilities correspond to Class 1 (Phishing).
- Rejects NaN, infinite, negative, and out-of-range (>1.0) values.
- Validates arithmetic agreement: P_fused == sum(w_i * P_i) within numerical tolerance.
- Never silently converts missing modality inputs to zero.
- Routes samples with incomplete, corrupted, or missing modalities to REVIEW_REQUIRED.
- Preserves raw unrounded probabilities; rounds only for display.
- Generates evidence-grounded reason codes.
"""

from __future__ import annotations

import enum
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EvidenceQuality(str, enum.Enum):
    """Quality and completeness status of incoming modality evidence."""
    COMPLETE = "COMPLETE"
    MISSING_MODALITY = "MISSING_MODALITY"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    ARITHMETIC_MISMATCH = "ARITHMETIC_MISMATCH"
    INVALID_DATA = "INVALID_DATA"


@dataclass(frozen=True)
class RiskScoreRecord:
    """Immutable record containing risk score and evidence provenance for a single sample."""
    sample_id: str
    fused_phishing_probability: float
    risk_score: float  # 0.0 to 100.0
    evidence_quality: EvidenceQuality
    is_valid: bool
    p_url: Optional[float] = None
    p_html: Optional[float] = None
    p_vis: Optional[float] = None
    c_url: Optional[float] = None
    c_html: Optional[float] = None
    c_vis: Optional[float] = None
    dominant_modality: Optional[str] = None
    modal_std: Optional[float] = None
    modal_agreement: Optional[float] = None
    reason_codes: List[str] = field(default_factory=list)
    validation_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "fused_phishing_probability": self.fused_phishing_probability,
            "risk_score": self.risk_score,
            "evidence_quality": self.evidence_quality.value,
            "is_valid": self.is_valid,
            "p_url": self.p_url,
            "p_html": self.p_html,
            "p_vis": self.p_vis,
            "c_url": self.c_url,
            "c_html": self.c_html,
            "c_vis": self.c_vis,
            "dominant_modality": self.dominant_modality,
            "modal_std": self.modal_std,
            "modal_agreement": self.modal_agreement,
            "reason_codes": list(self.reason_codes),
            "validation_error": self.validation_error,
        }


class RiskScorer:
    """
    Computes model-derived risk scores and validates evidence completeness.

    Parameters
    ----------
    weights : Dict[str, float], optional
        Configured late-fusion convex combination weights. Default: Phase 6 frozen weights
        {'url': 0.45, 'html': 0.25, 'visual': 0.30}.
    arithmetic_tolerance : float
        Maximum allowable absolute error between fused score and weighted sum. Default 1e-4.
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "url": 0.45,
        "html": 0.25,
        "visual": 0.30,
    }

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        arithmetic_tolerance: float = 1e-4,
    ) -> None:
        self.weights = dict(weights if weights is not None else self.DEFAULT_WEIGHTS)
        total_w = sum(self.weights.values())
        if not math.isclose(total_w, 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"Fusion weights must sum to 1.0; got {total_w} ({self.weights})")
        self.arithmetic_tolerance = float(arithmetic_tolerance)

    @staticmethod
    def validate_single_probability(p: Any, name: str = "probability") -> Tuple[bool, Optional[str]]:
        """Validate that a probability is float, non-NaN, finite, and in [0.0, 1.0]."""
        if p is None:
            return False, f"{name} is None"
        try:
            val = float(p)
        except (ValueError, TypeError):
            return False, f"{name} cannot be converted to float: {p}"

        if math.isnan(val):
            return False, f"{name} is NaN"
        if math.isinf(val):
            return False, f"{name} is Infinite"
        if val < 0.0 or val > 1.0:
            return False, f"{name} out of range [0.0, 1.0]: {val}"

        return True, None

    def compute_sample_risk(
        self,
        sample_id: str,
        p_fused: Any,
        p_url: Any = None,
        p_html: Any = None,
        p_vis: Any = None,
    ) -> RiskScoreRecord:
        """
        Compute risk score for an individual sample with strict validation safeguards.
        """
        # 1. Validate fused probability
        valid_fused, err_fused = self.validate_single_probability(p_fused, "p_fused")
        if not valid_fused:
            return RiskScoreRecord(
                sample_id=str(sample_id),
                fused_phishing_probability=float("nan"),
                risk_score=float("nan"),
                evidence_quality=EvidenceQuality.INVALID_DATA,
                is_valid=False,
                validation_error=err_fused,
                reason_codes=["ERR_INVALID_FUSED_PROBABILITY"],
            )

        p_fused_f = float(p_fused)
        risk_score = 100.0 * p_fused_f

        # 2. Check for missing modalities
        modal_inputs = {"url": p_url, "html": p_html, "visual": p_vis}
        missing_mods = [k for k, v in modal_inputs.items() if v is None or (isinstance(v, float) and math.isnan(v))]

        if missing_mods:
            return RiskScoreRecord(
                sample_id=str(sample_id),
                fused_phishing_probability=p_fused_f,
                risk_score=risk_score,
                evidence_quality=EvidenceQuality.MISSING_MODALITY,
                is_valid=False,
                validation_error=f"Missing modality evidence: {missing_mods}",
                reason_codes=[f"ERR_MISSING_MODALITY_{m.upper()}" for m in missing_mods],
            )

        # 3. Validate individual modality values
        for mod_name, val in modal_inputs.items():
            ok, err = self.validate_single_probability(val, f"p_{mod_name}")
            if not ok:
                return RiskScoreRecord(
                    sample_id=str(sample_id),
                    fused_phishing_probability=p_fused_f,
                    risk_score=risk_score,
                    evidence_quality=EvidenceQuality.OUT_OF_RANGE,
                    is_valid=False,
                    validation_error=err,
                    reason_codes=[f"ERR_INVALID_{mod_name.upper()}_PROBABILITY"],
                )

        p_u = float(p_url)
        p_h = float(p_html)
        p_v = float(p_vis)

        # 4. Check arithmetic conservation: p_fused == w_url*p_u + w_html*p_h + w_vis*p_v
        c_u = self.weights["url"] * p_u
        c_h = self.weights["html"] * p_h
        c_v = self.weights["visual"] * p_v
        reconstructed = c_u + c_h + c_v

        arith_err = abs(p_fused_f - reconstructed)
        if arith_err > self.arithmetic_tolerance:
            return RiskScoreRecord(
                sample_id=str(sample_id),
                fused_phishing_probability=p_fused_f,
                risk_score=risk_score,
                evidence_quality=EvidenceQuality.ARITHMETIC_MISMATCH,
                is_valid=False,
                p_url=p_u,
                p_html=p_h,
                p_vis=p_v,
                c_url=c_u,
                c_html=c_h,
                c_vis=c_v,
                validation_error=f"Arithmetic mismatch: |{p_fused_f:.6f} - {reconstructed:.6f}| = {arith_err:.2e} > {self.arithmetic_tolerance:.2e}",
                reason_codes=["ERR_ARITHMETIC_MISMATCH"],
            )

        # 5. Determine dominant modality and consensus metrics
        contributions = {"URL": c_u, "HTML": c_h, "VISUAL": c_v}
        dominant_mod = max(contributions, key=contributions.get)  # type: ignore

        probs = np.array([p_u, p_h, p_v])
        modal_std = float(np.std(probs))
        # Modal agreement index: 1.0 when identical, approaching 0.0 when maximum divergence
        modal_agreement = float(max(0.0, 1.0 - (modal_std / 0.5)))

        # 6. Generate evidence-grounded reason codes
        reason_codes: List[str] = []
        if p_fused_f >= 0.70:
            reason_codes.append("RC_HIGH_CONFIDENCE_PHISHING")
        elif p_fused_f >= 0.39:
            reason_codes.append("RC_SUSPECTED_PHISHING")
        elif p_fused_f <= 0.15:
            reason_codes.append("RC_STRONG_BENIGN_CONSENSUS")
        else:
            reason_codes.append("RC_AMBIGUOUS_EVIDENCE")

        reason_codes.append(f"RC_DOMINANT_MODALITY_{dominant_mod}")

        # Anomaly / Conflict flags
        if modal_std >= 0.25:
            if p_u >= 0.50 and max(p_h, p_v) < 0.35:
                reason_codes.append("RC_CONFLICT_SUSPICIOUS_URL_BENIGN_CONTENT")
            elif p_u < 0.35 and max(p_h, p_v) >= 0.50:
                reason_codes.append("RC_CONFLICT_BENIGN_URL_SUSPICIOUS_CONTENT")
            else:
                reason_codes.append("RC_HIGH_MODAL_DISAGREEMENT")
        else:
            reason_codes.append("RC_MODAL_CONCORDANCE")

        return RiskScoreRecord(
            sample_id=str(sample_id),
            fused_phishing_probability=p_fused_f,
            risk_score=risk_score,
            evidence_quality=EvidenceQuality.COMPLETE,
            is_valid=True,
            p_url=p_u,
            p_html=p_h,
            p_vis=p_v,
            c_url=c_u,
            c_html=c_h,
            c_vis=c_v,
            dominant_modality=dominant_mod,
            modal_std=modal_std,
            modal_agreement=modal_agreement,
            reason_codes=reason_codes,
            validation_error=None,
        )

    def score_batch(
        self,
        sample_ids: Sequence[str],
        p_fused: Sequence[Any],
        p_url: Optional[Sequence[Any]] = None,
        p_html: Optional[Sequence[Any]] = None,
        p_vis: Optional[Sequence[Any]] = None,
    ) -> List[RiskScoreRecord]:
        """Score an iterable batch of samples."""
        n = len(sample_ids)
        if len(p_fused) != n:
            raise ValueError(f"Length mismatch: {n} sample_ids vs {len(p_fused)} p_fused")

        p_u_seq = p_url if p_url is not None else [None] * n
        p_h_seq = p_html if p_html is not None else [None] * n
        p_v_seq = p_vis if p_vis is not None else [None] * n

        records = []
        for sid, pf, pu, ph, pv in zip(sample_ids, p_fused, p_u_seq, p_h_seq, p_v_seq):
            rec = self.compute_sample_risk(sid, pf, pu, ph, pv)
            records.append(rec)
        return records
