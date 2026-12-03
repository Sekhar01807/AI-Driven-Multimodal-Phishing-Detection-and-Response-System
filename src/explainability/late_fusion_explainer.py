"""
src/explainability/late_fusion_explainer.py
-------------------------------------------
Two-level explainability for Weighted Decision-Level Late Fusion:
Level A: Exact mathematical modality-level score decomposition (C_i = w_i * P_i).
Level B: Isolated base-model feature attributions, clearly demarcated from fusion weights.

Enforces:
1. Strict score conservation: sum(C_i) == P_weighted_late (tolerance < 1e-6).
2. Explicit scientific disclosure: base-model SHAP values are not fused SHAP values.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LateFusionExplainer:
    """
    Explainability engine for weighted late fusion models combining URL, HTML-summary,
    and Visual unimodal probabilities.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        threshold: float = 0.38999999999999996,
    ) -> None:
        """
        Initialize late fusion explainer with frozen weights and threshold.

        Parameters
        ----------
        weights : Dict[str, float], optional
            Modality weights. Default: {'url': 0.45, 'html': 0.25, 'visual': 0.30}.
        threshold : float, default=0.39
            Decision threshold for phishing classification.
        """
        self.weights = weights or {"url": 0.45, "html": 0.25, "visual": 0.30}
        self.threshold = float(threshold)

        weight_sum = sum(self.weights.values())
        if abs(weight_sum - 1.0) > 1e-5:
            raise ValueError(f"Modality weights must sum to 1.0 (got {weight_sum:.6f}).")

    def compute_modality_contributions(
        self,
        p_url: Sequence[float],
        p_html: Sequence[float],
        p_vis: Sequence[float],
        sample_ids: Optional[Sequence[str]] = None,
        true_labels: Optional[Sequence[int]] = None,
    ) -> pd.DataFrame:
        """
        Decompose fused probability into exact additive modality components.

        C_url = w_url * p_url
        C_html = w_html * p_html
        C_vis = w_vis * p_vis
        p_weighted_late = C_url + C_html + C_vis

        Parameters
        ----------
        p_url : Sequence[float]
            URL model predicted probabilities.
        p_html : Sequence[float]
            HTML model predicted probabilities.
        p_vis : Sequence[float]
            Visual model predicted probabilities.
        sample_ids : Sequence[str], optional
            Sample identifiers.
        true_labels : Sequence[int], optional
            Ground truth binary labels (0 or 1).

        Returns
        -------
        pd.DataFrame
            Table with raw probabilities, modality contributions, shares, and predicted labels.
        """
        arr_url = np.asarray(p_url, dtype=float)
        arr_html = np.asarray(p_html, dtype=float)
        arr_vis = np.asarray(p_vis, dtype=float)

        n = len(arr_url)
        if len(arr_html) != n or len(arr_vis) != n:
            raise ValueError(
                f"Modality probability lengths mismatch: URL={n}, HTML={len(arr_html)}, Vis={len(arr_vis)}"
            )

        c_url = self.weights["url"] * arr_url
        c_html = self.weights["html"] * arr_html
        c_vis = self.weights["visual"] * arr_vis

        p_late = c_url + c_html + c_vis
        pred_late = (p_late >= self.threshold).astype(int)

        # Numerical verification
        reconstructed = c_url + c_html + c_vis
        max_error = float(np.max(np.abs(reconstructed - p_late)))
        if max_error > 1e-6:
            raise ValueError(f"Late fusion conservation error too high: {max_error:.2e}")

        # Relative contribution shares (%)
        with np.errstate(divide="ignore", invalid="ignore"):
            share_url = np.where(p_late > 0, (c_url / p_late) * 100.0, self.weights["url"] * 100.0)
            share_html = np.where(p_late > 0, (c_html / p_late) * 100.0, self.weights["html"] * 100.0)
            share_vis = np.where(p_late > 0, (c_vis / p_late) * 100.0, self.weights["visual"] * 100.0)

        data: Dict[str, Any] = {}
        if sample_ids is not None:
            data["sample_id"] = list(sample_ids)
        if true_labels is not None:
            data["true_label"] = np.asarray(true_labels, dtype=int)

        data.update({
            "p_url": arr_url,
            "p_html": arr_html,
            "p_vis": arr_vis,
            "c_url": c_url,
            "c_html": c_html,
            "c_vis": c_vis,
            "p_weighted_late": p_late,
            "pred_weighted_late": pred_late,
            "share_url_pct": share_url,
            "share_html_pct": share_html,
            "share_vis_pct": share_vis,
        })

        return pd.DataFrame(data)

    def summarize_contributions(self, df_contrib: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute summary statistics of modality contributions across the population.

        Parameters
        ----------
        df_contrib : pd.DataFrame
            Output of compute_modality_contributions.

        Returns
        -------
        Dict[str, Any]
            Statistical summary for overall population and stratified by class label.
        """
        summary: Dict[str, Any] = {
            "overall": {
                "count": len(df_contrib),
                "c_url_mean": float(df_contrib["c_url"].mean()),
                "c_url_std": float(df_contrib["c_url"].std()),
                "c_html_mean": float(df_contrib["c_html"].mean()),
                "c_html_std": float(df_contrib["c_html"].std()),
                "c_vis_mean": float(df_contrib["c_vis"].mean()),
                "c_vis_std": float(df_contrib["c_vis"].std()),
                "p_weighted_late_mean": float(df_contrib["p_weighted_late"].mean()),
            }
        }

        if "true_label" in df_contrib.columns:
            for label, name in [(0, "legitimate"), (1, "phishing")]:
                sub = df_contrib[df_contrib["true_label"] == label]
                if len(sub) > 0:
                    summary[name] = {
                        "count": len(sub),
                        "c_url_mean": float(sub["c_url"].mean()),
                        "c_url_std": float(sub["c_url"].std()),
                        "c_html_mean": float(sub["c_html"].mean()),
                        "c_html_std": float(sub["c_html"].std()),
                        "c_vis_mean": float(sub["c_vis"].mean()),
                        "c_vis_std": float(sub["c_vis"].std()),
                        "p_weighted_late_mean": float(sub["p_weighted_late"].mean()),
                    }

        return summary

    def explain_case(
        self,
        sample_id: str,
        true_label: int,
        p_url: float,
        p_html: float,
        p_vis: float,
        base_explanations: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Assemble comprehensive two-level explanation for an individual sample.

        Level A: Modality score decomposition.
        Level B: Base model feature attributions.

        Parameters
        ----------
        sample_id : str
            Sample ID.
        true_label : int
            Ground truth label (0 or 1).
        p_url : float
            URL predicted probability.
        p_html : float
            HTML predicted probability.
        p_vis : float
            Visual predicted probability.
        base_explanations : Dict[str, Dict[str, Any]], optional
            Dictionary mapping modality ('url', 'html', 'visual') to local explanation dicts.

        Returns
        -------
        Dict[str, Any]
            Structured multi-level case explanation.
        """
        c_url = self.weights["url"] * p_url
        c_html = self.weights["html"] * p_html
        c_vis = self.weights["visual"] * p_vis
        p_late = c_url + c_html + c_vis
        pred_late = int(p_late >= self.threshold)
        is_correct = bool(pred_late == true_label)

        if p_late > 0:
            share_url = (c_url / p_late) * 100.0
            share_html = (c_html / p_late) * 100.0
            share_vis = (c_vis / p_late) * 100.0
        else:
            share_url = self.weights["url"] * 100.0
            share_html = self.weights["html"] * 100.0
            share_vis = self.weights["visual"] * 100.0

        contrib_map = {"url": c_url, "html": c_html, "visual": c_vis}
        dominant_modality = max(contrib_map, key=lambda k: contrib_map[k])

        explanation: Dict[str, Any] = {
            "sample_id": sample_id,
            "true_label": true_label,
            "true_class": "phishing" if true_label == 1 else "legitimate",
            "predicted_label": pred_late,
            "predicted_class": "phishing" if pred_late == 1 else "legitimate",
            "is_correct": is_correct,
            "threshold": self.threshold,
            "fused_probability": float(p_late),
            "level_a_modality_decomposition": {
                "weights": self.weights,
                "probabilities": {
                    "url": float(p_url),
                    "html": float(p_html),
                    "visual": float(p_vis),
                },
                "score_contributions": {
                    "url": float(c_url),
                    "html": float(c_html),
                    "visual": float(c_vis),
                },
                "percentage_shares": {
                    "url": float(share_url),
                    "html": float(share_html),
                    "visual": float(share_vis),
                },
                "dominant_modality": dominant_modality,
            },
            "level_b_base_model_attributions": base_explanations or {},
            "scientific_caveat": (
                "Modality contributions reflect the linear combination of unimodal probabilities "
                "under frozen weights [0.45, 0.25, 0.30]. Base-model SHAP attributions explain "
                "isolated unimodal predictions and are not SHAP values for the full late fusion system."
            ),
        }

        return explanation
