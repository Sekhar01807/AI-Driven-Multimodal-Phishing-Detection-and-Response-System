"""
src/explainability/__init__.py
------------------------------
Explainable AI (XAI) feature attribution, SHAP explanations, and late-fusion decomposition.
"""

from src.explainability.shap_explainer import (
    PipelineShapExplainer,
    ShapExplanationResult,
)
from src.explainability.late_fusion_explainer import LateFusionExplainer

__all__ = [
    "PipelineShapExplainer",
    "ShapExplanationResult",
    "LateFusionExplainer",
]
