"""
src/fusion/__init__.py
----------------------
Multimodal phishing detection and fusion package.
Provides alignment validation, feature-level early fusion, decision-level late fusion,
and paired bootstrap statistical significance testing.
"""

from src.fusion.alignment import MultimodalAlignmentValidator
from src.fusion.models import (
    build_fusion_preprocessor,
    build_fusion_pipeline,
    save_fusion_model_pipeline,
    load_fusion_model_pipeline,
    compute_unweighted_late_fusion,
    find_optimal_late_fusion_weights,
    compute_weighted_late_fusion,
    compute_paired_bootstrap_ci,
)

__all__ = [
    "MultimodalAlignmentValidator",
    "build_fusion_preprocessor",
    "build_fusion_pipeline",
    "save_fusion_model_pipeline",
    "load_fusion_model_pipeline",
    "compute_unweighted_late_fusion",
    "find_optimal_late_fusion_weights",
    "compute_weighted_late_fusion",
    "compute_paired_bootstrap_ci",
]
