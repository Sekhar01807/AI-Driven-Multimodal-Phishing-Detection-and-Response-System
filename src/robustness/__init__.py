"""
src/robustness/__init__.py
--------------------------
Phase 9: Error Analysis and Robustness Evaluation Module.
Provides reproducible error audits, modality disagreement tracking,
controlled input perturbations, ablation analysis, and distribution shift audits.
"""

from src.robustness.error_analysis import (
    audit_test_baseline_predictions,
    build_error_analysis_master_table,
    analyze_shared_misses,
    analyze_modality_disagreements,
    analyze_subgroups,
    analyze_policy_test_errors,
)
from src.robustness.perturbations import (
    apply_url_perturbations,
    apply_html_sensitivity_tests,
    apply_visual_sensitivity_tests,
    evaluate_modality_ablations,
    verify_policy_quarantine,
)
from src.robustness.evaluation import (
    compute_paired_bootstrap_confidence_intervals,
    analyze_domain_familiarity,
    analyze_feature_distribution_shifts,
)

__all__ = [
    "audit_test_baseline_predictions",
    "build_error_analysis_master_table",
    "analyze_shared_misses",
    "analyze_modality_disagreements",
    "analyze_subgroups",
    "analyze_policy_test_errors",
    "apply_url_perturbations",
    "apply_html_sensitivity_tests",
    "apply_visual_sensitivity_tests",
    "evaluate_modality_ablations",
    "verify_policy_quarantine",
    "compute_paired_bootstrap_confidence_intervals",
    "analyze_domain_familiarity",
    "analyze_feature_distribution_shifts",
]
