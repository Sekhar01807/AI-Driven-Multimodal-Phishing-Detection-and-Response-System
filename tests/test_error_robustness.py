"""
tests/test_error_robustness.py
------------------------------
Unit and integration tests for Phase 9 error analysis, baseline verification,
controlled perturbations, modality ablations, policy quarantines, and bootstrap stability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.robustness.error_analysis import (
    audit_test_baseline_predictions,
    build_error_analysis_master_table,
    analyze_shared_misses,
    analyze_modality_disagreements,
    analyze_subgroups,
    analyze_policy_test_errors,
    FROZEN_THRESHOLDS,
    FROZEN_LATE_FUSION_WEIGHTS,
)
from src.robustness.perturbations import (
    perturb_url_hostname_case,
    perturb_url_scheme_case,
    perturb_url_add_tracking_param,
    perturb_url_query_reorder,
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


class TestBaselineVerification:
    """Verifies baseline metric integrity, label matching, and arithmetic conservation."""

    def test_baseline_predictions_audit(self):
        summary_df, audit_rep = audit_test_baseline_predictions()
        assert audit_rep["status"] == "VERIFIED"
        assert audit_rep["sample_count"] == 278
        assert audit_rep["phishing_count"] == 43
        assert audit_rep["legitimate_count"] == 235
        assert audit_rep["max_late_fusion_arithmetic_diff"] <= 1e-4

        # Verify Weighted Late Fusion exact numbers
        late_row = summary_df[summary_df["model_name"] == "weighted_late_fusion"].iloc[0]
        assert late_row["tn"] == 223
        assert late_row["fp"] == 12
        assert late_row["fn"] == 14
        assert late_row["tp"] == 29
        assert pytest.approx(late_row["accuracy"], abs=1e-4) == 0.9065
        assert pytest.approx(late_row["f1_score"], abs=1e-4) == 0.6905
        assert pytest.approx(late_row["precision"], abs=1e-4) == 0.7073
        assert pytest.approx(late_row["recall"], abs=1e-4) == 0.6744

    def test_master_error_table_structure(self):
        master_df = build_error_analysis_master_table()
        assert len(master_df) == 278
        assert int(np.sum(master_df["true_label"] == 1)) == 43
        assert int(np.sum(master_df["true_label"] == 0)) == 235

        required_cols = [
            "sample_id", "url", "true_label", "p_url", "p_html", "p_vis",
            "p_late", "policy_outcome", "shared_phish_miss", "phish_rescued_by_fusion"
        ]
        for col in required_cols:
            assert col in master_df.columns


class TestErrorCategories:
    """Tests failure category identification and cross-modal disagreements."""

    @pytest.fixture
    def master_df(self):
        return build_error_analysis_master_table()

    def test_shared_phishing_misses_category_a(self, master_df):
        shared = analyze_shared_misses(master_df)
        assert shared["total_phishing_samples"] == 43
        assert 0 <= shared["shared_miss_count"] <= 14
        assert shared["shared_miss_rate"] == shared["shared_miss_count"] / 43.0

        # Verify all identified shared misses are indeed false negatives across all models
        for s in shared["samples"]:
            assert s["p_url"] < FROZEN_THRESHOLDS["url_xgboost"]
            assert s["p_html"] < FROZEN_THRESHOLDS["html_random_forest"]
            assert s["p_vis"] < FROZEN_THRESHOLDS["visual_random_forest"]
            assert s["p_late"] < FROZEN_THRESHOLDS["weighted_late_fusion"]

    def test_modality_disagreements_category_b(self, master_df):
        disagreements = analyze_modality_disagreements(master_df)
        assert "phishing_rescued_by_fusion" in disagreements
        assert "false_positives_introduced_by_fusion" in disagreements
        assert "false_positives_corrected_by_fusion" in disagreements

        rescued = disagreements["phishing_rescued_by_fusion"]
        assert rescued["count"] >= 1  # Late fusion rescues at least 1 phishing attack missed by URL

        # Verify introduced false positives is minimal
        fp_intro = disagreements["false_positives_introduced_by_fusion"]
        assert fp_intro["count"] <= 5

    def test_subgroups_category_c(self, master_df):
        subgroups = analyze_subgroups(master_df)
        assert len(subgroups) > 0
        assert "subgroup_category" in subgroups.columns
        assert "url_f1" in subgroups.columns
        assert "late_fusion_f1" in subgroups.columns

        # Verify sample counts are strictly positive
        assert (subgroups["total_samples"] > 0).all()


class TestPerturbationsAndRobustness:
    """Tests controlled transformations, invariance properties, and feature sensitivities."""

    def test_url_perturbation_functions(self):
        # Hostname case
        u1 = "https://example.com/path?a=1"
        pert_u1 = perturb_url_hostname_case(u1)
        assert pert_u1 == "https://EXAMPLE.COM/path?a=1"

        # Scheme case
        pert_u2 = perturb_url_scheme_case(u1)
        assert pert_u2 == "HTTPS://example.com/path?a=1"

        # Add tracking param
        pert_u3 = perturb_url_add_tracking_param(u1)
        assert "utm_source=security_audit" in pert_u3

        # Query reordering
        u_multi = "https://example.com/search?q=test&lang=en"
        pert_u4 = perturb_url_query_reorder(u_multi)
        assert pert_u4 == "https://example.com/search?lang=en&q=test"

        # Query reordering on single param should return None
        u_single = "https://example.com/search?q=test"
        assert perturb_url_query_reorder(u_single) is None

    def test_url_perturbation_pipeline(self):
        summary_df, comp_df = apply_url_perturbations()
        assert len(summary_df) > 0
        assert len(comp_df) > 0

        # Hostname case uppercase should have 0 flips on test set (robust invariant)
        host_row = summary_df[summary_df["perturbation"] == "hostname_case_upper"].iloc[0]
        assert host_row["url_prediction_flips"] == 0
        assert host_row["url_flip_rate"] == 0.0

    def test_html_sensitivity(self):
        summary_df, _ = apply_html_sensitivity_tests()
        assert len(summary_df) == 3
        # Scaled text length (+/- 10%) should cause bounded shift < 0.10
        assert (summary_df.iloc[:2]["mean_abs_delta_html"] < 0.10).all()
        # Degenerate empty HTML stress test exhibits expected significant drop/shift
        assert summary_df.iloc[2]["mean_abs_delta_html"] > 0.20

    def test_visual_sensitivity(self):
        summary_df, _ = apply_visual_sensitivity_tests()
        assert len(summary_df) == 2
        assert (summary_df["mean_abs_delta_vis"] < 0.10).all()


class TestAblationAndPolicyQuarantine:
    """Tests modality ablations and offline policy safeguards against missing data."""

    def test_modality_ablations(self):
        abl_df = evaluate_modality_ablations()
        assert len(abl_df) == 7
        names = abl_df["ablation_name"].tolist()
        assert "Full Multimodal (Baseline)" in names
        assert "URL Only" in names
        assert "HTML Only" in names
        assert "Visual Only" in names
        assert "Missing URL (HTML + Visual)" in names

        # Confirm all F1 scores are between 0 and 1
        assert (abl_df["f1_score"] >= 0.0).all()
        assert (abl_df["f1_score"] <= 1.0).all()

    def test_policy_quarantine_safeguards(self):
        q_audit = verify_policy_quarantine()
        assert q_audit["all_quarantine_safeguards_verified"] is True
        for case in q_audit["results"]:
            assert case["policy_outcome"] == "REVIEW_REQUIRED"
            assert case["safeguard_verified"] is True


class TestUncertaintyAndDomainShift:
    """Tests bootstrap confidence intervals and domain overlap audits."""

    def test_domain_familiarity(self):
        fam = analyze_domain_familiarity()
        mmllm = fam["mmllm_domain_overlap"]
        assert mmllm["total_test_samples"] == 278
        assert mmllm["seen_domain_samples"] + mmllm["unseen_domain_samples"] == 278
        assert mmllm["unseen_domain_pct"] > 90.0  # Over 90% unseen domains

    def test_paired_bootstrap_confidence_intervals(self):
        master_df = build_error_analysis_master_table()
        y_test = master_df["true_label"].to_numpy(dtype=int)
        p_url = master_df["p_url"].to_numpy(dtype=float)
        p_late = master_df["p_late"].to_numpy(dtype=float)

        boot = compute_paired_bootstrap_confidence_intervals(y_test, p_url, p_late, n_bootstraps=100, seed=42)
        ci = boot["delta_f1_95_ci"]
        assert ci[0] < ci[1]
        # Multi-modal advantage CI crosses zero on this sample size
        assert ci[0] <= 0.0 <= ci[1] or boot["is_statistically_significant_at_0_05"] is False
