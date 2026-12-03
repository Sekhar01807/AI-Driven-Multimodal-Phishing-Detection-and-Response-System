"""
src/robustness/error_analysis.py
--------------------------------
Phase 9 error analysis, baseline verification, modality disagreement,
and subgroup evaluation across all frozen models and offline response policies.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_classification_metrics

logger = logging.getLogger(__name__)

# Frozen decision thresholds established and frozen in prior phases
FROZEN_THRESHOLDS = {
    "dummy_majority": 0.50,
    "url_xgboost": 0.55,
    "html_random_forest": 0.37,
    "visual_random_forest": 0.40,
    "early_fusion_random_forest": 0.46,
    "weighted_late_fusion": 0.39,
    "unweighted_late_fusion": 0.39,
}

FROZEN_LATE_FUSION_WEIGHTS = {
    "url": 0.45,
    "html": 0.25,
    "visual": 0.30,
}


def audit_test_baseline_predictions(
    data_dir: Path | str = "data",
    exp_dir: Path | str = "experiments",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Independently verify all saved test prediction files against the approved test manifest.
    Recalculates baseline metrics from predictions and verifies class ordering and arithmetic.

    Returns
    -------
    summary_df : pd.DataFrame
        Table of verified classification metrics across all models.
    audit_report : dict
        Audit metadata and verification status.
    """
    data_path = Path(data_dir)
    exp_path = Path(exp_dir)

    test_manifest_path = data_path / "splits" / "mmllm" / "test.csv"
    if not test_manifest_path.exists():
        raise FileNotFoundError(f"Missing test manifest: {test_manifest_path}")

    test_df = pd.read_csv(test_manifest_path)
    expected_sample_ids = set(test_df["sample_id"].astype(str))
    expected_labels = dict(zip(test_df["sample_id"].astype(str), test_df["label"].astype(int)))
    n_expected = len(expected_sample_ids)

    if n_expected != 278:
        raise ValueError(f"Expected 278 test samples, found {n_expected}")

    # Load prediction files
    pred_files = {
        "url": exp_path / "url" / "mmllm_test_predictions.csv",
        "html": exp_path / "html" / "mmllm_test_predictions.csv",
        "vision": exp_path / "vision" / "mmllm_test_predictions.csv",
        "fusion": exp_path / "fusion" / "mmllm_test_predictions.csv",
    }

    for mod, path in pred_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction artifact for {mod}: {path}")

    url_preds = pd.read_csv(pred_files["url"]).set_index("sample_id")
    html_preds = pd.read_csv(pred_files["html"]).set_index("sample_id")
    vis_preds = pd.read_csv(pred_files["vision"]).set_index("sample_id")
    fusion_preds = pd.read_csv(pred_files["fusion"]).set_index("sample_id")

    # 1. ID verification
    for name, df in [("url", url_preds), ("html", html_preds), ("vision", vis_preds), ("fusion", fusion_preds)]:
        if len(df) != 278:
            raise ValueError(f"{name} predictions count mismatch: {len(df)} != 278")
        if set(df.index) != expected_sample_ids:
            raise ValueError(f"{name} predictions sample IDs do not match approved test split")

    # 2. Extract probability vectors (aligned with test_df order)
    sample_ids = test_df["sample_id"].astype(str).tolist()
    y_true = np.array([expected_labels[sid] for sid in sample_ids], dtype=int)

    p_url = url_preds.loc[sample_ids, "prob_xgboost"].to_numpy(dtype=float)
    p_html = html_preds.loc[sample_ids, "y_prob_random_forest"].to_numpy(dtype=float)
    p_vis = vis_preds.loc[sample_ids, "y_prob_random_forest"].to_numpy(dtype=float)
    p_early = fusion_preds.loc[sample_ids, "p_early_fusion"].to_numpy(dtype=float)
    p_late = fusion_preds.loc[sample_ids, "p_weighted_late"].to_numpy(dtype=float)
    p_unweighted = fusion_preds.loc[sample_ids, "p_unweighted_late"].to_numpy(dtype=float)

    # 3. Arithmetic conservation check for late fusion
    w = FROZEN_LATE_FUSION_WEIGHTS
    expected_late = w["url"] * p_url + w["html"] * p_html + w["visual"] * p_vis
    max_late_arithmetic_diff = float(np.max(np.abs(p_late - expected_late)))
    if max_late_arithmetic_diff > 1e-4:
        raise ValueError(f"Late fusion arithmetic discrepancy exceeded 1e-4: {max_late_arithmetic_diff:.6e}")

    # 4. Compute metrics for all models
    model_probs = {
        "dummy_majority": (np.zeros_like(y_true, dtype=float), FROZEN_THRESHOLDS["dummy_majority"]),
        "url_xgboost": (p_url, FROZEN_THRESHOLDS["url_xgboost"]),
        "html_random_forest": (p_html, FROZEN_THRESHOLDS["html_random_forest"]),
        "visual_random_forest": (p_vis, FROZEN_THRESHOLDS["visual_random_forest"]),
        "early_fusion_random_forest": (p_early, FROZEN_THRESHOLDS["early_fusion_random_forest"]),
        "weighted_late_fusion": (p_late, FROZEN_THRESHOLDS["weighted_late_fusion"]),
        "unweighted_late_fusion": (p_unweighted, FROZEN_THRESHOLDS["unweighted_late_fusion"]),
    }

    metrics_rows = []
    detailed_metrics = {}

    for model_name, (probs, thresh) in model_probs.items():
        m = compute_classification_metrics(y_true, probs, threshold=thresh)
        detailed_metrics[model_name] = m
        cm = m["confusion_matrix"]

        metrics_rows.append({
            "model_name": model_name,
            "threshold": thresh,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "tn": cm["tn"],
            "fp": cm["fp"],
            "fn": cm["fn"],
            "tp": cm["tp"],
            "fpr": m["fpr"],
            "fnr": m["fnr"],
            "total_samples": len(y_true),
            "phishing_support": int(np.sum(y_true == 1)),
            "legitimate_support": int(np.sum(y_true == 0)),
        })

    summary_df = pd.DataFrame(metrics_rows)

    audit_report = {
        "status": "VERIFIED",
        "sample_count": 278,
        "phishing_count": int(np.sum(y_true == 1)),
        "legitimate_count": int(np.sum(y_true == 0)),
        "max_late_fusion_arithmetic_diff": max_late_arithmetic_diff,
        "frozen_thresholds": FROZEN_THRESHOLDS,
        "frozen_weights": FROZEN_LATE_FUSION_WEIGHTS,
        "models_evaluated": list(model_probs.keys()),
        "detailed_metrics": detailed_metrics,
    }

    return summary_df, audit_report


def build_error_analysis_master_table(
    data_dir: Path | str = "data",
    exp_dir: Path | str = "experiments",
) -> pd.DataFrame:
    """
    Construct the master per-sample error analysis table linking all predictions,
    modality contributions, metadata features, and policy outcomes.
    """
    data_path = Path(data_dir)
    exp_path = Path(exp_dir)

    test_manifest = pd.read_csv(data_path / "splits" / "mmllm" / "test.csv")
    url_preds = pd.read_csv(exp_path / "url" / "mmllm_test_predictions.csv").set_index("sample_id")
    html_preds = pd.read_csv(exp_path / "html" / "mmllm_test_predictions.csv").set_index("sample_id")
    vis_preds = pd.read_csv(exp_path / "vision" / "mmllm_test_predictions.csv").set_index("sample_id")
    fusion_preds = pd.read_csv(exp_path / "fusion" / "mmllm_test_predictions.csv").set_index("sample_id")

    policy_dec_path = exp_path / "risk_policy" / "test_policy_decisions.csv"
    if policy_dec_path.exists():
        policy_df = pd.read_csv(policy_dec_path).set_index("sample_id")
    else:
        policy_df = None

    url_feat_df = pd.read_csv(data_path / "processed" / "url_features_mmllm.csv").set_index("sample_id")
    html_feat_df = pd.read_csv(data_path / "processed" / "html_features_mmllm.csv").set_index("sample_id")

    rows = []
    w = FROZEN_LATE_FUSION_WEIGHTS
    t_url = FROZEN_THRESHOLDS["url_xgboost"]
    t_html = FROZEN_THRESHOLDS["html_random_forest"]
    t_vis = FROZEN_THRESHOLDS["visual_random_forest"]
    t_early = FROZEN_THRESHOLDS["early_fusion_random_forest"]
    t_late = FROZEN_THRESHOLDS["weighted_late_fusion"]

    for _, row in test_manifest.iterrows():
        sid = str(row["sample_id"])
        url = str(row["url"])
        y = int(row["label"])

        p_u = float(url_preds.loc[sid, "prob_xgboost"])
        p_h = float(html_preds.loc[sid, "y_prob_random_forest"])
        p_v = float(vis_preds.loc[sid, "y_prob_random_forest"])
        p_e = float(fusion_preds.loc[sid, "p_early_fusion"])
        p_l = float(fusion_preds.loc[sid, "p_weighted_late"])

        pred_u = int(p_u >= t_url)
        pred_h = int(p_h >= t_html)
        pred_v = int(p_v >= t_vis)
        pred_e = int(p_e >= t_early)
        pred_l = int(p_l >= t_late)

        # Modality score contributions
        c_u = w["url"] * p_u
        c_h = w["html"] * p_h
        c_v = w["visual"] * p_v
        sum_c = c_u + c_h + c_v
        share_u = (c_u / sum_c * 100.0) if sum_c > 0 else 33.33
        share_h = (c_h / sum_c * 100.0) if sum_c > 0 else 33.33
        share_v = (c_v / sum_c * 100.0) if sum_c > 0 else 33.33

        # Policy outcome
        if policy_df is not None and sid in policy_df.index:
            pol_outcome = str(policy_df.loc[sid, "policy_outcome"])
            risk_score = float(policy_df.loc[sid, "risk_score"])
        else:
            pol_outcome = "ALLOW" if p_l < 0.1765 else ("WARN" if p_l < 0.6097 else "SIMULATE_BLOCK")
            risk_score = p_l * 100.0

        # Subgroup features
        url_len = int(url_feat_df.loc[sid, "url_length"]) if sid in url_feat_df.index else len(url)
        n_subdom = int(url_feat_df.loc[sid, "n_subdomains"]) if sid in url_feat_df.index else 0
        host_len = int(url_feat_df.loc[sid, "hostname_length"]) if sid in url_feat_df.index else 0
        html_len = int(html_feat_df.loc[sid, "html_length"]) if sid in html_feat_df.index else 0
        vis_txt_len = int(html_feat_df.loc[sid, "visible_text_length"]) if sid in html_feat_df.index else 0

        # Error category flags
        is_shared_miss = (y == 1 and pred_u == 0 and pred_h == 0 and pred_v == 0 and pred_l == 0)
        is_phish_url_only = (y == 1 and pred_u == 1 and pred_h == 0 and pred_v == 0)
        is_phish_rescued_by_fusion = (y == 1 and pred_u == 0 and pred_l == 1)
        is_legit_flagged_content_only = (y == 0 and pred_u == 0 and (pred_h == 1 or pred_v == 1))
        is_fp_introduced_by_fusion = (y == 0 and pred_u == 0 and pred_l == 1)
        is_fp_corrected_by_fusion = (y == 0 and pred_u == 1 and pred_l == 0)
        max_modal_diff = max(p_u, p_h, p_v) - min(p_u, p_h, p_v)
        is_modal_conflict = (max_modal_diff > 0.40)

        rows.append({
            "sample_id": sid,
            "url": url,
            "true_label": y,
            "p_url": p_u,
            "pred_url": pred_u,
            "url_correct": int(pred_u == y),
            "p_html": p_h,
            "pred_html": pred_h,
            "html_correct": int(pred_h == y),
            "p_vis": p_v,
            "pred_vis": pred_v,
            "vis_correct": int(pred_v == y),
            "p_early": p_e,
            "pred_early": pred_e,
            "early_correct": int(pred_e == y),
            "p_late": p_l,
            "pred_late": pred_l,
            "late_correct": int(pred_l == y),
            "c_url": c_u,
            "c_html": c_h,
            "c_vis": c_v,
            "share_url_pct": share_u,
            "share_html_pct": share_h,
            "share_vis_pct": share_v,
            "policy_outcome": pol_outcome,
            "risk_score": risk_score,
            "url_length": url_len,
            "n_subdomains": n_subdom,
            "hostname_length": host_len,
            "html_length": html_len,
            "visible_text_length": vis_txt_len,
            "shared_phish_miss": int(is_shared_miss),
            "phish_url_only": int(is_phish_url_only),
            "phish_rescued_by_fusion": int(is_phish_rescued_by_fusion),
            "legit_flagged_content_only": int(is_legit_flagged_content_only),
            "fp_introduced_by_fusion": int(is_fp_introduced_by_fusion),
            "fp_corrected_by_fusion": int(is_fp_corrected_by_fusion),
            "modal_conflict_high": int(is_modal_conflict),
            "max_modal_diff": max_modal_diff,
        })

    return pd.DataFrame(rows)


def analyze_shared_misses(master_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Examine phishing attacks missed across all individual and fusion models (Category A).
    """
    phish_df = master_df[master_df["true_label"] == 1]
    shared_misses = phish_df[phish_df["shared_phish_miss"] == 1]

    sample_list = []
    for _, r in shared_misses.iterrows():
        sample_list.append({
            "sample_id": r["sample_id"],
            "url_length": int(r["url_length"]),
            "hostname_length": int(r["hostname_length"]),
            "html_length": int(r["html_length"]),
            "p_url": round(float(r["p_url"]), 4),
            "p_html": round(float(r["p_html"]), 4),
            "p_vis": round(float(r["p_vis"]), 4),
            "p_late": round(float(r["p_late"]), 4),
            "policy_outcome": r["policy_outcome"],
        })

    return {
        "total_phishing_samples": len(phish_df),
        "shared_miss_count": len(shared_misses),
        "shared_miss_rate": len(shared_misses) / len(phish_df) if len(phish_df) > 0 else 0.0,
        "samples": sample_list,
    }


def analyze_modality_disagreements(master_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Quantify cross-modal disagreements, rescues, and false-positive shifts (Category B).
    """
    phish_df = master_df[master_df["true_label"] == 1]
    legit_df = master_df[master_df["true_label"] == 0]

    n_phish = len(phish_df)
    n_legit = len(legit_df)

    # 1. Phishing detected by URL but missed by HTML & Vis
    url_only_detect = phish_df[phish_df["phish_url_only"] == 1]

    # 2. Phishing missed by URL but rescued by fusion
    rescued_by_fusion = phish_df[phish_df["phish_rescued_by_fusion"] == 1]

    # 3. Phishing missed by URL but detected by HTML or Vis
    rescued_by_html = phish_df[(phish_df["pred_url"] == 0) & (phish_df["pred_html"] == 1)]
    rescued_by_vis = phish_df[(phish_df["pred_url"] == 0) & (phish_df["pred_vis"] == 1)]

    # 4. Legitimate samples flagged only by content (HTML or Vis)
    legit_flagged_content = legit_df[legit_df["legit_flagged_content_only"] == 1]

    # 5. False positives introduced by fusion (URL=0, Late=1)
    fp_introduced = legit_df[legit_df["fp_introduced_by_fusion"] == 1]

    # 6. False positives corrected by fusion (URL=1, Late=0)
    fp_corrected = legit_df[legit_df["fp_corrected_by_fusion"] == 1]

    # 7. High modal conflict (|max(P) - min(P)| > 0.40)
    high_conflict = master_df[master_df["modal_conflict_high"] == 1]

    return {
        "phishing_detected_by_url_only": {
            "count": len(url_only_detect),
            "pct_of_phishing": (len(url_only_detect) / n_phish * 100.0) if n_phish > 0 else 0.0,
        },
        "phishing_rescued_by_fusion": {
            "count": len(rescued_by_fusion),
            "pct_of_phishing": (len(rescued_by_fusion) / n_phish * 100.0) if n_phish > 0 else 0.0,
            "sample_ids": rescued_by_fusion["sample_id"].tolist(),
        },
        "phishing_rescued_by_html_unimodal": {
            "count": len(rescued_by_html),
            "pct_of_phishing": (len(rescued_by_html) / n_phish * 100.0) if n_phish > 0 else 0.0,
        },
        "phishing_rescued_by_vis_unimodal": {
            "count": len(rescued_by_vis),
            "pct_of_phishing": (len(rescued_by_vis) / n_phish * 100.0) if n_phish > 0 else 0.0,
        },
        "legitimate_flagged_by_content_only": {
            "count": len(legit_flagged_content),
            "pct_of_legitimate": (len(legit_flagged_content) / n_legit * 100.0) if n_legit > 0 else 0.0,
        },
        "false_positives_introduced_by_fusion": {
            "count": len(fp_introduced),
            "pct_of_legitimate": (len(fp_introduced) / n_legit * 100.0) if n_legit > 0 else 0.0,
            "sample_ids": fp_introduced["sample_id"].tolist(),
        },
        "false_positives_corrected_by_fusion": {
            "count": len(fp_corrected),
            "pct_of_legitimate": (len(fp_corrected) / n_legit * 100.0) if n_legit > 0 else 0.0,
            "sample_ids": fp_corrected["sample_id"].tolist(),
        },
        "high_modal_conflict_cases": {
            "total_count": len(high_conflict),
            "pct_of_all_samples": (len(high_conflict) / len(master_df) * 100.0),
            "phishing_in_conflict": int(np.sum(high_conflict["true_label"] == 1)),
            "legitimate_in_conflict": int(np.sum(high_conflict["true_label"] == 0)),
        },
    }


def analyze_subgroups(master_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute error concentration across URL-length, subdomain, and score bands (Category C).
    """
    df = master_df.copy()

    # Predefined non-optimized bands
    df["url_len_band"] = pd.cut(
        df["url_length"],
        bins=[-1, 35, 60, 100, 10000],
        labels=["Short (<35)", "Medium (35-60)", "Long (60-100)", "Very Long (>=100)"],
    )

    df["subdomain_band"] = pd.cut(
        df["n_subdomains"],
        bins=[-2, 0, 1, 100],
        labels=["0 Subdomains", "1 Subdomain", ">=2 Subdomains"],
    )

    df["score_band"] = pd.cut(
        df["p_late"],
        bins=[-0.01, 0.20, 0.60, 1.01],
        labels=["Low Confidence ([0.0, 0.20))", "Ambiguous ([0.20, 0.60))", "High Confidence ([0.60, 1.0])"],
    )

    subgroup_cols = [
        ("URL Length", "url_len_band"),
        ("Subdomain Count", "subdomain_band"),
        ("Fused Risk Band", "score_band"),
    ]

    records = []
    for category_name, col_name in subgroup_cols:
        for val, group in df.groupby(col_name, observed=False):
            n = len(group)
            if n == 0:
                continue
            y_grp = group["true_label"].to_numpy(dtype=int)
            n_pos = int(np.sum(y_grp == 1))
            n_neg = int(np.sum(y_grp == 0))
            prev = (n_pos / n) if n > 0 else 0.0

            # Model accuracies within group
            acc_url = float(np.mean(group["url_correct"]))
            acc_html = float(np.mean(group["html_correct"]))
            acc_vis = float(np.mean(group["vis_correct"]))
            acc_late = float(np.mean(group["late_correct"]))

            # Model F1s within group (where positive samples exist)
            f1_url = float(compute_classification_metrics(y_grp, group["p_url"], FROZEN_THRESHOLDS["url_xgboost"])["f1_score"]) if n_pos > 0 else 0.0
            f1_late = float(compute_classification_metrics(y_grp, group["p_late"], FROZEN_THRESHOLDS["weighted_late_fusion"])["f1_score"]) if n_pos > 0 else 0.0

            records.append({
                "subgroup_category": category_name,
                "subgroup_bin": str(val),
                "total_samples": n,
                "phishing_count": n_pos,
                "legitimate_count": n_neg,
                "phishing_prevalence": prev,
                "url_accuracy": acc_url,
                "url_f1": f1_url,
                "html_accuracy": acc_html,
                "visual_accuracy": acc_vis,
                "late_fusion_accuracy": acc_late,
                "late_fusion_f1": f1_late,
                "f1_delta_late_vs_url": (f1_late - f1_url) if n_pos > 0 else 0.0,
                "sample_size_stability": "STABLE (N>=20)" if n >= 20 else "SMALL_SAMPLE (N<20; descriptive only, high variance)",
            })

    return pd.DataFrame(records)


def analyze_policy_test_errors(
    exp_dir: Path | str = "experiments",
) -> Dict[str, Any]:
    """
    Examine Phase 8 primary policy and alternative 4-tier policy test decisions.
    """
    exp_path = Path(exp_dir)
    primary_dec_path = exp_path / "risk_policy" / "test_policy_decisions.csv"
    alt_dec_path = exp_path / "policy" / "test_sample_risk_decisions.csv"

    results = {}

    if primary_dec_path.exists():
        df_p = pd.read_csv(primary_dec_path)
        outcomes = ["ALLOW", "WARN", "SIMULATE_BLOCK", "REVIEW_REQUIRED"]
        outcome_stats = []
        for out in outcomes:
            sub = df_p[df_p["policy_outcome"] == out]
            n_tot = len(sub)
            n_phish = int(np.sum(sub["true_label"] == 1))
            n_legit = int(np.sum(sub["true_label"] == 0))
            density = (n_phish / n_tot * 100.0) if n_tot > 0 else 0.0

            outcome_stats.append({
                "outcome": out,
                "total": n_tot,
                "total_pct": (n_tot / len(df_p) * 100.0),
                "phishing": n_phish,
                "phishing_pct_of_class": (n_phish / 43 * 100.0),
                "legitimate": n_legit,
                "legitimate_pct_of_class": (n_legit / 235 * 100.0),
                "phishing_density": density,
            })

        block_sub = df_p[df_p["policy_outcome"] == "SIMULATE_BLOCK"]
        block_prec = (int(np.sum(block_sub["true_label"] == 1)) / len(block_sub)) if len(block_sub) > 0 else 0.0

        results["primary_policy"] = {
            "total_samples": len(df_p),
            "outcomes": outcome_stats,
            "block_precision": block_prec,
            "unmitigated_leakage_count": int(np.sum((df_p["policy_outcome"] == "ALLOW") & (df_p["true_label"] == 1))),
            "unnecessary_warning_count": int(np.sum((df_p["policy_outcome"] == "WARN") & (df_p["true_label"] == 0))),
            "false_block_count": int(np.sum((df_p["policy_outcome"] == "SIMULATE_BLOCK") & (df_p["true_label"] == 0))),
        }

    if alt_dec_path.exists():
        df_alt = pd.read_csv(alt_dec_path)
        tier_col = "action_code" if "action_code" in df_alt.columns else ("policy_action" if "policy_action" in df_alt.columns else "tier_name")
        tiers = df_alt[tier_col].unique().tolist()
        alt_stats = []
        for t in tiers:
            sub = df_alt[df_alt[tier_col] == t]
            alt_stats.append({
                "action": str(t),
                "total": len(sub),
                "phishing": int(np.sum(sub["true_label"] == 1)),
                "legitimate": int(np.sum(sub["true_label"] == 0)),
            })
        results["alternative_4tier_policy"] = {
            "total_samples": len(df_alt),
            "tiers": alt_stats,
        }

    return results
