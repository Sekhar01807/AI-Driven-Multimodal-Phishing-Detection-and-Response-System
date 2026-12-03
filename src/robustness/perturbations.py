"""
src/robustness/perturbations.py
-------------------------------
Controlled robustness perturbations, feature sensitivity tests, modality ablations,
and offline policy quarantine verification for Phase 9.
"""

from __future__ import annotations

import logging
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_classification_metrics
from src.url.feature_extractor import extract as extract_url_features
from src.risk_scoring.scorer import RiskScorer, EvidenceQuality
from src.risk_scoring.policy import ResponsePolicy, PolicyConfiguration, PolicyOutcome

logger = logging.getLogger(__name__)

# Canonical feature columns for URL model
URL_MODEL_FEATURES = [
    "digit_ratio", "fragment_length", "has_at_in_authority", "has_ipv6_host",
    "has_non_default_port", "has_userinfo", "hostname_length", "is_https",
    "is_ip_host", "is_malformed", "is_punycode", "long_token_count", "n_alpha",
    "n_at", "n_digits", "n_dots", "n_hyphens", "n_path_segments", "n_percent_enc",
    "n_query_params", "n_special", "n_subdomains", "n_underscores", "no_scheme",
    "path_length", "query_length", "registered_domain_len",
    "suspicious_token_count", "url_length", "url_missing"
]

FROZEN_THRESHOLDS = {
    "url_xgboost": 0.55,
    "html_random_forest": 0.37,
    "visual_random_forest": 0.40,
    "weighted_late_fusion": 0.39,
}

FROZEN_LATE_FUSION_WEIGHTS = {
    "url": 0.45,
    "html": 0.25,
    "visual": 0.30,
}


# ---------------------------------------------------------------------------
# 1. URL Perturbation Generators
# ---------------------------------------------------------------------------

def perturb_url_query_reorder(url: str) -> Optional[str]:
    """
    Reorder query parameters in reverse order.
    Eligible: URLs with at least 2 distinct query parameters.
    Label-preserving: HTTP GET parameter ordering does not affect resource identity.
    """
    parsed = urllib.parse.urlsplit(url)
    if not parsed.query:
        return None
    qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    if len(qs) < 2:
        return None
    reordered_qs = list(reversed(qs))
    new_query = urllib.parse.urlencode(reordered_qs)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))


def perturb_url_add_tracking_param(url: str) -> Optional[str]:
    """
    Append non-semantic tracking parameter: utm_source=security_audit&utm_medium=phase9.
    Eligible: URLs with parseable netloc.
    Label-preserving: Standard analytics parameters do not alter page content.
    """
    parsed = urllib.parse.urlsplit(url)
    if not parsed.netloc:
        return None
    qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    qs.append(("utm_source", "security_audit"))
    qs.append(("utm_medium", "phase9"))
    new_query = urllib.parse.urlencode(qs)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))


def perturb_url_hostname_case(url: str) -> Optional[str]:
    """
    Convert hostname to uppercase.
    Eligible: URLs with non-empty hostname.
    Label-preserving: Hostnames are case-insensitive per RFC 1035 and RFC 3986.
    """
    parsed = urllib.parse.urlsplit(url)
    if not parsed.netloc:
        return None
    # Preserve port if present
    parts = parsed.netloc.split(":")
    new_host = parts[0].upper()
    new_netloc = f"{new_host}:{parts[1]}" if len(parts) > 1 else new_host
    return urllib.parse.urlunsplit((parsed.scheme, new_netloc, parsed.path, parsed.query, parsed.fragment))


def perturb_url_scheme_case(url: str) -> Optional[str]:
    """
    Convert scheme to uppercase (e.g. HTTPS://).
    Eligible: URLs with non-empty scheme.
    Label-preserving: Schemes are case-insensitive per RFC 3986.
    """
    parsed = urllib.parse.urlsplit(url)
    if not parsed.scheme:
        return None
    return urllib.parse.urlunsplit((parsed.scheme.upper(), parsed.netloc, parsed.path, parsed.query, parsed.fragment))


def perturb_url_percent_encoding(url: str) -> Optional[str]:
    """
    Percent-encode unreserved path characters (e.g. 'a' -> '%61', 'o' -> '%6F').
    Adversarial stress test: Lexical models often flag '%' as suspicious, though
    RFC 3986 defines unreserved percent-encoding as semantically equivalent.
    """
    parsed = urllib.parse.urlsplit(url)
    if not parsed.path or len(parsed.path) <= 1:
        return None
    # Encode first occurrence of 'a', 'e', 'o', or 'i' in path
    path = parsed.path
    char_map = {"a": "%61", "e": "%65", "o": "%6F", "i": "%69"}
    for ch, enc in char_map.items():
        if ch in path:
            path = path.replace(ch, enc, 1)
            break
    if path == parsed.path:
        return None
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


# ---------------------------------------------------------------------------
# 2. URL Robustness Evaluation Engine
# ---------------------------------------------------------------------------

def apply_url_perturbations(
    data_dir: Path | str = "data",
    models_dir: Path | str = "models",
    exp_dir: Path | str = "experiments",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply controlled URL transformations to test samples, re-extract features,
    and measure score shifts and prediction flips on both URL and Late Fusion models.

    Returns
    -------
    summary_df : pd.DataFrame
        Aggregate perturbation metrics (flip rates, score deltas, eligible counts).
    comparison_df : pd.DataFrame
        Per-sample original vs perturbed predictions and scores.
    """
    data_path = Path(data_dir)
    models_path = Path(models_dir)
    exp_path = Path(exp_dir)

    test_df = pd.read_csv(data_path / "splits" / "mmllm" / "test.csv")
    url_model = joblib.load(models_path / "url" / "mmllm_xgboost.joblib")

    # Load frozen baseline probabilities for late fusion
    html_preds = pd.read_csv(exp_path / "html" / "mmllm_test_predictions.csv").set_index("sample_id")
    vis_preds = pd.read_csv(exp_path / "vision" / "mmllm_test_predictions.csv").set_index("sample_id")
    fusion_preds = pd.read_csv(exp_path / "fusion" / "mmllm_test_predictions.csv").set_index("sample_id")

    url_thresh = FROZEN_THRESHOLDS["url_xgboost"]
    late_thresh = FROZEN_THRESHOLDS["weighted_late_fusion"]
    w = FROZEN_LATE_FUSION_WEIGHTS

    perturbation_fns = [
        ("query_param_reorder", perturb_url_query_reorder, True, "Reverses order of query parameters for multi-param URLs (strictly label-preserving)"),
        ("add_tracking_param", perturb_url_add_tracking_param, False, "Tracking-parameter augmentation stress test (appends utm_source/utm_medium; semantic equivalence not universally guaranteed for signed/stateful URLs)"),
        ("hostname_case_upper", perturb_url_hostname_case, True, "Converts hostname to uppercase (RFC 1035 / RFC 3986 case-insensitive, strictly label-preserving)"),
        ("scheme_case_upper", perturb_url_scheme_case, True, "Converts scheme to uppercase (RFC 3986 case-insensitive, strictly label-preserving)"),
        ("path_percent_encoding", perturb_url_percent_encoding, False, "Adversarial / encoding stress test (percent-encodes unreserved ASCII path characters; may be rejected by servers or firewalls)"),
    ]

    summary_records = []
    comparison_records = []

    for pert_name, fn, is_label_preserving, desc in perturbation_fns:
        eligible_samples = []
        perturbed_urls = []
        original_urls = []
        sample_ids = []
        true_labels = []

        for _, row in test_df.iterrows():
            sid = str(row["sample_id"])
            u = str(row["url"])
            y = int(row["label"])
            pert_u = fn(u)
            if pert_u is not None and pert_u != u:
                sample_ids.append(sid)
                original_urls.append(u)
                perturbed_urls.append(pert_u)
                true_labels.append(y)

        n_eligible = len(sample_ids)
        if n_eligible == 0:
            logger.warning(f"Perturbation {pert_name} had 0 eligible samples.")
            continue

        # Extract features from perturbed URLs
        feature_rows = [extract_url_features(u) for u in perturbed_urls]
        feat_df = pd.DataFrame(feature_rows)[URL_MODEL_FEATURES]

        # Predict with frozen URL model
        p_url_pert = url_model.predict_proba(feat_df)[:, 1]

        # Evaluate shifts against original predictions
        for i in range(n_eligible):
            sid = sample_ids[i]
            y = true_labels[i]
            p_u_orig = float(fusion_preds.loc[sid, "p_weighted_late"]) # placeholder or check
            # Real original URL prob from fusion_preds or html_preds
            # Actually get from saved URL preds
            # We compute original late prob
            p_h = float(html_preds.loc[sid, "y_prob_random_forest"])
            p_v = float(vis_preds.loc[sid, "y_prob_random_forest"])
            p_late_orig = float(fusion_preds.loc[sid, "p_weighted_late"])
            # Load original p_u
            p_u_orig = (p_late_orig - w["html"] * p_h - w["visual"] * p_v) / w["url"]

            p_u_new = float(p_url_pert[i])
            p_late_new = w["url"] * p_u_new + w["html"] * p_h + w["visual"] * p_v

            pred_u_orig = int(p_u_orig >= url_thresh)
            pred_u_new = int(p_u_new >= url_thresh)
            flip_url = int(pred_u_orig != pred_u_new)

            pred_late_orig = int(p_late_orig >= late_thresh)
            pred_late_new = int(p_late_new >= late_thresh)
            flip_late = int(pred_late_orig != pred_late_new)

            delta_u = p_u_new - p_u_orig
            delta_late = p_late_new - p_late_orig

            comparison_records.append({
                "perturbation": pert_name,
                "sample_id": sid,
                "true_label": y,
                "original_url": original_urls[i],
                "perturbed_url": perturbed_urls[i],
                "p_url_original": p_u_orig,
                "p_url_perturbed": p_u_new,
                "delta_p_url": delta_u,
                "pred_url_original": pred_u_orig,
                "pred_url_perturbed": pred_u_new,
                "flip_url": flip_url,
                "p_late_original": p_late_orig,
                "p_late_perturbed": p_late_new,
                "delta_p_late": delta_late,
                "pred_late_original": pred_late_orig,
                "pred_late_perturbed": pred_late_new,
                "flip_late": flip_late,
                "is_label_preserving": int(is_label_preserving),
            })

        # Summary statistics
        pert_comp = [r for r in comparison_records if r["perturbation"] == pert_name]
        deltas_u = np.array([r["delta_p_url"] for r in pert_comp])
        abs_deltas_u = np.abs(deltas_u)
        flips_u = [r["flip_url"] for r in pert_comp]
        flips_l = [r["flip_late"] for r in pert_comp]

        n_pos_eligible = sum(1 for r in pert_comp if r["true_label"] == 1)
        n_neg_eligible = sum(1 for r in pert_comp if r["true_label"] == 0)

        # Flips from 1 to 0 (evasion) and 0 to 1 (false alarm)
        evasions_u = sum(1 for r in pert_comp if r["true_label"] == 1 and r["pred_url_original"] == 1 and r["pred_url_perturbed"] == 0)
        false_alarms_u = sum(1 for r in pert_comp if r["true_label"] == 0 and r["pred_url_original"] == 0 and r["pred_url_perturbed"] == 1)

        summary_records.append({
            "perturbation": pert_name,
            "description": desc,
            "is_label_preserving": is_label_preserving,
            "eligible_samples": n_eligible,
            "phishing_eligible": n_pos_eligible,
            "legitimate_eligible": n_neg_eligible,
            "mean_abs_delta_url": float(np.mean(abs_deltas_u)),
            "median_abs_delta_url": float(np.median(abs_deltas_u)),
            "max_abs_delta_url": float(np.max(abs_deltas_u)),
            "url_prediction_flips": sum(flips_u),
            "url_flip_rate": float(np.mean(flips_u)),
            "url_evasions": evasions_u,
            "url_false_alarms": false_alarms_u,
            "late_fusion_flips": sum(flips_l),
            "late_fusion_flip_rate": float(np.mean(flips_l)),
        })

    return pd.DataFrame(summary_records), pd.DataFrame(comparison_records)


# ---------------------------------------------------------------------------
# 3. HTML Feature Sensitivity Tests
# ---------------------------------------------------------------------------

def apply_html_sensitivity_tests(
    data_dir: Path | str = "data",
    models_dir: Path | str = "models",
    exp_dir: Path | str = "experiments",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate sensitivity of the HTML Random Forest model and late fusion to
    bounded perturbations on varying test features (html_length, visible_text_length,
    n_text_tokens, n_buttons), accounting for the 17 constant features.
    """
    data_path = Path(data_dir)
    models_path = Path(models_dir)
    exp_path = Path(exp_dir)

    test_df = pd.read_csv(data_path / "splits" / "mmllm" / "test.csv")
    html_feat_df = pd.read_csv(data_path / "processed" / "html_features_mmllm.csv").set_index("sample_id")
    html_model = joblib.load(models_path / "html" / "mmllm_random_forest.joblib")

    url_preds = pd.read_csv(exp_path / "url" / "mmllm_test_predictions.csv").set_index("sample_id")
    vis_preds = pd.read_csv(exp_path / "vision" / "mmllm_test_predictions.csv").set_index("sample_id")
    fusion_preds = pd.read_csv(exp_path / "fusion" / "mmllm_test_predictions.csv").set_index("sample_id")

    sample_ids = test_df["sample_id"].astype(str).tolist()
    feat_cols = list(html_model.feature_names_in_)

    base_X = html_feat_df.loc[sample_ids, feat_cols].copy()
    p_html_orig = html_model.predict_proba(base_X)[:, 1]
    p_late_orig = fusion_preds.loc[sample_ids, "p_weighted_late"].to_numpy(dtype=float)

    varying_cols = ["html_length", "visible_text_length", "n_text_tokens", "n_buttons"]
    w = FROZEN_LATE_FUSION_WEIGHTS
    t_html = FROZEN_THRESHOLDS["html_random_forest"]
    t_late = FROZEN_THRESHOLDS["weighted_late_fusion"]

    scenarios = [
        ("text_length_plus_10pct", "Scales varying text/token features up by +10%", lambda df: df.assign(**{c: df[c] * 1.10 for c in varying_cols})),
        ("text_length_minus_10pct", "Scales varying text/token features down by -10%", lambda df: df.assign(**{c: (df[c] * 0.90).clip(lower=0) for c in varying_cols})),
        ("degenerate_empty_html", "Simulates empty/degenerate HTML by zeroing text features and setting html_missing=1", lambda df: df.assign(html_length=0, visible_text_length=0, n_text_tokens=0, n_buttons=0, html_missing=1)),
    ]

    summary_records = []
    comp_records = []

    for sc_name, sc_desc, transform_fn in scenarios:
        pert_X = transform_fn(base_X.copy())
        p_html_pert = html_model.predict_proba(pert_X)[:, 1]

        # Downstream late fusion with perturbed HTML
        p_u = url_preds.loc[sample_ids, "prob_xgboost"].to_numpy(dtype=float)
        p_v = vis_preds.loc[sample_ids, "y_prob_random_forest"].to_numpy(dtype=float)
        p_late_pert = w["url"] * p_u + w["html"] * p_html_pert + w["visual"] * p_v

        delta_h = p_html_pert - p_html_orig
        delta_l = p_late_pert - p_late_orig

        flips_h = (p_html_orig >= t_html).astype(int) != (p_html_pert >= t_html).astype(int)
        flips_l = (p_late_orig >= t_late).astype(int) != (p_late_pert >= t_late).astype(int)

        for i, sid in enumerate(sample_ids):
            comp_records.append({
                "scenario": sc_name,
                "sample_id": sid,
                "true_label": int(test_df.loc[i, "label"]),
                "p_html_orig": float(p_html_orig[i]),
                "p_html_pert": float(p_html_pert[i]),
                "delta_p_html": float(delta_h[i]),
                "flip_html": int(flips_h[i]),
                "p_late_orig": float(p_late_orig[i]),
                "p_late_pert": float(p_late_pert[i]),
                "delta_p_late": float(delta_l[i]),
                "flip_late": int(flips_l[i]),
            })

        summary_records.append({
            "scenario": sc_name,
            "description": sc_desc,
            "samples_evaluated": len(sample_ids),
            "mean_abs_delta_html": float(np.mean(np.abs(delta_h))),
            "max_abs_delta_html": float(np.max(np.abs(delta_h))),
            "html_prediction_flips": int(np.sum(flips_h)),
            "html_flip_rate": float(np.mean(flips_h)),
            "mean_abs_delta_late": float(np.mean(np.abs(delta_l))),
            "max_abs_delta_late": float(np.max(np.abs(delta_l))),
            "late_fusion_flips": int(np.sum(flips_l)),
            "late_fusion_flip_rate": float(np.mean(flips_l)),
        })

    return pd.DataFrame(summary_records), pd.DataFrame(comp_records)


# ---------------------------------------------------------------------------
# 4. Visual Feature Sensitivity Tests
# ---------------------------------------------------------------------------

def apply_visual_sensitivity_tests(
    data_dir: Path | str = "data",
    models_dir: Path | str = "models",
    exp_dir: Path | str = "experiments",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate sensitivity of the Visual Random Forest model and late fusion to
    bounded feature-space perturbations on the 33 classical descriptors.
    """
    data_path = Path(data_dir)
    models_path = Path(models_dir)
    exp_path = Path(exp_dir)

    rng = np.random.default_rng(seed)

    test_df = pd.read_csv(data_path / "splits" / "mmllm" / "test.csv")
    vis_feat_df = pd.read_csv(data_path / "processed" / "visual_features_mmllm.csv").set_index("sample_id")
    vis_model = joblib.load(models_path / "vision" / "mmllm_random_forest.joblib")

    url_preds = pd.read_csv(exp_path / "url" / "mmllm_test_predictions.csv").set_index("sample_id")
    html_preds = pd.read_csv(exp_path / "html" / "mmllm_test_predictions.csv").set_index("sample_id")
    fusion_preds = pd.read_csv(exp_path / "fusion" / "mmllm_test_predictions.csv").set_index("sample_id")

    sample_ids = test_df["sample_id"].astype(str).tolist()
    feat_cols = list(vis_model.feature_names_in_)

    base_X = vis_feat_df.loc[sample_ids, feat_cols].copy()
    p_vis_orig = vis_model.predict_proba(base_X)[:, 1]
    p_late_orig = fusion_preds.loc[sample_ids, "p_weighted_late"].to_numpy(dtype=float)

    w = FROZEN_LATE_FUSION_WEIGHTS
    t_vis = FROZEN_THRESHOLDS["visual_random_forest"]
    t_late = FROZEN_THRESHOLDS["weighted_late_fusion"]

    scenarios = [
        ("visual_feature_jitter_5pct", "Adds bounded +/- 5% relative Gaussian noise to visual descriptors", 0.05),
        ("visual_feature_jitter_10pct", "Adds bounded +/- 10% relative Gaussian noise to visual descriptors", 0.10),
    ]

    summary_records = []
    comp_records = []

    for sc_name, sc_desc, noise_scale in scenarios:
        # Add bounded relative noise
        noise = rng.normal(0, noise_scale, size=base_X.shape)
        pert_X = base_X * (1.0 + noise)
        p_vis_pert = vis_model.predict_proba(pert_X)[:, 1]

        p_u = url_preds.loc[sample_ids, "prob_xgboost"].to_numpy(dtype=float)
        p_h = html_preds.loc[sample_ids, "y_prob_random_forest"].to_numpy(dtype=float)
        p_late_pert = w["url"] * p_u + w["html"] * p_h + w["visual"] * p_vis_pert

        delta_v = p_vis_pert - p_vis_orig
        delta_l = p_late_pert - p_late_orig

        flips_v = (p_vis_orig >= t_vis).astype(int) != (p_vis_pert >= t_vis).astype(int)
        flips_l = (p_late_orig >= t_late).astype(int) != (p_late_pert >= t_late).astype(int)

        for i, sid in enumerate(sample_ids):
            comp_records.append({
                "scenario": sc_name,
                "sample_id": sid,
                "true_label": int(test_df.loc[i, "label"]),
                "p_vis_orig": float(p_vis_orig[i]),
                "p_vis_pert": float(p_vis_pert[i]),
                "delta_p_vis": float(delta_v[i]),
                "flip_vis": int(flips_v[i]),
                "p_late_orig": float(p_late_orig[i]),
                "p_late_pert": float(p_late_pert[i]),
                "delta_p_late": float(delta_l[i]),
                "flip_late": int(flips_l[i]),
            })

        summary_records.append({
            "scenario": sc_name,
            "description": sc_desc,
            "samples_evaluated": len(sample_ids),
            "mean_abs_delta_vis": float(np.mean(np.abs(delta_v))),
            "max_abs_delta_vis": float(np.max(np.abs(delta_v))),
            "visual_prediction_flips": int(np.sum(flips_v)),
            "visual_flip_rate": float(np.mean(flips_v)),
            "mean_abs_delta_late": float(np.mean(np.abs(delta_l))),
            "max_abs_delta_late": float(np.max(np.abs(delta_l))),
            "late_fusion_flips": int(np.sum(flips_l)),
            "late_fusion_flip_rate": float(np.mean(flips_l)),
        })

    return pd.DataFrame(summary_records), pd.DataFrame(comp_records)


# ---------------------------------------------------------------------------
# 5. Modality Ablation Experiments
# ---------------------------------------------------------------------------

def evaluate_modality_ablations(
    data_dir: Path | str = "data",
    exp_dir: Path | str = "experiments",
) -> pd.DataFrame:
    """
    Evaluate unimodal baselines and missing-modality configurations where weights
    are renormalized across surviving modalities (labelled explicitly as experimental ablations).
    """
    data_path = Path(data_dir)
    exp_path = Path(exp_dir)

    test_df = pd.read_csv(data_path / "splits" / "mmllm" / "test.csv")
    y_true = test_df["label"].to_numpy(dtype=int)
    sample_ids = test_df["sample_id"].astype(str).tolist()

    url_preds = pd.read_csv(exp_path / "url" / "mmllm_test_predictions.csv").set_index("sample_id")
    html_preds = pd.read_csv(exp_path / "html" / "mmllm_test_predictions.csv").set_index("sample_id")
    vis_preds = pd.read_csv(exp_path / "vision" / "mmllm_test_predictions.csv").set_index("sample_id")

    p_u = url_preds.loc[sample_ids, "prob_xgboost"].to_numpy(dtype=float)
    p_h = html_preds.loc[sample_ids, "y_prob_random_forest"].to_numpy(dtype=float)
    p_v = vis_preds.loc[sample_ids, "y_prob_random_forest"].to_numpy(dtype=float)

    # Ablation weight schemes
    # Surviving weights normalized to sum to 1.0
    # Original weights: w_u=0.45, w_h=0.25, w_v=0.30
    ablations = [
        ("Full Multimodal (Baseline)", p_u * 0.45 + p_h * 0.25 + p_v * 0.30, 0.39, "Complete primary weighted late fusion (w=[0.45, 0.25, 0.30])"),
        ("URL Only", p_u, 0.55, "Unimodal URL XGBoost baseline"),
        ("HTML Only", p_h, 0.37, "Unimodal HTML Random Forest baseline"),
        ("Visual Only", p_v, 0.40, "Unimodal Visual Random Forest baseline"),
        ("Missing URL (HTML + Visual)", (0.25 / 0.55) * p_h + (0.30 / 0.55) * p_v, 0.39, "Ablation: URL unavailable; renormalized w_html=0.455, w_vis=0.545"),
        ("Missing HTML (URL + Visual)", (0.45 / 0.75) * p_u + (0.30 / 0.75) * p_v, 0.39, "Ablation: HTML unavailable; renormalized w_url=0.600, w_vis=0.400"),
        ("Missing Visual (URL + HTML)", (0.45 / 0.70) * p_u + (0.25 / 0.70) * p_h, 0.39, "Ablation: Visual unavailable; renormalized w_url=0.643, w_html=0.357"),
    ]

    records = []
    for name, probs, thresh, notes in ablations:
        m = compute_classification_metrics(y_true, probs, threshold=thresh)
        cm = m["confusion_matrix"]
        records.append({
            "ablation_name": name,
            "threshold_used": thresh,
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
            "weights_renormalized": bool(name.startswith("Missing") or name.startswith("Full")),
            "threshold_fixed_at_0_39": bool(thresh == 0.39),
            "fair_comparison_note": "Ablated models evaluate dropped-modality behavior under the frozen 0.39 threshold with surviving weights renormalized; they do not represent re-tuned optimal sub-models.",
            "notes": notes,
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 6. Policy Quarantine Verification
# ---------------------------------------------------------------------------

def verify_policy_quarantine() -> Dict[str, Any]:
    """
    Test missing and corrupt modality safeguards in the Phase 8 response policy simulator.
    Ensures that missing inputs route strictly to REVIEW_REQUIRED and are never treated as zero.
    """
    scorer = RiskScorer()
    config = PolicyConfiguration(warning_threshold=0.1765, block_threshold=0.6097)
    policy = ResponsePolicy(config)

    test_cases = [
        ("missing_url", None, 0.40, 0.30, "Missing URL probability"),
        ("nan_url", float("nan"), 0.40, 0.30, "NaN URL probability"),
        ("missing_html", 0.50, None, 0.30, "Missing HTML probability"),
        ("missing_visual", 0.50, 0.40, None, "Missing Visual probability"),
        ("all_missing", None, None, None, "All modalities missing"),
        ("invalid_high_prob", 1.50, 0.40, 0.30, "Out-of-bounds probability > 1.0"),
        ("invalid_neg_prob", -0.20, 0.40, 0.30, "Out-of-bounds probability < 0.0"),
    ]

    quarantine_results = []
    all_passed = True

    for name, p_u, p_h, p_v, desc in test_cases:
        p_fused = 0.5 if (p_u is not None and not (isinstance(p_u, float) and np.isnan(p_u)) and 0 <= p_u <= 1) else float("nan")
        record = scorer.compute_sample_risk(
            sample_id=f"test_quarantine_{name}",
            p_fused=p_fused,
            p_url=p_u,
            p_html=p_h,
            p_vis=p_v,
        )
        decision = policy.evaluate_record(record)
        is_routed_review = (decision.policy_outcome == PolicyOutcome.REVIEW_REQUIRED)
        is_incomplete = (decision.evidence_quality != "COMPLETE")

        case_passed = is_routed_review and is_incomplete
        if not case_passed:
            all_passed = False

        quarantine_results.append({
            "case_name": name,
            "description": desc,
            "policy_outcome": decision.policy_outcome.value,
            "evidence_quality": decision.evidence_quality,
            "risk_score": decision.risk_score,
            "reason_codes": decision.reason_codes,
            "safeguard_verified": case_passed,
        })

    return {
        "all_quarantine_safeguards_verified": all_passed,
        "cases_tested": len(test_cases),
        "results": quarantine_results,
    }
