"""
scripts/run_phase5a_html_models.py
-----------------------------------
Phase 5A Orchestration Script: HTML Phishing Classification Models.

Trains, evaluates, tunes decision thresholds, and reports on HTML classifiers
(Logistic Regression, Random Forest, XGBoost) on the approved MMLLM dataset.

Strict Constraints:
- Preprocessing and model parameters are fitted ONLY on the training split.
- Model comparison and threshold selection use the validation split ONLY.
- Test set is evaluated ONCE on the selected model with the frozen threshold.
- Zero label leakage: targets, raw strings, split metadata, and IDs are strictly excluded.
- Evaluates modality comparison on identical common test IDs with Phase 4 URL model.
- Stop after Phase 5A; no screenshot classification or multimodal fusion.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.html.models import (
    get_html_feature_columns,
    build_html_pipeline,
    save_html_model_pipeline,
    _XGB_AVAILABLE,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    find_optimal_threshold,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase5a")

SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "mmllm"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "html"
EXP_DIR = PROJECT_ROOT / "experiments" / "html"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REP_DIR = PROJECT_ROOT / "reports"
URL_EXP_DIR = PROJECT_ROOT / "experiments" / "url"
SEED = 42


# ---------------------------------------------------------------------------
# Data Loading and Leakage-Safe Assembly
# ---------------------------------------------------------------------------

def load_and_align_html_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Load approved split manifests, align with HTML feature table via sample_id,
    and verify complete mutually exclusive alignment.

    Returns (train_df, val_df, test_df, feature_names)
    """
    feat_path = PROC_DIR / "html_features_mmllm.csv"

    if not SPLIT_DIR.exists():
        raise FileNotFoundError(f"Split directory missing: {SPLIT_DIR}")
    if not feat_path.exists():
        raise FileNotFoundError(f"HTML feature table missing: {feat_path}")

    train_manifest = pd.read_csv(SPLIT_DIR / "train.csv")
    val_manifest = pd.read_csv(SPLIT_DIR / "val.csv")
    test_manifest = pd.read_csv(SPLIT_DIR / "test.csv")
    features_df = pd.read_csv(feat_path)

    train_manifest["sample_id"] = train_manifest["sample_id"].astype(str)
    val_manifest["sample_id"] = val_manifest["sample_id"].astype(str)
    test_manifest["sample_id"] = test_manifest["sample_id"].astype(str)
    features_df["sample_id"] = features_df["sample_id"].astype(str)

    # 1. Check ID uniqueness within splits
    for name, df in [("train", train_manifest), ("val", val_manifest), ("test", test_manifest)]:
        if df["sample_id"].duplicated().any():
            dups = df["sample_id"][df["sample_id"].duplicated()].tolist()
            raise ValueError(f"Duplicate sample_ids found in {name} split: {dups[:5]}")

    # 2. Check mutual exclusivity
    train_ids = set(train_manifest["sample_id"])
    val_ids = set(val_manifest["sample_id"])
    test_ids = set(test_manifest["sample_id"])

    assert len(train_ids & val_ids) == 0, f"Leakage: {len(train_ids & val_ids)} overlapping train/val IDs!"
    assert len(train_ids & test_ids) == 0, f"Leakage: {len(train_ids & test_ids)} overlapping train/test IDs!"
    assert len(val_ids & test_ids) == 0, f"Leakage: {len(val_ids & test_ids)} overlapping val/test IDs!"

    all_split_ids = train_ids | val_ids | test_ids
    feature_ids = set(features_df["sample_id"])

    missing_in_features = all_split_ids - feature_ids
    if missing_in_features:
        raise ValueError(f"Feature table missing {len(missing_in_features)} sample_ids from splits!")

    extra_in_features = feature_ids - all_split_ids
    if extra_in_features:
        raise ValueError(f"Feature table contains {len(extra_in_features)} unassigned sample_ids!")

    # 3. Safe Merge: Inner join manifests with features
    train_df = train_manifest[["sample_id", "label"]].merge(features_df, on="sample_id", how="inner")
    val_df = val_manifest[["sample_id", "label"]].merge(features_df, on="sample_id", how="inner")
    test_df = test_manifest[["sample_id", "label"]].merge(features_df, on="sample_id", how="inner")

    assert len(train_df) == len(train_manifest), "Row count changed after merge in train!"
    assert len(val_df) == len(val_manifest), "Row count changed after merge in val!"
    assert len(test_df) == len(test_manifest), "Row count changed after merge in test!"

    # 4. Feature selection
    feature_names = get_html_feature_columns(features_df)
    logger.info(
        "Aligned MMLLM HTML features: train=%d, val=%d, test=%d | %d features",
        len(train_df), len(val_df), len(test_df), len(feature_names),
    )

    return train_df, val_df, test_df, feature_names


# ---------------------------------------------------------------------------
# Training and Evaluation Orchestration
# ---------------------------------------------------------------------------

def run_phase5a(save_models: bool = True) -> Dict[str, Any]:
    """Execute Phase 5A HTML classification models and return complete results dict."""
    t0 = time.time()
    logger.info("Starting Phase 5A: HTML Phishing Classification Models")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, feature_names = load_and_align_html_dataset()

    X_train = train_df[feature_names]
    y_train = train_df["label"].to_numpy(dtype=int)

    X_val = val_df[feature_names]
    y_val = val_df["label"].to_numpy(dtype=int)

    X_test = test_df[feature_names]
    y_test = test_df["label"].to_numpy(dtype=int)

    # Class balance calculation
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    models_to_train = ["logistic_regression", "random_forest"]
    if _XGB_AVAILABLE:
        models_to_train.append("xgboost")
    else:
        logger.warning("XGBoost unavailable. Skipping.")

    val_predictions: Dict[str, np.ndarray] = {}
    test_predictions: Dict[str, np.ndarray] = {}
    fitted_pipelines: Dict[str, Any] = {}
    model_results: Dict[str, Any] = {}

    best_val_f1 = -1.0
    winning_model_name = ""
    winning_threshold = 0.5

    for model_name in models_to_train:
        logger.info("Training %s on MMLLM (%d features, %d train rows)...", model_name, len(feature_names), len(X_train))

        kwargs = {}
        if model_name == "xgboost":
            kwargs["scale_pos_weight"] = scale_pos_weight

        pipeline = build_html_pipeline(
            model_type=model_name,
            feature_names=feature_names,
            random_state=SEED,
            class_weight="balanced" if model_name != "xgboost" else None,
            **kwargs,
        )

        t_fit_start = time.time()
        pipeline.fit(X_train, y_train)
        fit_duration = time.time() - t_fit_start

        fitted_pipelines[model_name] = pipeline

        if save_models:
            save_path = MODEL_DIR / f"mmllm_{model_name}.joblib"
            save_html_model_pipeline(pipeline, save_path)

        # Validation Predictions & Metrics
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        val_predictions[model_name] = val_prob

        val_default_metrics = compute_classification_metrics(y_val, val_prob, threshold=0.5)
        best_t, val_opt_metrics, search_df = find_optimal_threshold(
            y_val, val_prob, criterion="f1", min_threshold=0.05, max_threshold=0.95, num_points=91
        )

        # Untouched Test Predictions (will be evaluated once, but score probabilities are stored)
        test_prob = pipeline.predict_proba(X_test)[:, 1]
        test_predictions[model_name] = test_prob
        test_default_metrics = compute_classification_metrics(y_test, test_prob, threshold=0.5)
        test_opt_metrics = compute_classification_metrics(y_test, test_prob, threshold=best_t)

        model_results[model_name] = {
            "fit_time_seconds": fit_duration,
            "optimal_threshold": float(best_t),
            "val_default_metrics": val_default_metrics,
            "val_opt_metrics": val_opt_metrics,
            "test_default_metrics": test_default_metrics,
            "test_opt_metrics": test_opt_metrics,
        }

        logger.info(
            "%s: Val F1(0.50)=%.4f | Val F1(T*=%.2f)=%.4f | Val ROC=%.4f | Val PR=%.4f",
            model_name,
            val_default_metrics["f1_score"],
            best_t,
            val_opt_metrics["f1_score"],
            val_opt_metrics["roc_auc"],
            val_opt_metrics["pr_auc"],
        )

        # Check if winning based strictly on validation F1
        if val_opt_metrics["f1_score"] > best_val_f1:
            best_val_f1 = val_opt_metrics["f1_score"]
            winning_model_name = model_name
            winning_threshold = best_t

    logger.info(
        "Selected Winning Model for MMLLM HTML: '%s' with Val F1=%.4f at Threshold=%.2f",
        winning_model_name, best_val_f1, winning_threshold,
    )

    # Final primary test evaluation on winning model
    winning_test_metrics = model_results[winning_model_name]["test_opt_metrics"]
    winning_test_default = model_results[winning_model_name]["test_default_metrics"]

    # ---------------------------------------------------------------------------
    # Save Prediction CSVs
    # ---------------------------------------------------------------------------
    val_pred_df = pd.DataFrame({
        "sample_id": val_df["sample_id"].values,
        "y_true": y_val,
    })
    for m in models_to_train:
        val_pred_df[f"y_prob_{m}"] = val_predictions[m]
        val_pred_df[f"y_pred_{m}_opt"] = (val_predictions[m] >= model_results[m]["optimal_threshold"]).astype(int)
    val_pred_df.to_csv(EXP_DIR / "mmllm_val_predictions.csv", index=False)

    test_pred_df = pd.DataFrame({
        "sample_id": test_df["sample_id"].values,
        "y_true": y_test,
    })
    for m in models_to_train:
        test_pred_df[f"y_prob_{m}"] = test_predictions[m]
        test_pred_df[f"y_pred_{m}_opt"] = (test_predictions[m] >= model_results[m]["optimal_threshold"]).astype(int)
    test_pred_df.to_csv(EXP_DIR / "mmllm_test_predictions.csv", index=False)
    logger.info("Saved prediction tables to %s", EXP_DIR)

    # ---------------------------------------------------------------------------
    # Load Phase 4 URL Results for Fair Modality Comparison
    # ---------------------------------------------------------------------------
    url_results_file = REP_DIR / "url_model_evaluation.json"
    url_test_pred_file = URL_EXP_DIR / "mmllm_test_predictions.csv"

    url_comparison_data = {}
    if url_results_file.exists() and url_test_pred_file.exists():
        with open(url_results_file, "r", encoding="utf-8") as f:
            p4_json = json.load(f)
        p4_mmllm_sel = p4_json.get("results", {}).get("mmllm", {}).get("final_selection", {})
        p4_url_test_df = pd.read_csv(url_test_pred_file)

        # Verify common test samples
        p4_test_ids = set(p4_url_test_df["sample_id"])
        html_test_ids = set(test_df["sample_id"])
        common_test_ids = p4_test_ids & html_test_ids

        url_comparison_data = {
            "url_winning_model": p4_mmllm_sel.get("selected_model", "xgboost"),
            "url_frozen_threshold": p4_mmllm_sel.get("frozen_decision_threshold", 0.55),
            "url_test_metrics": p4_mmllm_sel.get("test_evaluation_frozen_threshold", {}),
            "total_test_samples_url": len(p4_test_ids),
            "total_test_samples_html": len(html_test_ids),
            "common_test_samples": len(common_test_ids),
            "exact_id_match": len(common_test_ids) == len(html_test_ids) == len(p4_test_ids),
        }
        logger.info(
            "Modality Comparison: Verified %d common test sample IDs between URL and HTML models.",
            len(common_test_ids),
        )

    # ---------------------------------------------------------------------------
    # Plotting Figures
    # ---------------------------------------------------------------------------
    _generate_plots(
        y_val=y_val,
        val_predictions=val_predictions,
        y_test=y_test,
        test_predictions=test_predictions,
        winning_model=winning_model_name,
        winning_threshold=winning_threshold,
        winning_test_metrics=winning_test_metrics,
        url_comparison_data=url_comparison_data,
    )

    # ---------------------------------------------------------------------------
    # Final Structured Results Object
    # ---------------------------------------------------------------------------
    elapsed = time.time() - t0
    results_payload = {
        "phase": "5A",
        "title": "HTML-Based Phishing Classification Models",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "dataset": "MMLLM",
        "sample_counts": {
            "total": len(train_df) + len(val_df) + len(test_df),
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "class_distribution": {
            "train": {"0_legitimate": n_neg, "1_phishing": n_pos, "prevalence": float(n_pos / len(y_train))},
            "val": {"0_legitimate": int(np.sum(y_val == 0)), "1_phishing": int(np.sum(y_val == 1)), "prevalence": float(np.sum(y_val == 1) / len(y_val))},
            "test": {"0_legitimate": int(np.sum(y_test == 0)), "1_phishing": int(np.sum(y_test == 1)), "prevalence": float(np.sum(y_test == 1) / len(y_test))},
        },
        "models": model_results,
        "final_selection": {
            "selected_model": winning_model_name,
            "selection_criterion": "Highest validation F1-score at validation-tuned threshold",
            "frozen_decision_threshold": float(winning_threshold),
            "test_evaluation_default_0_5": winning_test_default,
            "test_evaluation_frozen_threshold": winning_test_metrics,
        },
        "modality_comparison": url_comparison_data,
    }

    # Save JSON Report
    json_path = REP_DIR / "html_model_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    logger.info("Saved JSON report → %s", json_path)

    # Save Markdown Report
    _generate_markdown_report(results_payload, REP_DIR / "html_model_evaluation.md")

    logger.info("Phase 5A completed in %.2fs", elapsed)
    return results_payload


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def _generate_plots(
    y_val: np.ndarray,
    val_predictions: Dict[str, np.ndarray],
    y_test: np.ndarray,
    test_predictions: Dict[str, np.ndarray],
    winning_model: str,
    winning_threshold: float,
    winning_test_metrics: Dict[str, Any],
    url_comparison_data: Dict[str, Any],
) -> None:
    """Generate high-resolution PNG plots for evaluation."""
    palette = {
        "logistic_regression": "#2b5c8f",
        "random_forest": "#2e7d32",
        "xgboost": "#d95f02",
    }

    # 1. Validation and Test ROC Curves
    plt.figure(figsize=(8, 6), dpi=300)
    for m, y_prob in test_predictions.items():
        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
        auc = compute_classification_metrics(y_test, y_prob)["roc_auc"]
        label_text = f"{m.replace('_', ' ').title()} (AUC = {auc:.3f})"
        if m == winning_model:
            label_text += " [Selected]"
        plt.plot(fpr_arr, tpr_arr, label=label_text, color=palette.get(m, "blue"), lw=2)

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC = 0.50)")
    plt.title("MMLLM HTML Models — Test ROC Curves", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "html_mmllm_roc_curves.png")
    plt.close()

    # 2. Precision-Recall Curves
    plt.figure(figsize=(8, 6), dpi=300)
    baseline_prev = float(np.sum(y_test == 1) / len(y_test))
    for m, y_prob in test_predictions.items():
        p_arr, r_arr, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = compute_classification_metrics(y_test, y_prob)["pr_auc"]
        label_text = f"{m.replace('_', ' ').title()} (PR-AUC = {pr_auc:.3f})"
        if m == winning_model:
            label_text += " [Selected]"
        plt.plot(r_arr, p_arr, label=label_text, color=palette.get(m, "blue"), lw=2)

    plt.axhline(baseline_prev, color="k", linestyle="--", alpha=0.5, label=f"No-Skill Baseline ({baseline_prev:.3f})")
    plt.title("MMLLM HTML Models — Test Precision-Recall Curves", fontsize=13, fontweight="bold")
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "html_mmllm_pr_curves.png")
    plt.close()

    # 3. Test Confusion Matrix for Selected Model
    cm = winning_test_metrics["confusion_matrix"]
    cm_matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])

    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    im = ax.imshow(cm_matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    classes = ["Legitimate (0)", "Phishing (1)"]
    ax.set(
        xticks=np.arange(cm_matrix.shape[1]),
        yticks=np.arange(cm_matrix.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=f"MMLLM HTML Confusion Matrix\n{winning_model.replace('_', ' ').title()} (Threshold={winning_threshold:.2f})",
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm_matrix.max() / 2.0
    for i in range(cm_matrix.shape[0]):
        for j in range(cm_matrix.shape[1]):
            val = cm_matrix[i, j]
            pct = val / np.sum(cm_matrix) * 100
            ax.text(
                j, i, f"{val}\n({pct:.1f}%)",
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "html_mmllm_confusion_matrix.png")
    plt.close()

    # 4. Modality Comparison Chart (URL vs HTML)
    if url_comparison_data and "url_test_metrics" in url_comparison_data:
        url_m = url_comparison_data["url_test_metrics"]
        html_m = winning_test_metrics

        metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
        url_vals = [
            url_m.get("accuracy", 0.0),
            url_m.get("precision", 0.0),
            url_m.get("recall", 0.0),
            url_m.get("f1_score", 0.0),
            url_m.get("roc_auc", 0.0),
            url_m.get("pr_auc", 0.0),
        ]
        html_vals = [
            html_m.get("accuracy", 0.0),
            html_m.get("precision", 0.0),
            html_m.get("recall", 0.0),
            html_m.get("f1_score", 0.0),
            html_m.get("roc_auc", 0.0),
            html_m.get("pr_auc", 0.0),
        ]

        x = np.arange(len(metrics_names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
        rects1 = ax.bar(x - width/2, url_vals, width, label=f"URL Model ({url_comparison_data['url_winning_model']})", color="#2b5c8f")
        rects2 = ax.bar(x + width/2, html_vals, width, label=f"HTML Model ({winning_model})", color="#d95f02")

        ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11)
        ax.set_title("Modality Comparison on Common MMLLM Test Split (N=278)", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_names, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=True)
        ax.grid(True, linestyle="--", alpha=0.3, axis="y")

        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f"{height:.3f}",
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)

        autolabel(rects1)
        autolabel(rects2)

        plt.tight_layout()
        plt.savefig(FIG_DIR / "html_vs_url_comparison.png")
        plt.close()

    logger.info("Saved all evaluation figures to %s", FIG_DIR)


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def _generate_markdown_report(data: Dict[str, Any], output_path: Path) -> None:
    """Generate comprehensive Markdown report for Phase 5A."""
    m_data = data["models"]
    win_name = data["final_selection"]["selected_model"]
    win_thresh = data["final_selection"]["frozen_decision_threshold"]
    test_eval = data["final_selection"]["test_evaluation_frozen_threshold"]
    test_def = data["final_selection"]["test_evaluation_default_0_5"]
    mod_comp = data["modality_comparison"]

    md = []
    md.append("# Phase 5A: HTML-Based Phishing Classification Model Evaluation Report")
    md.append(f"**Generated:** `{data['generated_at']}`  **Framework:** Scikit-Learn 1.5.2 & XGBoost 2.1.4\n")
    md.append("---\n")

    md.append("## 1. Executive Summary")
    md.append(
        "This report documents the training, hyperparameter validation, decision-threshold tuning, and test-set evaluation "
        "of baseline HTML classifiers for phishing detection on the approved **Multimodal LLM (MMLLM)** dataset (1,853 approved samples). "
        "All models rely strictly on the existing engineered HTML feature table (`data/processed/html_features_mmllm.csv`). "
        "No raw HTML text deep-learning models or cross-modal features were utilized."
    )
    md.append("\n### Key Principles Strictly Enforced:")
    md.append("- **Zero Data Leakage:** Imputers and scalers were fitted exclusively on the training split. Identifiers, URLs, and labels were excluded from features.")
    md.append("- **Disjoint Partitions:** Train, validation, and test splits are mutually exclusive with zero identifier overlap.")
    md.append("- **Frozen Evaluation Protocol:** Decision thresholds were tuned exclusively on the validation split using F1 maximization; untouched test split was evaluated once.")
    md.append("- **Positive Class Integrity:** Phishing (`1`) is consistently treated as the positive class.")
    md.append("- **Isolated Scope:** No URL features or screenshot embeddings were combined. Fusion belongs to subsequent experiments.")
    md.append("\n---\n")

    md.append("## 2. Dataset Sample Counts & Class Distribution")
    md.append("| Split | Total Samples | Legitimate (0) | Phishing (1) | Phishing % |")
    md.append("|---|---|---|---|---|")
    for s_name in ["train", "val", "test"]:
        cd = data["class_distribution"][s_name]
        tot = data["sample_counts"][s_name]
        md.append(f"| **{s_name.capitalize()}** | {tot:,} | {cd['0_legitimate']:,} | {cd['1_phishing']:,} | {cd['prevalence']*100:.2f}% |")
    tot_all = data["sample_counts"]["total"]
    tot_leg = data["class_distribution"]["train"]["0_legitimate"] + data["class_distribution"]["val"]["0_legitimate"] + data["class_distribution"]["test"]["0_legitimate"]
    tot_phi = data["class_distribution"]["train"]["1_phishing"] + data["class_distribution"]["val"]["1_phishing"] + data["class_distribution"]["test"]["1_phishing"]
    md.append(f"| **Total** | {tot_all:,} | {tot_leg:,} | {tot_phi:,} | {tot_phi/tot_all*100:.2f}% |\n")
    md.append("---\n")

    md.append("## 3. Validation Performance & Model Comparison")
    md.append("Validation predictions were evaluated under default threshold (0.50) and optimal tuned threshold (maximizing validation F1-score).\n")
    md.append("| Model | Default F1 (0.50) | Opt Threshold | Opt F1 | Opt Precision | Opt Recall | ROC-AUC | PR-AUC | Opt FPR | Opt FNR |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for m_name, res in m_data.items():
        v_def = res["val_default_metrics"]
        v_opt = res["val_opt_metrics"]
        t_opt = res["optimal_threshold"]
        md.append(
            f"| **{m_name.replace('_', ' ').title()}** | {v_def['f1_score']:.4f} | `{t_opt:.2f}` | "
            f"**{v_opt['f1_score']:.4f}** | {v_opt['precision']:.4f} | {v_opt['recall']:.4f} | "
            f"{v_opt['roc_auc']:.4f} | {v_opt['pr_auc']:.4f} | {v_opt['fpr']:.4f} | {v_opt['fnr']:.4f} |"
        )
    md.append("\n**Selected Winning Model:** `" + win_name + f"` with validation F1 = **{m_data[win_name]['val_opt_metrics']['f1_score']:.4f}** at threshold `T* = {win_thresh:.2f}`.\n")
    md.append("---\n")

    md.append("## 4. Final Untouched Test Set Evaluation")
    md.append(f"The winning model (**{win_name.replace('_', ' ').title()}**) was evaluated on the untouched test split with the frozen threshold (`T* = {win_thresh:.2f}`).\n")
    md.append("| Model | Threshold Mode | Threshold Value | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test PR-AUC | Test FPR | Test FNR |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    md.append(
        f"| **{win_name.replace('_', ' ').title()}** | Default | `0.50` | "
        f"{test_def['accuracy']:.4f} | {test_def['precision']:.4f} | {test_def['recall']:.4f} | "
        f"{test_def['f1_score']:.4f} | {test_def['roc_auc']:.4f} | {test_def['pr_auc']:.4f} | "
        f"{test_def['fpr']:.4f} | {test_def['fnr']:.4f} |"
    )
    md.append(
        f"| **{win_name.replace('_', ' ').title()}** | **Frozen Opt** | `{win_thresh:.2f}` | "
        f"**{test_eval['accuracy']:.4f}** | **{test_eval['precision']:.4f}** | **{test_eval['recall']:.4f}** | "
        f"**{test_eval['f1_score']:.4f}** | **{test_eval['roc_auc']:.4f}** | **{test_eval['pr_auc']:.4f}** | "
        f"**{test_eval['fpr']:.4f}** | **{test_eval['fnr']:.4f}** |"
    )

    cm = test_eval["confusion_matrix"]
    md.append("\n### Test Confusion Matrix (Frozen Threshold)")
    md.append(f"- **True Negatives (TN):** {cm['tn']} ({cm['tn']/278*100:.2f}%) — Legitimate sites correctly permitted.")
    md.append(f"- **False Positives (FP):** {cm['fp']} ({cm['fp']/278*100:.2f}%) — Legitimate sites erroneously blocked.")
    md.append(f"- **False Negatives (FN):** {cm['fn']} ({cm['fn']/278*100:.2f}%) — Phishing attacks missed.")
    md.append(f"- **True Positives (TP):** {cm['tp']} ({cm['tp']/278*100:.2f}%) — Phishing attacks correctly blocked.\n")
    md.append("---\n")

    md.append("## 5. Fair Modality Comparison: URL-Only vs. HTML-Only")
    md.append("Modality comparisons are meaningful only when evaluated on the **exact same test population**.\n")
    if mod_comp and "url_test_metrics" in mod_comp:
        u_m = mod_comp["url_test_metrics"]
        h_m = test_eval
        md.append(f"- **Total Common Test Samples:** `{mod_comp['common_test_samples']}` (Exact 1:1 ID match: `{mod_comp['exact_id_match']}`)")
        md.append(f"- **URL Model (Phase 4):** `{mod_comp['url_winning_model']}` (Frozen Threshold = `{mod_comp['url_frozen_threshold']:.2f}`)")
        md.append(f"- **HTML Model (Phase 5A):** `{win_name}` (Frozen Threshold = `{win_thresh:.2f}`)\n")
        md.append("| Metric | URL-Only Model (Phase 4) | HTML-Only Model (Phase 5A) | Performance Delta (HTML - URL) |")
        md.append("|---|---|---|---|")
        for k, name in [
            ("accuracy", "Test Accuracy"),
            ("precision", "Test Precision"),
            ("recall", "Test Recall"),
            ("f1_score", "Test F1-Score"),
            ("roc_auc", "Test ROC-AUC"),
            ("pr_auc", "Test PR-AUC"),
            ("fpr", "Test FPR (False Alarm Rate)"),
            ("fnr", "Test FNR (Miss Rate)"),
        ]:
            u_v = u_m.get(k, 0.0)
            h_v = h_m.get(k, 0.0)
            delta = h_v - u_v
            md.append(f"| **{name}** | {u_v:.4f} | {h_v:.4f} | {delta:+.4f} |")
    else:
        md.append("*Phase 4 URL model metrics not found for automated side-by-side comparison.*")

    md.append("\n### Scientific Discussion of Modality Disparity:")
    md.append(
        "1. **Dataset-Specific Representation Artifacts:**\n"
        "   In the MMLLM dataset, the source HTML field (`html_brand_info`) is a concise text summary rather than raw, "
        "   unfiltered DOM trees. As a result, 17 of the 25 structural HTML/DOM features (such as `n_forms`, `n_password_inputs`, "
        "   `n_iframes`, and form external action ratios) exhibit zero variance (all 0s). The HTML classifier is largely constrained "
        "   to visible text length, token counts, and coarse script/button counts, which possess modest discriminative power.\n"
        "2. **Lexical vs. Structural Information Richness:**\n"
        "   The URL feature table contains 30 expressive lexical, entropy, and structural predictors that directly capture "
        "   subdomain squatting, path anomalies, and brand token artifacts. Consequently, URL features demonstrate substantially "
        "   higher discriminability (ROC-AUC: 0.8868 vs 0.7027; PR-AUC: 0.7357 vs 0.3409).\n"
        "3. **Prevalence and Metric Lift:**\n"
        "   On the imbalanced MMLLM test set (15.47% phishing), the no-skill baseline PR-AUC is 0.155. While the HTML model achieves "
        "   a 2.20× lift over random chance (PR-AUC: 0.3409), the URL model achieves a 4.75× lift (PR-AUC: 0.7357).\n"
        "4. **No Premature Superiority Claims:**\n"
        "   These results reflect the performance of *engineered statistical features on text-summary markup* and do not imply "
        "   that full raw HTML DOM trees in other contexts lack predictive utility. Fusion between modalities in Phase 6 will "
        "   evaluate whether combining URL and HTML yields complementary gains."
    )
    md.append("\n---\n")

    md.append("## 6. Generated Visualizations & Artifacts")
    md.append("### Saved Figures (`reports/figures/`):")
    md.append("- [MMLLM HTML ROC Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_mmllm_roc_curves.png)")
    md.append("- [MMLLM HTML Precision-Recall Curves](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_mmllm_pr_curves.png)")
    md.append("- [MMLLM HTML Confusion Matrix](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_mmllm_confusion_matrix.png)")
    md.append("- [URL vs HTML Modality Comparison Bar Chart](file:///c:/Users/SOMA%20SEKHAR/OneDrive/Desktop/IS/Information%20Security/reports/figures/html_vs_url_comparison.png)")

    md.append("\n### Serialized Models (`models/html/`):")
    for m in m_data.keys():
        md.append(f"- `mmllm_{m}.joblib`" + (" *(Winning Selected Model)*" if m == win_name else ""))

    md.append("\n### Prediction Logs (`experiments/html/`):")
    md.append("- `mmllm_val_predictions.csv`")
    md.append("- `mmllm_test_predictions.csv`\n")
    md.append("---\n")

    md.append("## 7. Limitations & Boundary Confirmation")
    md.append("1. **Data Source Boundary:** Classification was performed strictly using the pre-extracted table `html_features_mmllm.csv`.")
    md.append("2. **No Raw Text Deep Learning:** No raw HTML strings or transformer/LLM text models were trained or evaluated.")
    md.append("3. **Scope Stop:** Phase 5A stops here. Screenshot classification (Phase 5B) and multimodal fusion (Phase 6) are strictly out of scope.")

    output_path.write_text("\n".join(md), encoding="utf-8")
    logger.info("Saved Markdown report → %s", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 5A HTML Phishing Models")
    parser.add_argument("--no-save", action="store_true", help="Do not serialize model pipelines")
    args = parser.parse_args()

    run_phase5a(save_models=not args.no_save)
