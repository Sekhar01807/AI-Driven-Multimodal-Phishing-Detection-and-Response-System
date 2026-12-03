"""
src/evaluation/metrics.py
-------------------------
Standardized classification metrics, threshold optimization,
and security trade-off calculations for phishing detection models.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray | list,
    y_prob: np.ndarray | list,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Compute full suite of binary classification metrics for the positive phishing class (1).

    Parameters
    ----------
    y_true : Ground truth binary labels (0 = legitimate, 1 = phishing).
    y_prob : Predicted probability scores for positive class (1).
    threshold : Decision threshold for converting probabilities to binary predictions.

    Returns
    -------
    dict with accuracy, precision, recall, f1_score, roc_auc, pr_auc,
    confusion matrix, false positive rate (FPR), false negative rate (FNR),
    support, and positive class ratio.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix: [[tn, fp], [fn, tp]]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Rates
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Curve-based threshold-independent metrics
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.0

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = 0.0

    # Threshold-dependent metrics
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    support_0 = int(np.sum(y_true == 0))
    support_1 = int(np.sum(y_true == 1))

    return {
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "fpr": fpr,
        "fnr": fnr,
        "support": {
            "0_legitimate": support_0,
            "1_phishing": support_1,
            "total": len(y_true),
        },
        "phishing_prevalence": float(support_1 / len(y_true)) if len(y_true) > 0 else 0.0,
    }


def find_optimal_threshold(
    y_true: np.ndarray | list,
    y_prob: np.ndarray | list,
    criterion: str = "f1",
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    num_points: int = 91,
) -> Tuple[float, Dict[str, Any], pd.DataFrame]:
    """
    Search validation predictions for optimal decision threshold based on specified criterion.
    Strictly intended for validation split usage.

    Parameters
    ----------
    y_true : Ground truth validation labels.
    y_prob : Predicted probabilities on validation set.
    criterion : Metric to maximize ('f1', 'balanced_accuracy', or 'youden').
    min_threshold, max_threshold : Range of thresholds to evaluate.
    num_points : Number of discrete threshold candidates.

    Returns
    -------
    (best_threshold, best_metrics_dict, search_summary_df)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    thresholds = np.linspace(min_threshold, max_threshold, num_points)
    records = []

    best_val = -1.0
    best_t = 0.5
    best_metrics = None

    for t in thresholds:
        m = compute_classification_metrics(y_true, y_prob, threshold=t)
        if criterion == "f1":
            score = m["f1_score"]
        elif criterion == "balanced_accuracy":
            score = (1.0 - m["fpr"] + m["recall"]) / 2.0
        elif criterion == "youden":
            score = m["recall"] - m["fpr"]  # Sensitivity + Specificity - 1
        else:
            score = m["f1_score"]

        records.append({
            "threshold": float(t),
            "score": float(score),
            "f1": m["f1_score"],
            "precision": m["precision"],
            "recall": m["recall"],
            "fpr": m["fpr"],
            "fnr": m["fnr"],
            "accuracy": m["accuracy"],
        })

        if score > best_val:
            best_val = score
            best_t = float(t)
            best_metrics = m

    search_df = pd.DataFrame(records)
    return best_t, best_metrics, search_df
