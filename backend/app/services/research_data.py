"""
Read-only loader for verified frozen research reports, experiment tables,
SHAP importance CSVs, and dataset split manifests.
Never fabricates metrics or extrapolates missing artifacts.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from backend.app.core.config import Settings


class ResearchDataService:
    """Loads frozen benchmark metrics, robustness logs, and dataset insights from disk."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _read_json(self, path: Path) -> Dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Required research artifact missing: {path.name}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _read_csv(self, path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def get_benchmark_metrics(self) -> Dict[str, Any]:
        """Return Phase 6, Phase 7, Phase 8, and Phase 9 verified MMLLM test metrics."""
        fusion_eval = self._read_json(
            self.settings.reports_dir / "multimodal_fusion_evaluation.json"
        )
        robustness_eval = self._read_json(
            self.settings.reports_dir / "error_robustness_analysis.json"
        )
        bootstrap = self._read_json(
            self.settings.experiments_dir / "robustness" / "bootstrap_ci_results.json"
        )
        risk_policy = self._read_json(
            self.settings.reports_dir / "risk_policy_evaluation.json"
        )

        detailed = robustness_eval["baseline_verification"]["detailed_metrics"]
        display_names = {
            "dummy_majority": ("Majority-class Dummy", "Baseline"),
            "url_xgboost": ("URL XGBoost", "Unimodal"),
            "html_random_forest": ("HTML Random Forest", "Unimodal"),
            "visual_random_forest": ("Visual Random Forest", "Unimodal"),
            "early_fusion_random_forest": ("Early Fusion Random Forest", "Early Fusion"),
            "weighted_late_fusion": ("Weighted Late Fusion", "Late Fusion (Primary)"),
            "unweighted_late_fusion": ("Unweighted Late Fusion", "Late Fusion"),
        }

        models_list: List[Dict[str, Any]] = []
        for key, metrics in detailed.items():
            label, family = display_names.get(key, (key, "Model"))
            models_list.append(
                {
                    "model_key": key,
                    "display_name": label,
                    "family": family,
                    "threshold": metrics["threshold"],
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "fpr": metrics["fpr"],
                    "fnr": metrics["fnr"],
                    "confusion_matrix": metrics["confusion_matrix"],
                    "support": metrics["support"],
                }
            )

        exp_dir = self.settings.experiments_dir / "explainability"
        global_shap: Dict[str, List[Dict[str, Any]]] = {}
        for mod, fname in [
            ("url", "url_global_feature_importance.csv"),
            ("html", "html_global_feature_importance.csv"),
            ("visual", "visual_global_feature_importance.csv"),
            ("early_fusion", "early_fusion_global_feature_importance.csv"),
        ]:
            rows = self._read_csv(exp_dir / fname)
            parsed = []
            for r in rows[:15]:
                parsed.append(
                    {
                        "rank": int(r["rank"]),
                        "feature": r["feature"],
                        "mean_abs_shap": float(r["mean_abs_shap"]),
                        "mean_signed_shap": float(r["mean_signed_shap"]),
                    }
                )
            global_shap[mod] = parsed

        return {
            "source_label": "Frozen MMLLM Benchmark Evaluation (Phase 6 & Phase 9)",
            "dataset": fusion_eval.get("dataset", "MMLLM"),
            "sample_counts": fusion_eval["sample_counts"],
            "fusion_weights": robustness_eval["baseline_verification"]["frozen_weights"],
            "late_fusion_threshold": robustness_eval["baseline_verification"]["frozen_thresholds"][
                "weighted_late_fusion"
            ],
            "models": models_list,
            "statistical_audit": {
                "n_bootstraps": bootstrap["n_bootstraps"],
                "url_f1_point": bootstrap["url_f1_point"],
                "late_fusion_f1_point": bootstrap["late_fusion_f1_point"],
                "observed_delta_f1": bootstrap["observed_delta_f1"],
                "delta_f1_mean_bootstrap": bootstrap["delta_f1_mean_bootstrap"],
                "delta_f1_95_ci": bootstrap["delta_f1_95_ci"],
                "bootstrap_tail_proportion_le_zero": bootstrap["bootstrap_tail_proportion_le_zero"],
                "is_statistically_significant_at_0_05": bootstrap[
                    "is_statistically_significant_at_0_05"
                ],
                "formal_paired_test": bootstrap["formal_paired_test"],
                "scientific_conclusion": bootstrap["scientific_conclusion"],
                "statistical_clarification": bootstrap["statistical_clarification"],
            },
            "policy_summary": {
                "calibration_test": risk_policy.get("calibration_results", {}).get("test", {}),
                "outcome_summary": self._read_csv(
                    self.settings.experiments_dir / "risk_policy" / "test_policy_outcome_summary.csv"
                ),
                "benchmark_comparison": self._read_csv(
                    self.settings.experiments_dir
                    / "risk_policy"
                    / "policy_benchmark_comparison.csv"
                ),
            },
            "global_shap_importance": global_shap,
        }

    def get_robustness_results(self) -> Dict[str, Any]:
        """Return Phase 9 robustness, perturbation, ablation, and disagreement findings."""
        rob_dir = self.settings.experiments_dir / "robustness"
        bootstrap = self._read_json(rob_dir / "bootstrap_ci_results.json")
        disagreements = self._read_json(rob_dir / "modality_disagreements.json")
        domain_fam = self._read_json(rob_dir / "domain_familiarity_summary.json")

        shared_misses = self._read_csv(rob_dir / "shared_phishing_misses.csv")
        url_perts = []
        for r in self._read_csv(rob_dir / "url_perturbation_summary.csv"):
            url_perts.append(
                {
                    "perturbation": r["perturbation"],
                    "description": r["description"],
                    "is_label_preserving": r["is_label_preserving"] == "True",
                    "eligible_samples": int(r["eligible_samples"]),
                    "mean_abs_delta_url": float(r["mean_abs_delta_url"]),
                    "max_abs_delta_url": float(r["max_abs_delta_url"]),
                    "url_prediction_flips": int(r["url_prediction_flips"]),
                    "url_flip_rate": float(r["url_flip_rate"]),
                    "late_fusion_flips": int(r["late_fusion_flips"]),
                    "late_fusion_flip_rate": float(r["late_fusion_flip_rate"]),
                }
            )

        ablations = []
        for r in self._read_csv(rob_dir / "modality_ablation_results.csv"):
            ablations.append(
                {
                    "ablation_name": r["ablation_name"],
                    "threshold_used": float(r["threshold_used"]),
                    "accuracy": float(r["accuracy"]),
                    "precision": float(r["precision"]),
                    "recall": float(r["recall"]),
                    "f1_score": float(r["f1_score"]),
                    "roc_auc": float(r["roc_auc"]),
                    "pr_auc": float(r["pr_auc"]),
                    "weights_renormalized": r["weights_renormalized"] == "True",
                    "notes": r["notes"],
                }
            )

        return {
            "source_label": "Frozen Phase 9 Robustness & Error Analysis",
            "shared_misses_count": len(shared_misses),
            "shared_misses": shared_misses,
            "disagreements": disagreements,
            "url_perturbations": url_perts,
            "html_sensitivity": self._read_csv(rob_dir / "html_sensitivity_summary.csv"),
            "visual_sensitivity": self._read_csv(rob_dir / "visual_sensitivity_summary.csv"),
            "modality_ablations": ablations,
            "bootstrap_ci": bootstrap,
            "domain_familiarity": domain_fam,
        }

    def get_dataset_insights(self) -> Dict[str, Any]:
        """Return Phase 2-3 & Phase 8 dataset splits, feature schema, and HTML audit limits."""
        mmllm_splits = self._read_json(
            self.settings.data_dir / "splits" / "mmllm" / "splits_summary.json"
        )
        d1_splits = self._read_json(
            self.settings.data_dir / "splits" / "d1" / "splits_summary.json"
        )
        risk_policy = self._read_json(
            self.settings.reports_dir / "risk_policy_evaluation.json"
        )
        raw_schema = self._read_json(
            self.settings.data_dir / "processed" / "feature_schema.json"
        )

        formatted_schema: Dict[str, List[Dict[str, Any]]] = {}
        for group_key in ("url_features", "html_features", "visual_features"):
            group_dict = raw_schema.get(group_key, {})
            formatted_schema[group_key] = [
                {
                    "name": fname,
                    "type": meta.get("type", "unknown"),
                    "desc": meta.get("desc", ""),
                }
                for fname, meta in group_dict.items()
            ]

        return {
            "source_label": "Frozen Phase 2-3 & Phase 8 Dataset Audits",
            "mmllm_splits": mmllm_splits,
            "d1_splits": d1_splits,
            "feature_counts": {
                "url": len(formatted_schema.get("url_features", [])),
                "html": len(formatted_schema.get("html_features", [])),
                "visual": len(formatted_schema.get("visual_features", [])),
                "total": sum(len(v) for v in formatted_schema.values()),
            },
            "html_representation_audit": risk_policy.get("confirmed_html_limitations", {}),
            "governance_notes": [
                "MMLLM benchmark deduplicated from 1,855 candidates to 1,853 verified triplets (1,565 legitimate, 288 phishing).",
                "Stratified 70/15/15 splitting with random seed 42; zero sample-ID overlap across train/val/test.",
                "Dataset D1 (60,228 URLs) used strictly for historical URL baseline & domain-overlap sensitivity audit.",
                "phish360.zip (AES-99 encrypted) excluded from benchmarks; raw archives remain untouched.",
            ],
            "feature_schema": formatted_schema,
        }
