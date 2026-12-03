"""
src/fusion/alignment.py
-----------------------
Reusable multimodal alignment validator for URL, HTML-summary, and Visual modalities.
Enforces strict partition disjointness, schema purity, and zero label leakage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

EXCLUDED_COLUMNS: Set[str] = {
    "sample_id",
    "id",
    "url",
    "label",
    "typ",
    "target",
    "split",
    "inner_zip_path",
    "hash_dir",
    "screenshot_in_zip",
    "brand_name",
    "source",
    "mode",
    "is_valid",
    "error_msg",
    "dhash",
    "Unnamed: 0",
}


class MultimodalAlignmentValidator:
    """
    Validates cross-modal sample alignment, label integrity, and partition disjointness
    for the AI-Driven Multimodal Phishing Detection System.
    """

    def __init__(
        self,
        split_dir: Path | str = "data/splits/mmllm",
        proc_dir: Path | str = "data/processed",
    ) -> None:
        self.split_dir = Path(split_dir)
        self.proc_dir = Path(proc_dir)

    def validate_and_align(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
        """
        Validate alignment across URL, HTML-summary, and Visual modalities and return
        aligned (train_df, val_df, test_df) along with modality feature names.

        Returns
        -------
        train_df, val_df, test_df, modality_features
            DataFrames containing 'sample_id', 'label', and all valid numeric features.
            modality_features is a dict with keys 'url', 'html', 'visual', 'all'.
        """
        # 1. Check file existence
        split_files = {
            "train": self.split_dir / "train.csv",
            "val": self.split_dir / "val.csv",
            "test": self.split_dir / "test.csv",
        }
        for name, path in split_files.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing split file: {path}")

        feature_files = {
            "url": self.proc_dir / "url_features_mmllm.csv",
            "html": self.proc_dir / "html_features_mmllm.csv",
            "visual": self.proc_dir / "visual_features_mmllm.csv",
        }
        for mod, path in feature_files.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing feature table for {mod}: {path}")

        # 2. Load splits
        train_manifest = pd.read_csv(split_files["train"])
        val_manifest = pd.read_csv(split_files["val"])
        test_manifest = pd.read_csv(split_files["test"])

        for df in [train_manifest, val_manifest, test_manifest]:
            df["sample_id"] = df["sample_id"].astype(str)

        # 3. Check sample ID uniqueness within splits
        for split_name, df in [("train", train_manifest), ("val", val_manifest), ("test", test_manifest)]:
            if df["sample_id"].duplicated().any():
                dups = df["sample_id"][df["sample_id"].duplicated()].tolist()
                raise ValueError(f"Duplicate sample_id found in {split_name} split: {dups[:5]}")

        # 4. Check split disjointness (zero identifier overlap)
        train_ids = set(train_manifest["sample_id"])
        val_ids = set(val_manifest["sample_id"])
        test_ids = set(test_manifest["sample_id"])

        if len(train_ids & val_ids) > 0:
            raise ValueError(f"Cross-split leakage: {len(train_ids & val_ids)} overlapping train/val IDs!")
        if len(train_ids & test_ids) > 0:
            raise ValueError(f"Cross-split leakage: {len(train_ids & test_ids)} overlapping train/test IDs!")
        if len(val_ids & test_ids) > 0:
            raise ValueError(f"Cross-split leakage: {len(val_ids & test_ids)} overlapping val/test IDs!")

        all_manifest_ids = train_ids | val_ids | test_ids

        # 5. Check label validity
        for split_name, df in [("train", train_manifest), ("val", val_manifest), ("test", test_manifest)]:
            labels = set(df["label"].unique())
            if not labels.issubset({0, 1}):
                raise ValueError(f"Invalid labels in {split_name} split: {labels}. Expected {0, 1}.")

        # 6. Load feature tables and verify ID coverage
        loaded_features: Dict[str, pd.DataFrame] = {}
        modality_features: Dict[str, List[str]] = {}

        for mod, path in feature_files.items():
            f_df = pd.read_csv(path)
            f_df["sample_id"] = f_df["sample_id"].astype(str)

            if f_df["sample_id"].duplicated().any():
                raise ValueError(f"Duplicate sample_id in {mod} feature table: {path}")

            feat_ids = set(f_df["sample_id"])
            missing_ids = all_manifest_ids - feat_ids
            if missing_ids:
                raise ValueError(f"{mod.upper()} feature table missing {len(missing_ids)} sample IDs from splits!")

            extra_ids = feat_ids - all_manifest_ids
            if extra_ids:
                raise ValueError(f"{mod.upper()} feature table has {len(extra_ids)} extra IDs not in splits!")

            # Filter valid predictor columns
            cols = [c for c in f_df.columns if c not in EXCLUDED_COLUMNS]
            modality_features[mod] = cols
            loaded_features[mod] = f_df[["sample_id"] + cols]

        # 7. Merge feature tables strictly by sample_id
        merged_features = loaded_features["url"].merge(
            loaded_features["html"], on="sample_id", how="inner"
        ).merge(
            loaded_features["visual"], on="sample_id", how="inner"
        )

        all_feature_names = (
            modality_features["url"] + modality_features["html"] + modality_features["visual"]
        )
        modality_features["all"] = all_feature_names

        # 8. Merge manifests with features
        train_df = train_manifest[["sample_id", "label"]].merge(merged_features, on="sample_id", how="inner")
        val_df = val_manifest[["sample_id", "label"]].merge(merged_features, on="sample_id", how="inner")
        test_df = test_manifest[["sample_id", "label"]].merge(merged_features, on="sample_id", how="inner")

        assert len(train_df) == len(train_manifest), "Train row count changed during merge!"
        assert len(val_df) == len(val_manifest), "Val row count changed during merge!"
        assert len(test_df) == len(test_manifest), "Test row count changed during merge!"

        logger.info(
            "Multimodal Alignment PASSED: %d samples aligned across URL (%d), HTML (%d), Visual (%d) → Total %d features.",
            len(merged_features),
            len(modality_features["url"]),
            len(modality_features["html"]),
            len(modality_features["visual"]),
            len(all_feature_names),
        )

        return train_df, val_df, test_df, modality_features
