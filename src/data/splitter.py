"""
src/data/splitter.py
--------------------
Leakage-safe, stratified train/validation/test split generator.

Design principles
-----------------
1. **URL-level deduplication before splitting** — duplicate URLs with
   conflicting labels (found in D1) are resolved then removed so the
   same URL never appears in more than one split.

2. **Stratified splitting** — class proportions are preserved across all
   three splits.

3. **Manifest persistence** — split indices and metadata are written to
   ``data/splits/<dataset_name>/`` as CSV manifests plus a JSON summary,
   making splits reproducible without re-running this code.

4. **No data leakage** — the split is determined entirely from the
   training set; no test-set statistics are used.

Usage
-----
    from src.data.splitter import split_dataset
    manifests = split_dataset(df, dataset_name="d1", seed=42)
    train_df = df.loc[manifests["train"]["index"]]
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger(__name__)

# Default split ratios
DEFAULT_TRAIN = 0.70
DEFAULT_VAL   = 0.15
DEFAULT_TEST  = 0.15

# Output directory (relative to project root)
SPLITS_DIR = Path("data") / "splits"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class SplitManifest:
    dataset_name: str
    split_name: str          # 'train' | 'val' | 'test'
    n_samples: int
    class_counts: dict       # {label_value: count}
    indices: list            # row indices in the original DataFrame
    created_at: str
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float


# ---------------------------------------------------------------------------
# URL deduplication
# ---------------------------------------------------------------------------

def _resolve_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate URLs that appear with **conflicting** labels.

    Strategy
    --------
    - If a URL has a single label: keep as-is (keep one row per URL,
      the first occurrence).
    - If a URL has conflicting labels (e.g. +1 and -1): drop all rows
      for that URL and log a warning.
    - If label column is absent: deduplicate by URL only.
    """
    if "url" not in df.columns:
        logger.warning("No 'url' column found; skipping URL deduplication")
        return df

    if "label" not in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
        logger.info("Deduplication (no label): %d → %d rows", before, len(df))
        return df

    # Find URLs with conflicting labels
    label_counts = df.groupby("url")["label"].nunique()
    conflicted = label_counts[label_counts > 1].index
    n_conflicted_urls = len(conflicted)
    n_conflicted_rows = df["url"].isin(conflicted).sum()

    if n_conflicted_urls > 0:
        logger.warning(
            "Dropping %d URLs (%d rows) with conflicting labels",
            n_conflicted_urls,
            n_conflicted_rows,
        )
        df = df[~df["url"].isin(conflicted)].copy()

    # Keep first occurrence of each remaining URL
    before = len(df)
    df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    logger.info(
        "Deduplication: %d → %d rows (removed %d duplicate URL rows, "
        "%d conflict URL groups)",
        before, len(df), before - len(df), n_conflicted_urls,
    )
    return df


# ---------------------------------------------------------------------------
# Core splitter
# ---------------------------------------------------------------------------

def _stratified_split(
    df: pd.DataFrame,
    label_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return three arrays of integer positions (iloc-compatible):
    train_idx, val_idx, test_idx.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    y = df[label_col].values
    all_idx = np.arange(len(df))

    # First split: carve out test set
    test_size = test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_pos, test_pos = next(sss1.split(all_idx, y))

    # Second split: carve val from train+val
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    y_tv = y[train_val_pos]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size_adjusted, random_state=seed)
    train_rel, val_rel = next(sss2.split(train_val_pos, y_tv))

    train_pos = train_val_pos[train_rel]
    val_pos   = train_val_pos[val_rel]

    return train_pos, val_pos, test_pos


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------

def _save_manifest(
    manifest: SplitManifest,
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Write the split DataFrame slice and manifest JSON to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    split_df = df.iloc[manifest.indices].copy()

    # CSV of the split rows
    csv_path = output_dir / f"{manifest.split_name}.csv"
    split_df.to_csv(csv_path, index=False)
    logger.info("  Saved %s split → %s (%d rows)", manifest.split_name, csv_path, len(split_df))

    # Manifest JSON (indices only, no full data)
    meta = asdict(manifest)
    meta.pop("indices")  # avoid huge JSON
    meta["csv_path"] = str(csv_path)
    json_path = output_dir / f"{manifest.split_name}_manifest.json"
    json_path.write_text(json.dumps(meta, indent=2))


def _save_summary(
    dataset_name: str,
    manifests: Dict[str, SplitManifest],
    output_dir: Path,
) -> None:
    """Write a combined splits_summary.json."""
    summary = {
        "dataset_name": dataset_name,
        "created_at": manifests["train"].created_at,
        "seed": manifests["train"].seed,
        "ratios": {
            "train": manifests["train"].train_ratio,
            "val":   manifests["train"].val_ratio,
            "test":  manifests["train"].test_ratio,
        },
        "splits": {
            name: {
                "n_samples": m.n_samples,
                "class_counts": m.class_counts,
            }
            for name, m in manifests.items()
        },
    }
    path = output_dir / "splits_summary.json"
    path.write_text(json.dumps(summary, indent=2))
    logger.info("Saved splits summary → %s", path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def split_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    label_col: str = "label",
    train_ratio: float = DEFAULT_TRAIN,
    val_ratio: float = DEFAULT_VAL,
    test_ratio: float = DEFAULT_TEST,
    seed: int = 42,
    output_root: Optional[Path] = None,
    deduplicate: bool = True,
    save: bool = True,
) -> Dict[str, SplitManifest]:
    """
    Create leakage-safe stratified splits and persist manifests.

    Parameters
    ----------
    df           : cleaned DataFrame (output of loader + validator)
    dataset_name : used for the output subdirectory name
    label_col    : name of the target column
    train_ratio  : fraction for training (default 0.70)
    val_ratio    : fraction for validation (default 0.15)
    test_ratio   : fraction for test (default 0.15)
    seed         : random seed for reproducibility
    output_root  : base directory for splits (default: data/splits/)
    deduplicate  : whether to deduplicate URLs before splitting
    save         : whether to write files to disk

    Returns
    -------
    dict mapping split name → SplitManifest
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + val_ratio + test_ratio must equal 1.0"

    if label_col not in df.columns:
        raise ValueError(
            f"Label column '{label_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    logger.info(
        "Splitting '%s': %d rows, seed=%d, ratios=%.0f/%.0f/%.0f",
        dataset_name, len(df), seed,
        train_ratio * 100, val_ratio * 100, test_ratio * 100,
    )

    # Step 1: Deduplicate
    if deduplicate:
        df = _resolve_duplicates(df.copy())

    # Step 2: Drop rows with null labels
    n_before = len(df)
    df = df[df[label_col].notna()].reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logger.warning("Dropped %d rows with null labels", n_dropped)

    # Step 3: Split
    train_pos, val_pos, test_pos = _stratified_split(
        df, label_col, train_ratio, val_ratio, test_ratio, seed
    )

    # Step 4: Build manifests
    created_at = datetime.now(timezone.utc).isoformat()
    manifests: Dict[str, SplitManifest] = {}

    for split_name, positions in [("train", train_pos), ("val", val_pos), ("test", test_pos)]:
        split_labels = df.iloc[positions][label_col]
        manifests[split_name] = SplitManifest(
            dataset_name=dataset_name,
            split_name=split_name,
            n_samples=len(positions),
            class_counts={
                str(k): int(v)
                for k, v in split_labels.value_counts().items()
            },
            indices=positions.tolist(),
            created_at=created_at,
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

    # Step 5: Persist
    if save:
        out_dir = (output_root or SPLITS_DIR) / dataset_name
        for split_name, manifest in manifests.items():
            _save_manifest(manifest, df, out_dir)
        _save_summary(dataset_name, manifests, out_dir)

    # Log summary
    for split_name, m in manifests.items():
        logger.info(
            "  %-5s: %6d samples  classes=%s",
            split_name, m.n_samples, m.class_counts,
        )

    return manifests


def load_split_manifest(dataset_name: str, split_name: str, output_root: Optional[Path] = None) -> pd.DataFrame:
    """
    Load a previously saved split CSV back into a DataFrame.

    Parameters
    ----------
    dataset_name : 'd1' | 'mmllm' | 'phish360'
    split_name   : 'train' | 'val' | 'test'
    output_root  : base directory (default: data/splits/)

    Returns
    -------
    pd.DataFrame
    """
    out_dir = (output_root or SPLITS_DIR) / dataset_name
    csv_path = out_dir / f"{split_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {csv_path}. "
            "Run split_dataset() first to generate splits."
        )
    return pd.read_csv(csv_path, low_memory=False)
