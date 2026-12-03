"""
src/data/validator.py
---------------------
Schema validation for ingested DataFrames.

Validates:
  - Required columns exist
  - Label column has expected values
  - No fully-empty DataFrames
  - Numeric feature columns contain finite values
  - URL column is non-null and non-empty

Raises ValidationError (subclass of ValueError) on hard failures.
Returns ValidationReport (dataclass) with warnings for soft issues.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ValidationError(ValueError):
    """Raised when a DataFrame fails a hard schema constraint."""


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    dataset_name: str
    n_rows: int
    n_cols: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            f"=== Validation Report: {self.dataset_name} ===",
            f"Rows: {self.n_rows}  Cols: {self.n_cols}",
            f"Status: {'PASS' if self.is_valid else 'FAIL'}",
        ]
        if self.errors:
            lines.append("ERRORS:")
            for e in self.errors:
                lines.append(f"  ✗ {e}")
        if self.warnings:
            lines.append("WARNINGS:")
            for w in self.warnings:
                lines.append(f"  ⚠ {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Schema definitions per dataset
# ---------------------------------------------------------------------------

# Minimum required columns per dataset
REQUIRED_COLUMNS: dict[str, list[str]] = {
    "d1": ["url", "label"],
    "mmllm": ["sample_id"],          # label may be reconstructed later
    "phish360": ["url", "label"],
}

# Expected label value sets per dataset  (None = skip label check)
EXPECTED_LABELS: dict[str, Optional[set]] = {
    "d1": {1, -1},
    "mmllm": None,                   # flexible
    "phish360": {0, 1},
}


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def _check_not_empty(df: pd.DataFrame, report: ValidationReport) -> None:
    if df.empty:
        report.errors.append("DataFrame is completely empty")


def _check_required_columns(
    df: pd.DataFrame, dataset_name: str, report: ValidationReport
) -> None:
    required = REQUIRED_COLUMNS.get(dataset_name.lower(), [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        report.errors.append(f"Missing required columns: {missing}")


def _check_label_values(
    df: pd.DataFrame, dataset_name: str, report: ValidationReport
) -> None:
    expected = EXPECTED_LABELS.get(dataset_name.lower())
    if expected is None or "label" not in df.columns:
        return
    actual = set(df["label"].dropna().unique().tolist())
    unexpected = actual - expected
    if unexpected:
        report.warnings.append(
            f"Unexpected label values found: {unexpected}. Expected: {expected}"
        )
    missing_labels = expected - actual
    if missing_labels:
        report.warnings.append(f"Expected label values not present: {missing_labels}")


def _check_null_rates(
    df: pd.DataFrame, report: ValidationReport, threshold: float = 0.5
) -> None:
    null_rates = df.isnull().mean()
    high_null = null_rates[null_rates > threshold]
    for col, rate in high_null.items():
        report.warnings.append(
            f"Column '{col}' has {rate:.1%} null values (threshold={threshold:.0%})"
        )


def _check_url_column(df: pd.DataFrame, report: ValidationReport) -> None:
    if "url" not in df.columns:
        return
    n_null = df["url"].isnull().sum()
    n_empty = (df["url"].astype(str).str.strip() == "").sum()
    if n_null > 0:
        report.warnings.append(f"URL column has {n_null} null values")
    if n_empty > 0:
        report.warnings.append(f"URL column has {n_empty} empty strings")


def _check_numeric_features(
    df: pd.DataFrame, report: ValidationReport
) -> None:
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    skip = {"label"}
    for col in numeric_cols:
        if col in skip:
            continue
        n_inf = (~df[col].apply(lambda x: math.isfinite(x) if pd.notna(x) else True)).sum()
        if n_inf > 0:
            report.warnings.append(
                f"Column '{col}' contains {n_inf} infinite values"
            )


def _check_label_balance(
    df: pd.DataFrame, report: ValidationReport, imbalance_threshold: float = 10.0
) -> None:
    if "label" not in df.columns:
        return
    counts = df["label"].value_counts()
    if len(counts) < 2:
        report.warnings.append("Only one class present in label column")
        return
    ratio = counts.max() / counts.min()
    if ratio > imbalance_threshold:
        report.warnings.append(
            f"Severe class imbalance detected: ratio={ratio:.1f}x "
            f"(counts={counts.to_dict()})"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate(
    df: pd.DataFrame,
    dataset_name: str,
    raise_on_error: bool = True,
    null_threshold: float = 0.5,
    imbalance_threshold: float = 10.0,
) -> ValidationReport:
    """
    Validate a DataFrame against the expected schema for a given dataset.

    Parameters
    ----------
    df               : DataFrame to validate
    dataset_name     : 'd1' | 'mmllm' | 'phish360'
    raise_on_error   : if True, raise ValidationError on hard failures
    null_threshold   : fraction of nulls above which a warning is issued
    imbalance_threshold : class ratio above which imbalance warning is issued

    Returns
    -------
    ValidationReport (always returned, even on warnings)

    Raises
    ------
    ValidationError  : if raise_on_error=True and hard errors are found
    """
    report = ValidationReport(
        dataset_name=dataset_name,
        n_rows=len(df),
        n_cols=len(df.columns),
    )

    _check_not_empty(df, report)
    _check_required_columns(df, dataset_name, report)
    _check_label_values(df, dataset_name, report)
    _check_null_rates(df, report, threshold=null_threshold)
    _check_url_column(df, report)
    _check_numeric_features(df, report)
    _check_label_balance(df, report, imbalance_threshold=imbalance_threshold)

    logger.info(report.summary())

    if not report.is_valid and raise_on_error:
        raise ValidationError(
            f"Validation failed for '{dataset_name}':\n"
            + "\n".join(report.errors)
        )

    return report
