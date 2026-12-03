"""
tests/test_phase2_ingestion.py
------------------------------
Unit tests for Phase 2: loader, validator, and splitter modules.

Run with:
    pytest tests/test_phase2_ingestion.py -v
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make sure src/ is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_d1, load_mmllm_manifest, load_dataset
from src.data.validator import validate, ValidationError, ValidationReport
from src.data.splitter import split_dataset, _resolve_duplicates


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_csv_zip(csv_content: str, filename: str = "data.csv") -> io.BytesIO:
    """Helper: create an in-memory ZIP containing a CSV file."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, csv_content)
    buf.seek(0)
    return buf


@pytest.fixture()
def d1_sample_zip(tmp_path: Path) -> Path:
    """A minimal D1-format ZIP: 100 rows, url + label + 3 numeric features."""
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame({
        "url": [f"http://example{i}.com/page" for i in range(n)],
        "label": rng.choice([1, -1], size=n),
        "feat_a": rng.random(n),
        "feat_b": rng.integers(0, 10, size=n),
        "feat_c": rng.random(n),
    })
    csv = df.to_csv(index=False)
    zip_path = tmp_path / "Dataset(D1).zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("dataset.csv", csv)
    return zip_path


@pytest.fixture()
def mmllm_sample_zip(tmp_path: Path) -> Path:
    """A minimal MMLLM-format ZIP: manifest CSV with sample_id + label."""
    df = pd.DataFrame({
        "sample_id": [f"s{i:04d}" for i in range(30)],
        "label": ([1] * 15) + ([0] * 15),
        "url": [f"http://site{i}.com" for i in range(30)],
    })
    csv = df.to_csv(index=False)
    zip_path = tmp_path / "Multimodal.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("labels.csv", csv)
    return zip_path


@pytest.fixture()
def df_clean() -> pd.DataFrame:
    """Clean balanced DataFrame for split tests."""
    rng = np.random.default_rng(1)
    n = 500
    return pd.DataFrame({
        "url": [f"http://u{i}.com" for i in range(n)],
        "label": ([1] * (n // 2)) + ([-1] * (n // 2)),
        "feat": rng.random(n),
    })


# ---------------------------------------------------------------------------
# Tests: loader
# ---------------------------------------------------------------------------

class TestLoadD1:
    def test_loads_successfully(self, d1_sample_zip):
        df = load_d1(d1_sample_zip)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100

    def test_columns_normalized(self, d1_sample_zip):
        df = load_d1(d1_sample_zip)
        assert "url" in df.columns
        assert "label" in df.columns

    def test_label_is_numeric(self, d1_sample_zip):
        df = load_d1(d1_sample_zip)
        assert pd.api.types.is_numeric_dtype(df["label"])

    def test_missing_csv_raises(self, tmp_path):
        zip_path = tmp_path / "empty.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("readme.txt", "hello")
        with pytest.raises(FileNotFoundError):
            load_d1(zip_path)


class TestLoadMMLLM:
    def test_loads_manifest(self, mmllm_sample_zip):
        df = load_mmllm_manifest(mmllm_sample_zip)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 30
        assert "sample_id" in df.columns

    def test_reconstructs_from_tree(self, tmp_path):
        """Falls back to directory-tree reconstruction when no CSV present."""
        zip_path = tmp_path / "tree.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for i in range(5):
                zf.writestr(f"s{i:04d}/url.txt", f"http://site{i}.com")
                zf.writestr(f"s{i:04d}/page.html", f"<html>{i}</html>")
        df = load_mmllm_manifest(zip_path)
        assert len(df) == 5
        assert "sample_id" in df.columns


class TestLoadDataset:
    def test_dispatcher_d1(self, d1_sample_zip):
        df = load_dataset("d1", d1_sample_zip)
        assert len(df) == 100

    def test_dispatcher_unknown_raises(self, d1_sample_zip):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("unknown_ds", d1_sample_zip)


# ---------------------------------------------------------------------------
# Tests: validator
# ---------------------------------------------------------------------------

class TestValidate:
    def test_valid_d1(self, df_clean):
        report = validate(df_clean, "d1", raise_on_error=True)
        assert report.is_valid

    def test_missing_column_fails(self):
        df = pd.DataFrame({"url": ["http://a.com"], "feat": [1]})  # no 'label'
        report = validate(df, "d1", raise_on_error=False)
        assert not report.is_valid
        assert any("label" in e for e in report.errors)

    def test_missing_column_raises(self):
        df = pd.DataFrame({"url": ["http://a.com"]})
        with pytest.raises(ValidationError):
            validate(df, "d1", raise_on_error=True)

    def test_empty_df_fails(self):
        df = pd.DataFrame(columns=["url", "label"])
        report = validate(df, "d1", raise_on_error=False)
        assert not report.is_valid

    def test_unexpected_label_warns(self):
        df = pd.DataFrame({
            "url": ["http://a.com", "http://b.com"],
            "label": [0, 2],          # D1 expects +1 / -1
        })
        report = validate(df, "d1", raise_on_error=False)
        assert any("Unexpected label" in w for w in report.warnings)

    def test_high_null_warns(self):
        df = pd.DataFrame({
            "url": ["http://a.com"] + [None] * 9,
            "label": [1] + [-1] * 9,
            "feat": [None] * 10,
        })
        report = validate(df, "d1", raise_on_error=False, null_threshold=0.3)
        assert any("null values" in w for w in report.warnings)

    def test_report_summary_string(self, df_clean):
        report = validate(df_clean, "d1", raise_on_error=False)
        summary = report.summary()
        assert "PASS" in summary or "FAIL" in summary


# ---------------------------------------------------------------------------
# Tests: splitter
# ---------------------------------------------------------------------------

class TestResolveduplicates:
    def test_removes_conflicted_urls(self):
        df = pd.DataFrame({
            "url": ["http://dup.com", "http://dup.com", "http://ok.com"],
            "label": [1, -1, 1],
        })
        result = _resolve_duplicates(df)
        assert "http://dup.com" not in result["url"].values
        assert "http://ok.com" in result["url"].values

    def test_keeps_consistent_duplicates_as_one(self):
        df = pd.DataFrame({
            "url": ["http://same.com", "http://same.com", "http://other.com"],
            "label": [1, 1, -1],
        })
        result = _resolve_duplicates(df)
        assert result["url"].tolist().count("http://same.com") == 1


class TestSplitDataset:
    def test_split_ratios(self, df_clean, tmp_path):
        manifests = split_dataset(
            df_clean, "d1", seed=42,
            output_root=tmp_path, save=True
        )
        total = sum(m.n_samples for m in manifests.values())
        assert total == len(df_clean)

    def test_no_overlap_between_splits(self, df_clean, tmp_path):
        manifests = split_dataset(df_clean, "d1", seed=42, output_root=tmp_path)
        train_idx = set(manifests["train"].indices)
        val_idx   = set(manifests["val"].indices)
        test_idx  = set(manifests["test"].indices)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)

    def test_class_balance_preserved(self, df_clean, tmp_path):
        manifests = split_dataset(df_clean, "d1", seed=42, output_root=tmp_path)
        for split_name, m in manifests.items():
            counts = m.class_counts
            if len(counts) == 2:
                vals = list(counts.values())
                ratio = max(vals) / min(vals)
                assert ratio < 1.5, f"{split_name} split is badly imbalanced: {counts}"

    def test_split_files_created(self, df_clean, tmp_path):
        split_dataset(df_clean, "d1", seed=42, output_root=tmp_path, save=True)
        for split in ("train", "val", "test"):
            assert (tmp_path / "d1" / f"{split}.csv").exists()
        assert (tmp_path / "d1" / "splits_summary.json").exists()

    def test_summary_json_valid(self, df_clean, tmp_path):
        split_dataset(df_clean, "d1", seed=42, output_root=tmp_path, save=True)
        summary = json.loads((tmp_path / "d1" / "splits_summary.json").read_text())
        assert summary["dataset_name"] == "d1"
        assert "train" in summary["splits"]

    def test_reproducibility(self, df_clean, tmp_path):
        m1 = split_dataset(df_clean.copy(), "d1", seed=42, output_root=tmp_path / "r1")
        m2 = split_dataset(df_clean.copy(), "d1", seed=42, output_root=tmp_path / "r2")
        assert m1["train"].indices == m2["train"].indices

    def test_different_seeds_differ(self, df_clean, tmp_path):
        m1 = split_dataset(df_clean.copy(), "d1", seed=42,  output_root=tmp_path / "s1")
        m2 = split_dataset(df_clean.copy(), "d1", seed=99,  output_root=tmp_path / "s2")
        assert m1["train"].indices != m2["train"].indices

    def test_missing_label_raises(self, tmp_path):
        df = pd.DataFrame({"url": ["http://a.com"], "feat": [1]})
        with pytest.raises(ValueError, match="Label column"):
            split_dataset(df, "d1", output_root=tmp_path)
