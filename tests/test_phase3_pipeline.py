"""
tests/test_phase3_pipeline.py
------------------------------
Integration tests for Phase 3 pipeline properties:
- Sample ID alignment across modalities.
- Duplicate ID detection.
- Missing modality recording.
- Label/split column absence from feature tables.
- Determinism across repeated runs.
All fixtures are synthetic — no real dataset files accessed.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import src.url.feature_extractor as url_fx
import src.html.feature_extractor as html_fx
import src.vision.feature_extractor as vis_fx
from src.url.feature_extractor import URL_FEATURE_SCHEMA
from src.html.feature_extractor import HTML_FEATURE_SCHEMA
from src.vision.feature_extractor import VISUAL_FEATURE_SCHEMA


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sample_df(n: int = 10, include_label: bool = True) -> pd.DataFrame:
    """Synthetic sample manifest with sample_id, url, label."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "sample_id": [f"s{i:04d}" for i in range(n)],
        "url": [f"https://{'phish' if i % 2 == 0 else 'legit'}.example{i}.com/page" for i in range(n)],
    })
    if include_label:
        df["label"] = rng.choice([0, 1], size=n)
    return df


def _make_png_bytes(w=32, h=32) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (128, 64, 32)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sample ID alignment
# ---------------------------------------------------------------------------

class TestSampleIdAlignment:
    def test_url_batch_sample_ids_preserved(self):
        df = _make_sample_df(8)
        url_df = url_fx.extract_batch(df["url"], sample_ids=df["sample_id"])
        assert list(url_df["sample_id"]) == list(df["sample_id"])

    def test_html_batch_sample_ids_preserved(self):
        df = _make_sample_df(5)
        html_list = [f"<html><body><p>Sample {i}</p></body></html>" for i in range(5)]
        html_df = html_fx.extract_batch(html_list, sample_ids=df["sample_id"])
        assert list(html_df["sample_id"]) == list(df["sample_id"])

    def test_visual_manifest_ids_preserved(self):
        pngs = [_make_png_bytes() for _ in range(4)]
        ids = [f"v{i}" for i in range(4)]
        vis_df = vis_fx.build_visual_manifest(pngs, sample_ids=ids)
        assert list(vis_df["sample_id"]) == ids

    def test_join_by_id_not_position(self):
        """Join on sample_id should work even if rows are reordered."""
        df = _make_sample_df(6)
        url_df = url_fx.extract_batch(df["url"], sample_ids=df["sample_id"])
        # Reverse order
        url_df_rev = url_df.iloc[::-1].reset_index(drop=True)
        merged = df.merge(url_df_rev, on="sample_id", how="inner")
        assert len(merged) == 6
        # Verify label not in url features
        assert "label" not in url_df_rev.columns


# ---------------------------------------------------------------------------
# Duplicate ID detection
# ---------------------------------------------------------------------------

class TestDuplicateIdDetection:
    def test_detect_duplicate_sample_ids(self):
        """Pipeline consumers should detect duplicate IDs."""
        ids = ["s001", "s001", "s002"]  # duplicate
        urls = ["https://a.com", "https://b.com", "https://c.com"]
        url_df = url_fx.extract_batch(urls, sample_ids=ids)
        n_dups = url_df["sample_id"].duplicated().sum()
        assert n_dups >= 1, "Duplicate sample_id should be detectable"

    def test_ambiguous_join_detectable(self):
        """A join on sample_id with duplicates on one side produces extra rows."""
        df = pd.DataFrame({
            "sample_id": ["s1", "s1", "s2"],
            "url": ["http://a.com", "http://b.com", "http://c.com"]
        })
        url_df = url_fx.extract_batch(df["url"], sample_ids=df["sample_id"])
        # Attempt to join a clean DF — detects fan-out
        meta = pd.DataFrame({"sample_id": ["s1", "s2"], "label": [1, 0]})
        merged = meta.merge(url_df, on="sample_id", how="left")
        assert len(merged) > len(meta), "Ambiguous join (fan-out) should be detectable"


# ---------------------------------------------------------------------------
# Missing modalities recorded
# ---------------------------------------------------------------------------

class TestMissingModalityRecording:
    def test_missing_url_recorded(self):
        urls = [None, "https://example.com", None]
        url_df = url_fx.extract_batch(urls, sample_ids=["s1", "s2", "s3"])
        missing_count = url_df["url_missing"].sum()
        assert missing_count == 2

    def test_missing_html_recorded(self):
        html_list = [None, "<html><body>text</body></html>", None]
        html_df = html_fx.extract_batch(html_list, sample_ids=["s1", "s2", "s3"])
        missing_count = html_df["html_missing"].sum()
        assert missing_count == 2

    def test_missing_image_recorded_in_manifest(self):
        sources = [_make_png_bytes(), None, b"not_image"]
        df = vis_fx.build_visual_manifest(sources, sample_ids=["a", "b", "c"])
        assert df[df["sample_id"] == "b"]["is_valid"].iloc[0] == 0
        assert df[df["sample_id"] == "c"]["is_valid"].iloc[0] == 0
        assert df[df["sample_id"] == "a"]["is_valid"].iloc[0] == 1

    def test_missing_does_not_drop_row(self):
        """Missing modality should still produce a row (not drop the sample)."""
        urls = [None, None, "https://example.com"]
        url_df = url_fx.extract_batch(urls, sample_ids=["s1", "s2", "s3"])
        assert len(url_df) == 3


# ---------------------------------------------------------------------------
# Labels and splits absent from feature columns
# ---------------------------------------------------------------------------

class TestNoLabelLeakage:
    LABEL_NAMES = {"label", "typ", "target", "y", "split", "class"}

    def test_url_features_no_label(self):
        urls = ["https://example.com", "http://phish.io/login"]
        url_df = url_fx.extract_batch(urls, sample_ids=["s1", "s2"])
        for col in self.LABEL_NAMES:
            assert col not in url_df.columns, f"Label column '{col}' found in URL features"

    def test_html_features_no_label(self):
        htmls = ["<html><body>ok</body></html>", None]
        html_df = html_fx.extract_batch(htmls, sample_ids=["s1", "s2"])
        for col in self.LABEL_NAMES:
            assert col not in html_df.columns, f"Label column '{col}' found in HTML features"

    def test_visual_manifest_no_label(self):
        pngs = [_make_png_bytes(), None]
        vis_df = vis_fx.build_visual_manifest(pngs, sample_ids=["s1", "s2"])
        for col in self.LABEL_NAMES:
            assert col not in vis_df.columns, f"Label column '{col}' found in visual manifest"

    def test_url_feature_names_match_schema(self):
        """All feature column names match the documented URL schema."""
        url_df = url_fx.extract_batch(["https://example.com"], sample_ids=["s1"])
        expected = set(URL_FEATURE_SCHEMA.keys()) | {"sample_id"}
        actual = set(url_df.columns)
        assert actual == expected

    def test_html_feature_names_match_schema(self):
        html_df = html_fx.extract_batch(["<html><body>text</body></html>"], sample_ids=["s1"])
        expected = set(HTML_FEATURE_SCHEMA.keys()) | {"sample_id"}
        actual = set(html_df.columns)
        assert actual == expected

    def test_visual_feature_names_match_schema(self):
        vis_df = vis_fx.build_visual_manifest([_make_png_bytes()], sample_ids=["s1"])
        expected = set(VISUAL_FEATURE_SCHEMA.keys())
        actual = set(vis_df.columns)
        assert actual == expected


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_url_extraction_deterministic(self):
        urls = ["https://secure.bank.com/login?user=abc&pass=xyz", None, "http://192.168.0.1"]
        df1 = url_fx.extract_batch(urls, sample_ids=["a", "b", "c"])
        df2 = url_fx.extract_batch(urls, sample_ids=["a", "b", "c"])
        pd.testing.assert_frame_equal(df1, df2)

    def test_html_extraction_deterministic(self):
        htmls = ["<html><body><form><input type='password'></form></body></html>", None]
        df1 = html_fx.extract_batch(htmls, sample_ids=["a", "b"])
        df2 = html_fx.extract_batch(htmls, sample_ids=["a", "b"])
        pd.testing.assert_frame_equal(df1, df2)

    def test_visual_preprocess_deterministic(self):
        png = _make_png_bytes(100, 80)
        arr1 = vis_fx.preprocess_image(png, image_size=(224, 224))
        arr2 = vis_fx.preprocess_image(png, image_size=(224, 224))
        np.testing.assert_array_equal(arr1, arr2)

    def test_visual_manifest_deterministic(self):
        pngs = [_make_png_bytes() for _ in range(3)]
        df1 = vis_fx.build_visual_manifest(pngs, sample_ids=["x", "y", "z"])
        df2 = vis_fx.build_visual_manifest(pngs, sample_ids=["x", "y", "z"])
        pd.testing.assert_frame_equal(df1, df2)
