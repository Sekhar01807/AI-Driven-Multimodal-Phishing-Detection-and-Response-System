"""
tests/test_visual_features.py
------------------------------
Unit tests for src/vision/feature_extractor.py.
All fixtures are synthetic in-memory images — no real dataset files accessed.
No model weights are downloaded.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.vision.feature_extractor import (
    validate_image, preprocess_image, preprocess_batch,
    build_visual_manifest, VisualRecord,
    VISUAL_FEATURE_SCHEMA, DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    MISSING_INT
)

# ---------------------------------------------------------------------------
# Fixtures: synthetic images in memory
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int = 64, height: int = 48, mode: str = "RGB") -> bytes:
    """Create a minimal valid PNG in memory."""
    from PIL import Image
    img = Image.new(mode, (width, height), color=(128, 64, 32) if mode == "RGB" else 100)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_corrupt_bytes() -> bytes:
    """Return bytes that look like a PNG header but are truncated/corrupt."""
    return b"\x89PNG\r\n\x1a\n" + b"\x00" * 20  # valid magic, corrupt body


def _make_jpeg_bytes(width: int = 64, height: int = 48) -> bytes:
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# validate_image: valid images
# ---------------------------------------------------------------------------

class TestValidateImageValid:
    def test_rgb_image(self):
        png = _make_png_bytes(100, 80, "RGB")
        rec = validate_image(png, sample_id="s001")
        assert rec.is_valid == 1
        assert rec.width == 100
        assert rec.height == 80
        assert rec.mode == "RGB"
        assert rec.error_msg == ""
        assert rec.sample_id == "s001"

    def test_grayscale_image(self):
        png = _make_png_bytes(50, 50, "L")
        rec = validate_image(png, sample_id="gray")
        assert rec.is_valid == 1
        assert rec.mode == "L"

    def test_rgba_image(self):
        png = _make_png_bytes(30, 30, "RGBA")
        rec = validate_image(png, sample_id="rgba")
        assert rec.is_valid == 1
        assert rec.mode == "RGBA"

    def test_jpeg_image(self):
        jpg = _make_jpeg_bytes(64, 48)
        rec = validate_image(jpg, sample_id="jpg")
        assert rec.is_valid == 1

    def test_dimensions_recorded(self):
        png = _make_png_bytes(320, 240, "RGB")
        rec = validate_image(png, sample_id="dim")
        assert rec.width == 320
        assert rec.height == 240


# ---------------------------------------------------------------------------
# validate_image: missing / corrupt
# ---------------------------------------------------------------------------

class TestValidateImageInvalid:
    def test_missing_source_none(self):
        rec = validate_image(b"", sample_id="empty")
        assert rec.is_valid == 0
        assert rec.error_msg != ""

    def test_corrupt_bytes(self):
        rec = validate_image(_make_corrupt_bytes(), sample_id="corrupt")
        assert rec.is_valid == 0

    def test_random_bytes(self):
        rec = validate_image(b"this is not an image at all", sample_id="random")
        assert rec.is_valid == 0

    def test_file_not_found(self, tmp_path):
        rec = validate_image(tmp_path / "nonexistent.png", sample_id="nf")
        assert rec.is_valid == 0
        assert "not found" in rec.error_msg.lower()

    def test_valid_file_on_disk(self, tmp_path):
        png_path = tmp_path / "test.png"
        png_path.write_bytes(_make_png_bytes(64, 48))
        rec = validate_image(png_path, sample_id="disk")
        assert rec.is_valid == 1
        assert rec.width == 64


# ---------------------------------------------------------------------------
# preprocess_image
# ---------------------------------------------------------------------------

class TestPreprocessImage:
    def test_rgb_preprocessed_shape(self):
        png = _make_png_bytes(100, 80, "RGB")
        arr = preprocess_image(png, image_size=(224, 224))
        assert arr is not None
        assert arr.shape == (224, 224, 3)
        assert arr.dtype == np.float32

    def test_grayscale_converted_to_rgb(self):
        png = _make_png_bytes(50, 50, "L")
        arr = preprocess_image(png, image_size=(224, 224))
        assert arr is not None
        assert arr.shape == (224, 224, 3)

    def test_rgba_converted_to_rgb(self):
        png = _make_png_bytes(50, 50, "RGBA")
        arr = preprocess_image(png, image_size=(224, 224))
        assert arr is not None
        assert arr.shape == (224, 224, 3)

    def test_custom_image_size(self):
        png = _make_png_bytes(200, 150, "RGB")
        arr = preprocess_image(png, image_size=(128, 128))
        assert arr is not None
        assert arr.shape == (128, 128, 3)

    def test_normalization_applied(self):
        """After ImageNet normalization values should NOT be in [0,1]."""
        png = _make_png_bytes(64, 64, "RGB")
        arr = preprocess_image(png, image_size=(64, 64))
        assert arr is not None
        # ImageNet norm shifts/scales; not all values in [0,1]
        assert not (arr.min() >= 0.0 and arr.max() <= 1.0)

    def test_deterministic_output(self):
        png = _make_png_bytes(100, 80, "RGB")
        arr1 = preprocess_image(png, image_size=(224, 224))
        arr2 = preprocess_image(png, image_size=(224, 224))
        assert arr1 is not None and arr2 is not None
        np.testing.assert_array_equal(arr1, arr2)

    def test_missing_image_returns_none(self):
        arr = preprocess_image(b"not_an_image")
        assert arr is None

    def test_corrupt_returns_none(self):
        arr = preprocess_image(_make_corrupt_bytes())
        assert arr is None

    def test_original_bytes_unchanged(self):
        """Preprocessing must not modify input bytes."""
        png = _make_png_bytes(64, 64, "RGB")
        original = bytes(png)
        _ = preprocess_image(png)
        assert png == original


# ---------------------------------------------------------------------------
# preprocess_batch
# ---------------------------------------------------------------------------

class TestPreprocessBatch:
    def test_batch_shape(self):
        pngs = [_make_png_bytes(64, 48, "RGB") for _ in range(3)]
        arr, valid_ids, error_ids = preprocess_batch(pngs, sample_ids=["a", "b", "c"])
        assert arr.shape == (3, 224, 224, 3)
        assert valid_ids == ["a", "b", "c"]
        assert error_ids == []

    def test_batch_with_errors(self):
        sources = [_make_png_bytes(64, 48), b"corrupt", _make_png_bytes(64, 48)]
        arr, valid_ids, error_ids = preprocess_batch(sources, sample_ids=["ok1", "bad", "ok2"])
        assert arr.shape[0] == 2
        assert "bad" in error_ids
        assert "ok1" in valid_ids and "ok2" in valid_ids

    def test_empty_batch(self):
        arr, valid_ids, error_ids = preprocess_batch([], sample_ids=[])
        assert arr.shape[0] == 0


# ---------------------------------------------------------------------------
# build_visual_manifest
# ---------------------------------------------------------------------------

class TestBuildVisualManifest:
    def test_manifest_valid_images(self):
        pngs = [_make_png_bytes(64, 48), _make_png_bytes(100, 75)]
        df = build_visual_manifest(pngs, sample_ids=["s1", "s2"])
        assert len(df) == 2
        assert df["is_valid"].sum() == 2
        assert "label" not in df.columns

    def test_manifest_with_none_sources(self):
        sources = [_make_png_bytes(64, 48), None, b"bad"]
        df = build_visual_manifest(sources, sample_ids=["s1", "s2", "s3"])
        assert len(df) == 3
        assert df[df["sample_id"] == "s2"]["is_valid"].iloc[0] == 0
        assert df[df["sample_id"] == "s2"]["mode"].iloc[0] == "MISSING"

    def test_manifest_schema(self):
        pngs = [_make_png_bytes(64, 48)]
        df = build_visual_manifest(pngs, sample_ids=["s1"])
        for key in VISUAL_FEATURE_SCHEMA:
            assert key in df.columns, f"Missing column: {key}"

    def test_manifest_no_label_column(self):
        pngs = [_make_png_bytes(64, 48)]
        df = build_visual_manifest(pngs, sample_ids=["s1"])
        assert "label" not in df.columns
        assert "typ" not in df.columns

    def test_sample_ids_preserved(self):
        pngs = [_make_png_bytes() for _ in range(4)]
        ids = ["id_a", "id_b", "id_c", "id_d"]
        df = build_visual_manifest(pngs, sample_ids=ids)
        assert list(df["sample_id"]) == ids


# ---------------------------------------------------------------------------
# Schema stability
# ---------------------------------------------------------------------------

class TestSchemaStability:
    def test_valid_record_has_all_schema_keys(self):
        png = _make_png_bytes()
        rec = validate_image(png, sample_id="x")
        d = rec.to_dict()
        for key in VISUAL_FEATURE_SCHEMA:
            assert key in d, f"Missing key: {key}"

    def test_invalid_record_has_all_schema_keys(self):
        rec = validate_image(b"not_image", sample_id="x")
        d = rec.to_dict()
        for key in VISUAL_FEATURE_SCHEMA:
            assert key in d, f"Missing key: {key}"
