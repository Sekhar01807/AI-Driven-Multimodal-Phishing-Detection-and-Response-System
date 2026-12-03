"""
Classical visual feature extraction for uploaded webpage screenshots.
Matches the exact 33 features defined in src/vision/models.py:VISUAL_FEATURE_SCHEMA
and extracted in Phase 5B (data/processed/visual_features_mmllm.csv).
"""

from __future__ import annotations

import io
from typing import Dict, Tuple, Union

import numpy as np
from PIL import Image

from src.vision.feature_extractor import validate_image
from src.vision.models import VISUAL_FEATURE_SCHEMA

# Match research pipeline behavior for high-resolution full-page captures
Image.MAX_IMAGE_PIXELS = None


def extract_classical_visual_features(
    source: Union[bytes, bytearray],
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """
    Validate raw image bytes via src.vision.feature_extractor.validate_image and
    extract the exact 33 classical visual descriptors expected by the trained
    Visual Random Forest pipeline.

    Returns
    -------
    (features_dict, image_metadata)
        features_dict maps all 33 canonical keys from VISUAL_FEATURE_SCHEMA.
        image_metadata holds width, height, and format.
    Raises
    ------
    ValueError
        If the uploaded bytes cannot be decoded as a supported image.
    """
    raw_bytes = bytes(source)
    validation = validate_image(raw_bytes)
    if not validation.is_valid or validation.width is None or validation.height is None:
        raise ValueError(validation.error_msg or "Invalid or unsupported image file.")

    orig_w = int(validation.width)
    orig_h = int(validation.height)

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img_format = str(img.format or "UNKNOWN")
        if img.mode != "RGB":
            if img.mode == "RGBA":
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=img.split()[3])
                img_rgb = bg
            else:
                img_rgb = img.convert("RGB")
        else:
            img_rgb = img

        thumb = img_rgb.resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.array(thumb, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    aspect_ratio = float(orig_w / max(orig_h, 1))
    log_w = float(np.log1p(orig_w))
    log_h = float(np.log1p(orig_h))
    total_pixels = float(orig_w * orig_h)

    mean_r, mean_g, mean_b = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
    std_r, std_g, std_b = float(np.std(r)), float(np.std(g)), float(np.std(b))

    def _skew(x: np.ndarray, m: float, s: float) -> float:
        return float(np.mean(((x - m) / (s + 1e-6)) ** 3))

    skew_r = _skew(r, mean_r, std_r)
    skew_g = _skew(g, mean_g, std_g)
    skew_b = _skew(b, mean_b, std_b)

    brightness_mean = float(np.mean(gray))
    brightness_std = float(np.std(gray))
    contrast_rms = brightness_std

    white_mask = (r > 240) & (g > 240) & (b > 240)
    dark_mask = (r < 30) & (g < 30) & (b < 30)
    white_pixel_ratio = float(np.mean(white_mask))
    dark_pixel_ratio = float(np.mean(dark_mask))

    hist, _ = np.histogram(gray, bins=32, range=(0, 256), density=True)
    hist = hist[hist > 0]
    color_entropy = float(-np.sum(hist * np.log2(hist)))

    hist_feats: Dict[str, float] = {}
    for c_idx, c_name in enumerate(["r", "g", "b"]):
        ch_hist, _ = np.histogram(arr[:, :, c_idx], bins=4, range=(0, 256), density=True)
        for b_idx, val in enumerate(ch_hist):
            hist_feats[f"hist_{c_name}_{b_idx}"] = float(val)

    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    grad_mag = np.pad(dx, ((0, 0), (0, 1))) + np.pad(dy, ((0, 1), (0, 0)))
    edge_density = float(np.mean(grad_mag > 30.0))
    mean_edge_intensity = float(np.mean(grad_mag))

    features: Dict[str, float] = {
        "aspect_ratio": aspect_ratio,
        "log_width": log_w,
        "log_height": log_h,
        "total_pixels": total_pixels,
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "std_r": std_r,
        "std_g": std_g,
        "std_b": std_b,
        "skew_r": skew_r,
        "skew_g": skew_g,
        "skew_b": skew_b,
        "brightness_mean": brightness_mean,
        "brightness_std": brightness_std,
        "contrast_rms": contrast_rms,
        "white_pixel_ratio": white_pixel_ratio,
        "dark_pixel_ratio": dark_pixel_ratio,
        "color_entropy": color_entropy,
        "edge_density": edge_density,
        "mean_edge_intensity": mean_edge_intensity,
    }
    features.update(hist_feats)

    # Preserve exact schema completeness
    missing_keys = set(VISUAL_FEATURE_SCHEMA.keys()) - set(features.keys())
    if missing_keys:
        raise RuntimeError(f"Visual feature extraction missing keys: {sorted(missing_keys)}")

    meta = {
        "width": orig_w,
        "height": orig_h,
        "format": img_format,
    }
    return features, meta
