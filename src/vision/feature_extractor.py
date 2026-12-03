"""
src/vision/feature_extractor.py
---------------------------------
Screenshot preprocessing and visual metadata extraction for phishing detection.

Design principles
-----------------
- Uses Pillow for safe image loading only. No model inference in this phase.
- Never downloads pretrained weights automatically.
- Corrupt or unreadable images are handled without crashing the pipeline.
- Original images are never modified.
- Preprocessing is deterministic given the same configuration.
- Grayscale and RGBA images are converted to RGB.

Dataset context
---------------
The MMLLM dataset contains 1,855 PNG screenshots embedded as nested ZIPs
(path: MMLLM_Benign/<n>/<name>.zip → <hash>/screenshot_aft.png).
D1 contains no screenshots.
Phish360 is encrypted and inaccessible without a password.

Visual embedding note
---------------------
Learned visual embeddings (ResNet18 or similar) are deferred to Phase 4
(model training). This phase only:
  1. Validates image readability, dimensions, and format.
  2. Applies deterministic preprocessing (resize + normalize).
  3. Records a visual manifest (sample_id, path/source, w, h, mode, valid).

Feature schema
--------------
See VISUAL_FEATURE_SCHEMA at bottom.
"""

from __future__ import annotations

import io
import logging
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: Pillow
# ---------------------------------------------------------------------------
try:
    from PIL import Image, UnidentifiedImageError
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False
    logger.error(
        "Pillow not installed. Visual feature extraction unavailable. "
        "Install with: pip install Pillow"
    )

# ---------------------------------------------------------------------------
# Default preprocessing config (matches project.yaml visual settings)
# ---------------------------------------------------------------------------

DEFAULT_IMAGE_SIZE: tuple[int, int] = (224, 224)

# ImageNet normalization constants (used by torchvision models)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

MISSING_INT = -1

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class VisualRecord:
    """Metadata record for one image sample."""
    sample_id: str
    source:    str          # file path or archive path; never contains label info
    width:     int          # original width; MISSING_INT if unreadable
    height:    int          # original height; MISSING_INT if unreadable
    mode:      str          # PIL mode string or 'MISSING' / 'ERROR'
    is_valid:  int          # 1 if loaded successfully; 0 otherwise
    error_msg: str          # '' if valid; short error description if not

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Image loading and validation
# ---------------------------------------------------------------------------

def _load_image(source: Union[str, Path, bytes]) -> tuple[Optional["Image.Image"], str]:
    """
    Load an image from a file path or raw bytes.

    Returns (PIL.Image, '') on success, (None, error_msg) on failure.
    """
    if not _PIL_AVAILABLE:
        return None, "Pillow not installed"

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                return None, f"File not found: {path}"
            img = Image.open(path)
            img.verify()  # checks for corruption
            img = Image.open(path)  # reopen after verify (verify closes the file)
        elif isinstance(source, (bytes, bytearray)):
            buf = io.BytesIO(source)
            img = Image.open(buf)
            img.verify()
            buf.seek(0)
            img = Image.open(buf)
        else:
            return None, f"Unsupported source type: {type(source)}"

        return img, ""

    except UnidentifiedImageError:
        return None, "UnidentifiedImageError: not a valid image format"
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:120]}"


def validate_image(
    source: Union[str, Path, bytes],
    sample_id: str = "",
) -> VisualRecord:
    """
    Validate an image source and return a VisualRecord.

    Parameters
    ----------
    source    : file path (str/Path) or raw image bytes
    sample_id : identifier for this sample

    Returns
    -------
    VisualRecord with metadata; is_valid=0 on any failure.
    """
    source_str = str(source) if not isinstance(source, bytes) else "<bytes>"
    img, err = _load_image(source)

    if img is None:
        return VisualRecord(
            sample_id=sample_id,
            source=source_str,
            width=MISSING_INT,
            height=MISSING_INT,
            mode="ERROR",
            is_valid=0,
            error_msg=err,
        )

    w, h = img.size
    mode = img.mode

    return VisualRecord(
        sample_id=sample_id,
        source=source_str,
        width=w,
        height=h,
        mode=mode,
        is_valid=1,
        error_msg="",
    )


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(
    source: Union[str, Path, bytes],
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> Optional[np.ndarray]:
    """
    Load, resize, convert to RGB, and normalize an image.

    Parameters
    ----------
    source     : file path or raw image bytes
    image_size : target (width, height) — default (224, 224)
    mean       : per-channel normalization mean (ImageNet default)
    std        : per-channel normalization std  (ImageNet default)

    Returns
    -------
    np.ndarray of shape (H, W, 3), dtype float32, in [~-2.1, ~2.6] range
    after ImageNet normalization. Returns None if the image cannot be loaded.

    Notes
    -----
    - Deterministic: same input + config → same array.
    - Uses BILINEAR resampling (PIL.Image.Resampling.BILINEAR).
    - Handles grayscale (L) → RGB, RGBA → RGB.
    - Does NOT train any model. Does NOT download weights.
    - Original files are NOT modified.
    """
    if not _PIL_AVAILABLE:
        return None

    img, err = _load_image(source)
    if img is None:
        logger.warning("preprocess_image: %s", err)
        return None

    # Convert mode to RGB
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    # Resize
    try:
        resample = Image.Resampling.BILINEAR  # Pillow >= 9.1
    except AttributeError:
        resample = Image.BILINEAR             # older Pillow
    img = img.resize(image_size, resample=resample)

    # To float32 numpy array, HWC
    arr = np.array(img, dtype=np.float32) / 255.0  # [0, 1]

    # Normalize channel-wise
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr  = np.array(std,  dtype=np.float32)
    arr = (arr - mean_arr) / std_arr

    return arr


def preprocess_batch(
    sources,
    sample_ids=None,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Preprocess a batch of images.

    Parameters
    ----------
    sources    : iterable of file paths or bytes
    sample_ids : aligned iterable of sample IDs, or None
    image_size : target dimensions
    mean, std  : normalization constants

    Returns
    -------
    (array, valid_ids, error_ids)
      array     : np.ndarray shape (N_valid, H, W, 3) float32
      valid_ids : list of sample IDs for successfully processed images
      error_ids : list of sample IDs that failed
    """
    sources = list(sources)
    ids = list(sample_ids) if sample_ids is not None else [str(i) for i in range(len(sources))]

    arrays = []
    valid_ids = []
    error_ids = []

    for src, sid in zip(sources, ids):
        arr = preprocess_image(src, image_size=image_size, mean=mean, std=std)
        if arr is not None:
            arrays.append(arr)
            valid_ids.append(sid)
        else:
            error_ids.append(sid)

    if arrays:
        batch = np.stack(arrays, axis=0)
    else:
        batch = np.empty((0, image_size[1], image_size[0], 3), dtype=np.float32)

    return batch, valid_ids, error_ids


# ---------------------------------------------------------------------------
# Visual manifest builder
# ---------------------------------------------------------------------------

def build_visual_manifest(sources, sample_ids) -> "pd.DataFrame":
    """
    Validate a collection of image sources and build a visual manifest DataFrame.

    Parameters
    ----------
    sources    : iterable of file paths, bytes, or None
    sample_ids : iterable of IDs aligned with sources

    Returns
    -------
    pd.DataFrame with columns from VisualRecord.

    Notes
    -----
    This function does not load all images into memory simultaneously.
    It reads each image, records metadata, then closes it.
    """
    import pandas as pd

    records = []
    for src, sid in zip(sources, sample_ids):
        if src is None:
            rec = VisualRecord(
                sample_id=str(sid),
                source="<missing>",
                width=MISSING_INT,
                height=MISSING_INT,
                mode="MISSING",
                is_valid=0,
                error_msg="Source was None",
            )
        else:
            rec = validate_image(src, sample_id=str(sid))
        records.append(rec.to_dict())

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Feature schema documentation
# ---------------------------------------------------------------------------

VISUAL_FEATURE_SCHEMA: dict[str, dict] = {
    "sample_id": {"type": "str",  "missing": "",           "desc": "Sample identifier"},
    "source":    {"type": "str",  "missing": "<missing>",   "desc": "Image file path or archive path"},
    "width":     {"type": "int",  "missing": MISSING_INT,   "desc": "Original image width in pixels"},
    "height":    {"type": "int",  "missing": MISSING_INT,   "desc": "Original image height in pixels"},
    "mode":      {"type": "str",  "missing": "MISSING",     "desc": "PIL image mode (RGB, L, RGBA, etc.)"},
    "is_valid":  {"type": "int",  "missing": 0,             "desc": "1 if image loaded successfully; 0 otherwise"},
    "error_msg": {"type": "str",  "missing": "",            "desc": "Error description if is_valid=0; empty string otherwise"},
}

# Preprocessing output shape (not a feature — for documentation only)
PREPROCESSED_ARRAY_SHAPE = "float32 ndarray of shape (H={h}, W={w}, C=3) after ImageNet normalization"
