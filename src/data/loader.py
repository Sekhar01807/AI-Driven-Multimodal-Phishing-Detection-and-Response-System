"""
src/data/loader.py
------------------
Raw dataset ingestion for the AI-Driven Multimodal Phishing Detection system.

Handles three dataset sources:
  - D1  : Dataset(D1).zip  — CSV with URL + HTML features (60,252 rows)
  - MMLLM: Multimodal_LLM_Phishing_Detection-main.zip — triplets (URL, HTML, screenshot)
  - Phish360: phish360.zip — encrypted (AES-99), handled gracefully

All public functions return plain Python dicts or pandas DataFrames so that
downstream code has no loader-specific coupling.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _open_zip(path: Path) -> zipfile.ZipFile:
    """Open a zip archive, raising a clear error for encrypted files."""
    zf = zipfile.ZipFile(path, "r")
    # Probe first entry for AES-99 encryption
    for info in zf.infolist():
        if info.compress_type == 99:
            zf.close()
            raise ValueError(
                f"{path.name} uses WinZip AES-99 encryption and cannot be "
                "read by Python's zipfile module. Extract it manually first."
            )
        break  # only check first entry
    return zf


def _find_csv_in_zip(zf: zipfile.ZipFile, hint: str = "") -> Optional[str]:
    """Return the name of the first CSV file in the archive matching hint."""
    names = zf.namelist()
    candidates = [n for n in names if n.lower().endswith(".csv")]
    if hint:
        preferred = [n for n in candidates if hint.lower() in n.lower()]
        if preferred:
            return preferred[0]
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# D1 loader — Dataset(D1).zip
# ---------------------------------------------------------------------------

def load_d1(zip_path: Path) -> pd.DataFrame:
    """
    Load Dataset(D1).zip into a DataFrame.

    Expected schema
    ---------------
    - 'url'     : raw URL string
    - 'label'   : +1 (phishing) / -1 (legitimate)
    - Additional HTML/URL feature columns (numeric)

    Returns
    -------
    pd.DataFrame with dtypes coerced and index reset.
    """
    zip_path = Path(zip_path)
    logger.info("Loading D1 from %s", zip_path.name)

    with _open_zip(zip_path) as zf:
        csv_name = _find_csv_in_zip(zf)
        if csv_name is None:
            raise FileNotFoundError(f"No CSV found inside {zip_path.name}")
        logger.info("  Reading %s", csv_name)
        with zf.open(csv_name) as fh:
            df = pd.read_csv(fh, low_memory=False)

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Coerce label column to int if possible
    if "label" in df.columns:
        df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.reset_index(drop=True)
    logger.info("  D1 loaded: %d rows × %d cols", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# MMLLM loader — Multimodal_LLM_Phishing_Detection-main.zip
# ---------------------------------------------------------------------------

def load_mmllm_manifest(zip_path: Path) -> pd.DataFrame:
    """
    Load the metadata manifest (CSV/JSON) from the MMLLM dataset zip.

    The archive contains per-sample triplets:
        <id>/url.txt  |  <id>/page.html  |  <id>/screenshot.png

    This function reads the top-level CSV (if present) that maps sample IDs
    to labels, and returns it as a DataFrame.  Image bytes and HTML are NOT
    loaded here to avoid OOM; use load_mmllm_sample() for individual samples.

    Returns
    -------
    pd.DataFrame with at minimum columns: ['sample_id', 'label']
    """
    zip_path = Path(zip_path)
    logger.info("Loading MMLLM manifest from %s", zip_path.name)

    with _open_zip(zip_path) as zf:
        names = zf.namelist()

        # Try manifest CSV first
        csv_name = _find_csv_in_zip(zf, hint="label")
        if csv_name is None:
            csv_name = _find_csv_in_zip(zf)

        if csv_name:
            logger.info("  Reading manifest CSV: %s", csv_name)
            with zf.open(csv_name) as fh:
                df = pd.read_csv(fh)
            df.columns = [c.strip().lower() for c in df.columns]
            return df.reset_index(drop=True)

        # Fallback: reconstruct manifest from directory structure
        logger.info("  No manifest CSV found — reconstructing from directory tree")
        records = []
        url_files = [n for n in names if n.endswith("url.txt")]
        for uf in url_files:
            parts = uf.replace("\\", "/").split("/")
            sample_id = parts[-2] if len(parts) >= 2 else parts[0]
            try:
                with zf.open(uf) as fh:
                    url = fh.read().decode("utf-8", errors="replace").strip()
            except Exception:
                url = ""
            records.append({"sample_id": sample_id, "url": url})

        df = pd.DataFrame(records)
        logger.info("  Reconstructed manifest: %d samples", len(df))
        return df


def load_mmllm_sample(
    zip_path: Path, sample_id: str
) -> dict[str, object]:
    """
    Load a single MMLLM sample by ID.

    Returns
    -------
    dict with keys:
      - 'url'        : str
      - 'html'       : str
      - 'image_bytes': bytes  (PNG)
      - 'sample_id'  : str
    Missing modalities are None.
    """
    zip_path = Path(zip_path)
    result: dict[str, object] = {
        "sample_id": sample_id,
        "url": None,
        "html": None,
        "image_bytes": None,
    }

    with _open_zip(zip_path) as zf:
        names_set = set(zf.namelist())

        def _try_read(suffix: str, binary: bool = False):
            for candidate in [
                f"{sample_id}/{suffix}",
                f"Multimodal_LLM_Phishing_Detection-main/{sample_id}/{suffix}",
            ]:
                if candidate in names_set:
                    with zf.open(candidate) as fh:
                        return fh.read() if binary else fh.read().decode("utf-8", errors="replace")
            return None

        result["url"] = _try_read("url.txt")
        result["html"] = _try_read("page.html")
        result["image_bytes"] = _try_read("screenshot.png", binary=True)

    return result


# ---------------------------------------------------------------------------
# Phish360 loader — phish360.zip (AES-99 encrypted)
# ---------------------------------------------------------------------------

def load_phish360(zip_path: Path, password: Optional[str] = None) -> pd.DataFrame:
    """
    Attempt to load phish360.zip.

    This archive uses WinZip AES-99 encryption which Python's zipfile module
    does not support natively.  If a password is supplied we attempt to use
    the `pyzipper` library (optional dependency).

    Parameters
    ----------
    zip_path : Path
    password : str, optional — decryption password

    Returns
    -------
    pd.DataFrame if successful, otherwise raises RuntimeError with guidance.
    """
    zip_path = Path(zip_path)
    logger.info("Loading Phish360 from %s", zip_path.name)

    if password is None:
        raise RuntimeError(
            "phish360.zip is AES-99 encrypted. Provide the decryption password "
            "or manually extract the archive before calling this function."
        )

    try:
        import pyzipper  # optional dependency
    except ImportError:
        raise RuntimeError(
            "pyzipper is required to open AES-encrypted zips. "
            "Install it with: pip install pyzipper"
        ) from None

    with pyzipper.AESZipFile(zip_path, "r") as zf:
        zf.setpassword(password.encode())
        names = zf.namelist()
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError("No CSV found in phish360.zip after decryption")
        with zf.open(csv_names[0]) as fh:
            df = pd.read_csv(fh, low_memory=False)

    df.columns = [c.strip().lower() for c in df.columns]
    df = df.reset_index(drop=True)
    logger.info("  Phish360 loaded: %d rows × %d cols", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def load_dataset(name: str, zip_path: Path, **kwargs) -> pd.DataFrame:
    """
    Unified loader dispatcher.

    Parameters
    ----------
    name     : 'd1' | 'mmllm' | 'phish360'
    zip_path : Path to the zip archive
    **kwargs : passed to the underlying loader (e.g., password= for phish360)
    """
    loaders = {
        "d1": load_d1,
        "mmllm": load_mmllm_manifest,
        "phish360": load_phish360,
    }
    name = name.lower()
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(loaders)}")
    return loaders[name](zip_path, **kwargs)
