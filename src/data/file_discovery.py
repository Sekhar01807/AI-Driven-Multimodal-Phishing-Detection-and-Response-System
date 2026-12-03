"""Dataset file discovery and raw integrity auditing module.

Recursively discovers supported data files and raw archives within the repository,
validates their readability, and computes SHA-256 checksums for immutability verification.
"""

import hashlib
import os
import zipfile
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


SUPPORTED_TABULAR_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".parquet"}
SUPPORTED_ARCHIVE_EXTENSIONS = {".zip", ".tar.gz", ".tgz"}


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    """Compute the SHA-256 checksum of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def inspect_raw_archive(archive_path: Path) -> Dict[str, Any]:
    """Inspect the internal structure of a raw dataset archive without decompressing it."""
    archive_info: Dict[str, Any] = {
        "is_archive": True,
        "format": archive_path.suffix.lower(),
        "total_entries": 0,
        "uncompressed_bytes": 0,
        "is_encrypted": False,
        "contains_tabular": False,
        "contains_html": False,
        "contains_images": False,
        "sample_entries": [],
        "extensions_summary": {},
        "error": None,
    }

    if archive_path.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(archive_path, "r") as z:
                infolist = z.infolist()
                archive_info["total_entries"] = len(infolist)
                archive_info["uncompressed_bytes"] = sum(f.file_size for f in infolist)
                
                exts: Dict[str, int] = {}
                for info in infolist:
                    ext = os.path.splitext(info.filename)[1].lower()
                    exts[ext] = exts.get(ext, 0) + 1
                    
                    if info.flag_bits & 0x1:
                        archive_info["is_encrypted"] = True
                    if ext in (".csv", ".tsv", ".json", ".jsonl", ".parquet"):
                        archive_info["contains_tabular"] = True
                    elif ext in (".html", ".htm"):
                        archive_info["contains_html"] = True
                    elif ext in (".png", ".jpg", ".jpeg", ".webp"):
                        archive_info["contains_images"] = True

                archive_info["extensions_summary"] = exts
                archive_info["sample_entries"] = [f.filename for f in infolist[:10]]
        except Exception as e:
            archive_info["error"] = str(e)

    return archive_info


def discover_dataset_files(
    raw_data_dir: str = "data/raw",
    workspace_root: str = "."
) -> Dict[str, Any]:
    """Recursively discover supported data files and raw archives.
    
    Treats everything discovered as immutable source data.
    """
    raw_dir_path = Path(raw_data_dir)
    root_path = Path(workspace_root)

    results: Dict[str, Any] = {
        "raw_dir": str(raw_dir_path),
        "raw_dir_exists": raw_dir_path.exists(),
        "raw_dir_empty": True,
        "discovered_loose_files": [],
        "discovered_raw_archives": [],
        "unsupported_files": [],
        "total_discovered": 0,
    }

    # 1. Scan data/raw/ recursively
    if raw_dir_path.exists():
        for root, dirs, files in os.walk(raw_dir_path):
            for file_name in files:
                full_path = Path(root) / file_name
                rel_path = full_path.relative_to(root_path)
                ext = full_path.suffix.lower()

                if file_name == ".gitkeep":
                    continue

                try:
                    file_size = full_path.stat().st_size
                    checksum = compute_sha256(full_path)
                except (PermissionError, OSError) as e:
                    continue

                results["raw_dir_empty"] = False

                file_record = {
                    "relative_path": str(rel_path).replace("\\", "/"),
                    "filename": file_name,
                    "extension": ext,
                    "size_bytes": file_size,
                    "size_mb": round(file_size / (1024 * 1024), 3),
                    "sha256": checksum,
                    "readable": True,
                    "error": None,
                }

                if ext in SUPPORTED_TABULAR_EXTENSIONS:
                    results["discovered_loose_files"].append(file_record)
                elif ext in SUPPORTED_ARCHIVE_EXTENSIONS:
                    archive_meta = inspect_raw_archive(full_path)
                    file_record.update(archive_meta)
                    results["discovered_raw_archives"].append(file_record)
                else:
                    results["unsupported_files"].append(file_record)

    # 2. Check workspace root for raw dataset archives
    if root_path.exists():
        for file_name in os.listdir(root_path):
            full_path = root_path / file_name
            if full_path.is_file():
                ext = full_path.suffix.lower()
                # If archive in root and likely a dataset archive
                if ext in SUPPORTED_ARCHIVE_EXTENSIONS and any(term in file_name.lower() for term in ["dataset", "phish", "llm"]):
                    rel_path = full_path.relative_to(root_path)
                    file_size = full_path.stat().st_size
                    checksum = compute_sha256(full_path)
                    
                    file_record = {
                        "relative_path": str(rel_path).replace("\\", "/"),
                        "filename": file_name,
                        "extension": ext,
                        "size_bytes": file_size,
                        "size_mb": round(file_size / (1024 * 1024), 3),
                        "size_gb": round(file_size / (1024 ** 3), 4),
                        "sha256": checksum,
                        "readable": True,
                        "error": None,
                    }
                    archive_meta = inspect_raw_archive(full_path)
                    file_record.update(archive_meta)
                    results["discovered_raw_archives"].append(file_record)

    results["total_discovered"] = (
        len(results["discovered_loose_files"]) + len(results["discovered_raw_archives"])
    )
    return results
