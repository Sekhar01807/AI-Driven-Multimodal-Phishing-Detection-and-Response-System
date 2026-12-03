"""
Upload validation and controlled file storage utilities.
Prevents path traversal, validates file signatures/sizes, never executes uploaded HTML,
and stores artifacts under server-generated UUID paths without exposing OS paths.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import UploadFile

from src.vision.feature_extractor import validate_image

_ALLOWED_HTML_EXTENSIONS = {".html", ".htm", ".txt"}
_ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


async def read_and_validate_html_upload(
    file: UploadFile,
    max_bytes: int,
) -> tuple[str, bytes]:
    """
    Validate and decode an uploaded HTML file safely without executing any markup.
    Rejects binary payloads (e.g., null bytes, PNG/PDF signatures) and oversized files.
    """
    filename = Path(file.filename or "upload.html").name
    ext = Path(filename).suffix.lower()
    if ext and ext not in _ALLOWED_HTML_EXTENSIONS:
        raise ValueError(
            f"Unsupported HTML file extension '{ext}'. Permitted: {sorted(_ALLOWED_HTML_EXTENSIONS)}"
        )

    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) == 0:
        raise ValueError("Uploaded HTML file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded HTML exceeds maximum permitted size of {max_bytes // (1024 * 1024)} MB."
        )

    # Reject obvious binary headers / null bytes
    if b"\x00" in raw_bytes[:1024] or raw_bytes.startswith((b"\x89PNG", b"\xff\xd8\xff", b"%PDF")):
        raise ValueError("Uploaded HTML appears to be a binary file rather than HTML text.")

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    if not decoded.strip():
        raise ValueError("Uploaded HTML contains only whitespace.")

    return decoded, raw_bytes


async def read_and_validate_image_upload(
    file: UploadFile,
    max_bytes: int,
) -> tuple[bytes, str]:
    """
    Validate an uploaded screenshot image by size, extension, and PIL image decoding.
    Returns (raw_bytes, safe_extension).
    """
    filename = Path(file.filename or "screenshot.png").name
    ext = Path(filename).suffix.lower()
    if ext and ext not in _ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{ext}'. Permitted: {sorted(_ALLOWED_IMAGE_EXTENSIONS)}"
        )

    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) == 0:
        raise ValueError("Uploaded screenshot file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded screenshot exceeds maximum permitted size of {max_bytes // (1024 * 1024)} MB."
        )

    validation = validate_image(raw_bytes)
    if not validation.is_valid:
        raise ValueError(validation.error_msg or "Uploaded screenshot is corrupt or invalid.")

    import io
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        fmt = (img.format or "png").lower()
    safe_ext = f".{fmt}" if not fmt.startswith(".") else fmt
    if safe_ext == ".jpeg":
        safe_ext = ".jpg"
    if safe_ext not in _ALLOWED_IMAGE_EXTENSIONS:
        safe_ext = ".png"

    return raw_bytes, safe_ext


def save_controlled_artifact(
    uploads_dir: Path,
    analysis_id: str,
    kind: str,
    raw_bytes: bytes,
    extension: str,
) -> str:
    """
    Persist uploaded evidence under a deterministic server-generated filename.
    Returns only a relative opaque reference (never an absolute local OS path).
    """
    safe_id = "".join(ch for ch in analysis_id if ch.isalnum() or ch in ("-", "_"))
    safe_ext = extension if extension.startswith(".") else f".{extension}"
    target_dir = (uploads_dir / safe_id).resolve()
    uploads_root = uploads_dir.resolve()
    if uploads_root not in target_dir.parents and target_dir != uploads_root:
        raise ValueError("Invalid storage target path.")

    target_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{kind}_{uuid.uuid4().hex[:8]}{safe_ext}"
    target_path = target_dir / filename
    target_path.write_bytes(raw_bytes)
    return f"{safe_id}/{filename}"


def resolve_controlled_artifact(uploads_dir: Path, reference: Optional[str]) -> Optional[Path]:
    """Safely resolve a stored relative artifact reference preventing path traversal."""
    if not reference:
        return None
    base = uploads_dir.resolve()
    candidate = (base / reference).resolve()
    if base not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate
