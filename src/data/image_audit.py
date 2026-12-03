"""Screenshot and visual modality audit module.

Inspects visual assets, extracts image geometry (dimensions, color channels, bit depth)
from binary headers without external dependencies, and audits visual representation integrity.
"""

import struct
from collections import Counter
from typing import Dict, List, Any, Optional, Tuple


def parse_png_header(data: bytes) -> Optional[Dict[str, Any]]:
    """Parse PNG IHDR chunk for image dimensions and color depth."""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">LL", data[16:24])
        bit_depth = data[24]
        color_type = data[25]
        
        # PNG color types:
        # 0: Grayscale, 2: RGB, 3: Indexed, 4: Grayscale + Alpha, 6: RGBA
        color_mode_map = {
            0: "Grayscale (1-channel)",
            2: "RGB (3-channel)",
            3: "Indexed (Palette)",
            4: "Grayscale + Alpha (2-channel)",
            6: "RGBA (4-channel)",
        }

        return {
            "format": "PNG",
            "width": width,
            "height": height,
            "dimensions": f"{width}x{height}",
            "bit_depth": bit_depth,
            "color_type_code": color_type,
            "color_mode": color_mode_map.get(color_type, f"Custom ({color_type})"),
            "valid": True,
        }
    return None


def parse_jpeg_header(data: bytes) -> Optional[Dict[str, Any]]:
    """Parse JPEG SOF0 chunk for image dimensions."""
    if len(data) >= 2 and data[:2] == b"\xff\xd8":
        idx = 2
        while idx < len(data) - 9:
            if data[idx] == 0xFF:
                marker = data[idx + 1]
                # SOF0 (Baseline) or SOF2 (Progressive)
                if marker in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack(">HH", data[idx + 5:idx + 9])
                    channels = data[idx + 9]
                    return {
                        "format": "JPEG",
                        "width": w,
                        "height": h,
                        "dimensions": f"{w}x{h}",
                        "bit_depth": 8,
                        "color_type_code": channels,
                        "color_mode": "RGB (3-channel)" if channels == 3 else f"{channels}-channel",
                        "valid": True,
                    }
                else:
                    length = struct.unpack(">H", data[idx + 2:idx + 4])[0]
                    idx += 2 + length
            else:
                idx += 1
    return None


def audit_image_metadata_list(
    image_records: List[Dict[str, Any]],
    dataset_name: str = "dataset"
) -> Dict[str, Any]:
    """Audit a list of screenshot records across valid dimensions, formats, and classes."""
    total_references = len(image_records)
    if total_references == 0:
        return {
            "dataset_name": dataset_name,
            "total_references": 0,
            "available_images": 0,
            "missing_or_unreadable": 0,
            "formats": {},
            "common_dimensions": {},
            "availability_by_class": {},
            "notes": "No visual records provided."
        }

    available_count = 0
    missing_or_unreadable = 0
    formats = Counter()
    dimensions = Counter()
    availability_by_class: Dict[str, Dict[str, int]] = {}

    for rec in image_records:
        cls_name = rec.get("class", "unknown")
        if cls_name not in availability_by_class:
            availability_by_class[cls_name] = {"total": 0, "available": 0, "missing": 0}
        
        availability_by_class[cls_name]["total"] += 1

        is_present = rec.get("has_image", False)
        img_info = rec.get("image_info")

        if is_present and img_info and img_info.get("valid", False):
            available_count += 1
            availability_by_class[cls_name]["available"] += 1
            fmt = img_info.get("format", "Unknown")
            dim = img_info.get("dimensions", "Unknown")
            formats[fmt] += 1
            dimensions[dim] += 1
        else:
            missing_or_unreadable += 1
            availability_by_class[cls_name]["missing"] += 1

    return {
        "dataset_name": dataset_name,
        "total_references": total_references,
        "available_images": available_count,
        "availability_pct": round((available_count / total_references) * 100, 2) if total_references else 0.0,
        "missing_or_unreadable": missing_or_unreadable,
        "formats_distribution": dict(formats),
        "top_resolutions": dict(dimensions.most_common(10)),
        "availability_by_class": availability_by_class,
    }
