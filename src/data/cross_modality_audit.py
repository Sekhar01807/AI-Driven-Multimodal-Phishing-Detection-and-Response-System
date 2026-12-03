"""Cross-modality consistency and association audit module.

Quantifies true multimodal triplet availability (URL, HTML, Screenshot) and checks
for conflicting labels or repeated URLs across disjoint dataset representations.
"""

from collections import Counter
from typing import Dict, List, Any, Optional, Set


def audit_cross_modality_combinations(
    sample_records: List[Dict[str, Any]],
    dataset_name: str = "dataset"
) -> Dict[str, Any]:
    """Audit the overlap and availability of individual and combined modalities."""
    total_samples = len(sample_records)
    if total_samples == 0:
        return {
            "dataset_name": dataset_name,
            "total_samples": 0,
            "modality_breakdown": {},
            "modality_combinations": {},
            "notes": "No sample records provided for cross-modality audit."
        }

    # Individual counts
    has_url_count = 0
    has_html_count = 0
    has_screenshot_count = 0
    has_label_count = 0

    # Mutually exclusive combinations
    combo_url_only = 0
    combo_url_html = 0
    combo_url_screenshot = 0
    combo_full_triplet = 0
    combo_html_screenshot_no_url = 0
    combo_other = 0

    urls: List[str] = []
    url_to_classes: Dict[str, Set[str]] = {}

    for s in sample_records:
        u = s.get("has_url", False)
        h = s.get("has_html", False) or s.get("has_html_text", False)
        img = s.get("has_screenshot", False) or s.get("has_image", False)
        lbl = s.get("has_label", False) or bool(s.get("label"))

        if u: has_url_count += 1
        if h: has_html_count += 1
        if img: has_screenshot_count += 1
        if lbl: has_label_count += 1

        url_str = s.get("url")
        if url_str:
            urls.append(url_str)
            label_val = str(s.get("label", "unspecified"))
            url_to_classes.setdefault(url_str, set()).add(label_val)

        if u and not h and not img:
            combo_url_only += 1
        elif u and h and not img:
            combo_url_html += 1
        elif u and not h and img:
            combo_url_screenshot += 1
        elif u and h and img:
            combo_full_triplet += 1
        elif not u and h and img:
            combo_html_screenshot_no_url += 1
        else:
            combo_other += 1

    conflicting_urls = {u: cs for u, cs in url_to_classes.items() if len(cs) > 1}

    return {
        "dataset_name": dataset_name,
        "total_samples": total_samples,
        "individual_modalities": {
            "url_available": has_url_count,
            "url_available_pct": round((has_url_count / total_samples) * 100, 2),
            "html_available": has_html_count,
            "html_available_pct": round((has_html_count / total_samples) * 100, 2),
            "screenshot_available": has_screenshot_count,
            "screenshot_available_pct": round((has_screenshot_count / total_samples) * 100, 2),
            "label_available": has_label_count,
            "label_available_pct": round((has_label_count / total_samples) * 100, 2),
        },
        "modality_combinations": {
            "url_only": combo_url_only,
            "url_and_html_only": combo_url_html,
            "url_and_screenshot_only": combo_url_screenshot,
            "url_html_and_screenshot_triplet": combo_full_triplet,
            "html_and_screenshot_no_url": combo_html_screenshot_no_url,
            "other_combinations": combo_other,
        },
        "modality_combinations_pct": {
            "url_only": round((combo_url_only / total_samples) * 100, 2),
            "url_and_html_only": round((combo_url_html / total_samples) * 100, 2),
            "url_and_screenshot_only": round((combo_url_screenshot / total_samples) * 100, 2),
            "url_html_and_screenshot_triplet": round((combo_full_triplet / total_samples) * 100, 2),
            "html_and_screenshot_no_url": round((combo_html_screenshot_no_url / total_samples) * 100, 2),
            "other_combinations": round((combo_other / total_samples) * 100, 2),
        },
        "conflicting_labels_count": len(conflicting_urls),
        "conflicting_labels_preview": [
            {"url": u, "labels": sorted(list(cs))} for u, cs in list(conflicting_urls.items())[:5]
        ],
    }
