"""HTML and DOM structure safe audit module.

Safely parses HTML markup using Python's standard library HTMLParser without
executing JavaScript, rendering DOM scripts, or downloading external network assets.
"""

import math
from html.parser import HTMLParser
from typing import Dict, List, Any, Optional, Iterable


class SafeDOMTagCounter(HTMLParser):
    """Safe HTML tag counter relying solely on declarative parsing without script execution."""

    def __init__(self):
        super().__init__()
        self.forms = 0
        self.inputs = 0
        self.password_inputs = 0
        self.scripts = 0
        self.iframes = 0
        self.anchors = 0
        self.text_char_count = 0
        self.parse_errors = 0

    def handle_starttag(self, tag: str, attrs: list):
        t = tag.lower()
        if t == "form":
            self.forms += 1
        elif t == "input":
            self.inputs += 1
            for k, v in attrs:
                if k.lower() == "type" and v and v.lower() == "password":
                    self.password_inputs += 1
        elif t == "script":
            self.scripts += 1
        elif t == "iframe":
            self.iframes += 1
        elif t == "a":
            self.anchors += 1

    def handle_data(self, data: str):
        self.text_char_count += len(data.strip())

    def error(self, message: str):
        self.parse_errors += 1


def _calculate_summary_statistics(values: List[float]) -> Dict[str, Any]:
    """Calculate basic summary statistics for a numeric list."""
    if not values:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "std": 0.0}
    
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    mean_val = sum(sorted_vals) / n
    variance = sum((x - mean_val) ** 2 for x in sorted_vals) / n
    std_val = math.sqrt(variance)
    median_val = sorted_vals[n // 2] if n % 2 != 0 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0

    return {
        "min": round(sorted_vals[0], 2),
        "max": round(sorted_vals[-1], 2),
        "mean": round(mean_val, 2),
        "median": round(median_val, 2),
        "std": round(std_val, 2),
    }


def audit_html_collection(
    html_documents: Iterable[str],
    dataset_name: str = "dataset"
) -> Dict[str, Any]:
    """Audit a collection of HTML documents or extracted text features safely."""
    total_samples = 0
    missing_or_empty = 0
    usable_text_count = 0
    parsing_errors = 0

    doc_lengths: List[float] = []
    text_lengths: List[float] = []

    total_forms = 0
    total_inputs = 0
    total_passwords = 0
    total_scripts = 0
    total_iframes = 0
    total_anchors = 0

    for doc in html_documents:
        total_samples += 1
        if doc is None or not str(doc).strip():
            missing_or_empty += 1
            continue

        raw_str = str(doc)
        doc_len = len(raw_str)
        doc_lengths.append(doc_len)

        parser = SafeDOMTagCounter()
        try:
            parser.feed(raw_str)
            total_forms += parser.forms
            total_inputs += parser.inputs
            total_passwords += parser.password_inputs
            total_scripts += parser.scripts
            total_iframes += parser.iframes
            total_anchors += parser.anchors
            text_lengths.append(parser.text_char_count)

            if parser.text_char_count > 20:
                usable_text_count += 1
        except Exception:
            parsing_errors += 1

    valid_samples = total_samples - missing_or_empty

    return {
        "dataset_name": dataset_name,
        "total_checked": total_samples,
        "valid_html_records": valid_samples,
        "missing_or_empty_count": missing_or_empty,
        "missing_pct": round((missing_or_empty / total_samples) * 100, 2) if total_samples else 0.0,
        "usable_text_count": usable_text_count,
        "usable_text_pct": round((usable_text_count / valid_samples) * 100, 2) if valid_samples else 0.0,
        "parsing_errors": parsing_errors,
        "document_length_bytes": _calculate_summary_statistics(doc_lengths),
        "visible_text_length_chars": _calculate_summary_statistics(text_lengths),
        "dom_tag_totals": {
            "forms": total_forms,
            "inputs": total_inputs,
            "password_inputs": total_passwords,
            "scripts": total_scripts,
            "iframes": total_iframes,
            "anchors": total_anchors,
        },
        "dom_tags_per_sample": {
            "avg_forms": round(total_forms / valid_samples, 2) if valid_samples else 0.0,
            "avg_inputs": round(total_inputs / valid_samples, 2) if valid_samples else 0.0,
            "avg_password_inputs": round(total_passwords / valid_samples, 2) if valid_samples else 0.0,
            "avg_scripts": round(total_scripts / valid_samples, 2) if valid_samples else 0.0,
            "avg_iframes": round(total_iframes / valid_samples, 2) if valid_samples else 0.0,
            "avg_anchors": round(total_anchors / valid_samples, 2) if valid_samples else 0.0,
        }
    }
