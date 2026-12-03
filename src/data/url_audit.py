"""URL availability and quality descriptive audit module.

Computes structural and lexical distributions across URL samples without relying
on external third-party network services or treating heuristics as ground-truth labels.
"""

import math
import re
from typing import Dict, List, Any, Optional
from urllib.parse import urlparse


def _calculate_summary_statistics(values: List[float]) -> Dict[str, Any]:
    """Calculate descriptive statistics (min, max, mean, median, std) for a list of numbers."""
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


def audit_urls(
    url_list: List[str],
    dataset_name: str = "dataset"
) -> Dict[str, Any]:
    """Perform comprehensive descriptive audit on a collection of URL strings."""
    total_records = len(url_list)
    if total_records == 0:
        return {
            "dataset_name": dataset_name,
            "total_urls": 0,
            "unique_urls": 0,
            "missing_count": 0,
            "malformed_count": 0,
            "notes": "No URLs provided for audit."
        }

    missing_or_empty = 0
    malformed_count = 0
    clean_urls: List[str] = []

    for u in url_list:
        if u is None or not str(u).strip():
            missing_or_empty += 1
        else:
            clean_urls.append(str(u).strip())

    unique_urls = set(clean_urls)
    total_clean = len(clean_urls)

    # Descriptive feature lists
    url_lengths: List[float] = []
    host_lengths: List[float] = []
    path_lengths: List[float] = []
    query_lengths: List[float] = []
    dot_counts: List[float] = []
    hyphen_counts: List[float] = []
    digit_counts: List[float] = []
    subdomain_counts: List[float] = []

    https_indicator_count = 0
    ip_address_host_count = 0
    punycode_count = 0
    at_symbol_count = 0
    double_slash_count = 0

    ipv4_pattern = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?$")

    for u in clean_urls:
        url_lengths.append(len(u))
        dot_counts.append(u.count("."))
        hyphen_counts.append(u.count("-"))
        digit_counts.append(sum(1 for c in u if c.isdigit()))

        if "@" in u:
            at_symbol_count += 1
        if "//" in u.split("://")[-1]:
            double_slash_count += 1
        if "xn--" in u.lower():
            punycode_count += 1

        if u.lower().startswith("https://"):
            https_indicator_count += 1

        # Safe parsing with fallback scheme
        parse_target = u if "://" in u else f"http://{u}"
        try:
            parsed = urlparse(parse_target)
            host = parsed.netloc or parsed.path.split("/")[0]
            path = parsed.path
            query = parsed.query

            host_lengths.append(len(host))
            path_lengths.append(len(path))
            query_lengths.append(len(query))

            if ipv4_pattern.match(host):
                ip_address_host_count += 1

            # Subdomain estimation
            parts = host.split(":")[0].split(".")
            if len(parts) > 2:
                subdomain_counts.append(len(parts) - 2)
            else:
                subdomain_counts.append(0)

        except Exception:
            malformed_count += 1
            host_lengths.append(0)
            path_lengths.append(0)
            query_lengths.append(0)
            subdomain_counts.append(0)

    return {
        "dataset_name": dataset_name,
        "total_urls": total_records,
        "valid_urls": total_clean,
        "unique_urls": len(unique_urls),
        "uniqueness_ratio": round(len(unique_urls) / total_clean, 4) if total_clean else 0.0,
        "duplicate_count": total_clean - len(unique_urls),
        "missing_or_empty_count": missing_or_empty,
        "malformed_count": malformed_count,
        "https_indicator_count": https_indicator_count,
        "https_percentage": round((https_indicator_count / total_clean) * 100, 2) if total_clean else 0.0,
        "ip_address_host_count": ip_address_host_count,
        "punycode_count": punycode_count,
        "at_symbol_count": at_symbol_count,
        "double_slash_redirect_count": double_slash_count,
        "url_length_stats": _calculate_summary_statistics(url_lengths),
        "hostname_length_stats": _calculate_summary_statistics(host_lengths),
        "path_length_stats": _calculate_summary_statistics(path_lengths),
        "query_length_stats": _calculate_summary_statistics(query_lengths),
        "dot_count_stats": _calculate_summary_statistics(dot_counts),
        "hyphen_count_stats": _calculate_summary_statistics(hyphen_counts),
        "digit_count_stats": _calculate_summary_statistics(digit_counts),
        "subdomain_depth_stats": _calculate_summary_statistics(subdomain_counts),
    }
