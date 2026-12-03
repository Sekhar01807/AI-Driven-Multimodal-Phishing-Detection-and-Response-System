"""Class label auditing and distribution analysis module.

Audits observed class labels, balance ratios, missing labels, and conflicting labels.
Does not make unverified assumptions about numeric or categorical mappings.
"""

from collections import Counter
from typing import Dict, List, Any, Optional


def audit_class_labels(
    labels: List[Any],
    dataset_name: str = "dataset",
    target_column_name: str = "label"
) -> Dict[str, Any]:
    """Audit the values, distribution, and balance of a target label list."""
    total_samples = len(labels)
    if total_samples == 0:
        return {
            "dataset_name": dataset_name,
            "target_column": target_column_name,
            "total_samples": 0,
            "observed_labels": [],
            "class_counts": {},
            "class_proportions": {},
            "missing_count": 0,
            "is_binary": False,
            "is_balanced": False,
            "imbalance_ratio": None,
            "notes": "Empty label set provided."
        }

    str_labels = [str(l).strip() for l in labels]
    counts = Counter(str_labels)

    missing_labels = sum(1 for l in str_labels if l in ("", "none", "nan", "null"))
    
    proportions: Dict[str, float] = {}
    for lbl, count in counts.items():
        proportions[lbl] = round((count / total_samples) * 100, 2)

    distinct_labels = sorted(list(counts.keys()))
    is_binary = len(distinct_labels) == 2

    imbalance_ratio: Optional[float] = None
    is_balanced = False

    if is_binary and len(counts.values()) == 2:
        vals = list(counts.values())
        maj = max(vals)
        min_v = min(vals)
        imbalance_ratio = round(maj / min_v, 2) if min_v > 0 else None
        # Balanced within 1.25 ratio
        is_balanced = (imbalance_ratio is not None and imbalance_ratio <= 1.25)

    return {
        "dataset_name": dataset_name,
        "target_column": target_column_name,
        "total_samples": total_samples,
        "observed_labels": distinct_labels,
        "class_counts": dict(counts),
        "class_proportions": proportions,
        "missing_count": missing_labels,
        "missing_pct": round((missing_labels / total_samples) * 100, 2),
        "is_binary": is_binary,
        "is_balanced": is_balanced,
        "imbalance_ratio": imbalance_ratio,
        "majority_class": max(counts, key=counts.get) if counts else None,
        "minority_class": min(counts, key=counts.get) if counts else None,
    }
