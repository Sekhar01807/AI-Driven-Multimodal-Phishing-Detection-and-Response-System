"""Tabular schema inspection and data integrity analysis module.

Audits columns, data types, missing values, candidate identifiers, candidate targets,
and detects data-level anomalies such as duplicate URLs and conflicting labels.
"""

from collections import Counter
from typing import Dict, List, Any, Optional, Tuple, Iterable


def infer_data_type(values: List[str]) -> str:
    """Infer the general data type of a list of string values."""
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "empty"

    is_int = True
    is_float = True
    is_bool = True

    bool_literals = {"true", "false", "0", "1", "+1", "-1", "yes", "no"}

    for v in non_empty:
        # Check int
        if is_int:
            try:
                int(v)
            except ValueError:
                is_int = False

        # Check float
        if is_float:
            try:
                float(v)
            except ValueError:
                is_float = False

        # Check bool-like
        if is_bool and v.lower() not in bool_literals:
            is_bool = False

    if is_int:
        return "integer"
    if is_float:
        return "float"
    if is_bool:
        return "boolean_categorical"

    unique_ratio = len(set(non_empty)) / len(non_empty)
    if unique_ratio < 0.05 and len(set(non_empty)) <= 20:
        return "categorical"

    return "string"


def inspect_tabular_schema(
    rows: Iterable[List[str]],
    header: List[str],
    dataset_name: str = "dataset"
) -> Dict[str, Any]:
    """Inspect schema, statistics, and consistency for a tabular dataset."""
    total_records = 0
    column_values: Dict[str, List[str]] = {col: [] for col in header}
    malformed_rows = 0

    for row in rows:
        if len(row) != len(header):
            malformed_rows += 1
            continue
        total_records += 1
        for col_name, val in zip(header, row):
            column_values[col_name].append(val)

    columns_audit: Dict[str, Any] = {}
    candidate_identifiers: List[str] = []
    candidate_targets: List[str] = []

    for col in header:
        vals = column_values[col]
        total_vals = len(vals)
        missing_count = sum(1 for v in vals if v is None)
        empty_str_count = sum(1 for v in vals if v is not None and v.strip() == "")
        total_missing = missing_count + empty_str_count
        missing_pct = round((total_missing / total_vals) * 100, 2) if total_vals else 0.0

        distinct_vals = set(vals)
        num_distinct = len(distinct_vals)
        inferred_type = infer_data_type(vals)

        is_constant = num_distinct <= 1

        # Check if identifier candidate
        if num_distinct == total_records and total_records > 0 and total_missing == 0:
            candidate_identifiers.append(col)

        # Check if target candidate (binary/categorical with label-like semantics)
        col_lower = col.lower()
        if (
            num_distinct in (2, 3)
            and total_records >= 2
            and any(t in col_lower for t in ["typ", "label", "class", "status", "target", "phish"])
        ):
            candidate_targets.append(col)

        columns_audit[col] = {
            "name": col,
            "inferred_type": inferred_type,
            "total_count": total_vals,
            "missing_count": missing_count,
            "empty_string_count": empty_str_count,
            "missing_total": total_missing,
            "missing_pct": missing_pct,
            "distinct_count": num_distinct,
            "is_constant": is_constant,
            "sample_distinct_values": sorted(list(distinct_vals))[:10] if num_distinct <= 20 else list(distinct_vals)[:5],
        }

    # URL and duplicate analysis
    url_col: Optional[str] = None
    for col in header:
        if "url" in col.lower():
            url_col = col
            break

    duplicate_urls_count = 0
    conflicting_labels_count = 0
    conflicting_samples: List[Dict[str, Any]] = []

    if url_col and total_records > 0:
        url_vals = column_values[url_col]
        unique_urls = set(url_vals)
        duplicate_urls_count = total_records - len(unique_urls)

        # Check conflicting labels if a target candidate exists
        target_col = candidate_targets[0] if candidate_targets else None
        if target_col:
            url_to_labels: Dict[str, set] = {}
            for u, l in zip(url_vals, column_values[target_col]):
                url_to_labels.setdefault(u, set()).add(l)
            
            for u, lbl_set in url_to_labels.items():
                if len(lbl_set) > 1:
                    conflicting_labels_count += 1
                    if len(conflicting_samples) < 5:
                        conflicting_samples.append({
                            "url": u,
                            "conflicting_labels": list(lbl_set)
                        })

    return {
        "dataset_name": dataset_name,
        "total_records": total_records,
        "total_columns": len(header),
        "columns": header,
        "malformed_rows": malformed_rows,
        "columns_audit": columns_audit,
        "candidate_identifiers": candidate_identifiers,
        "candidate_targets": candidate_targets,
        "duplicate_urls_count": duplicate_urls_count,
        "conflicting_labels_count": conflicting_labels_count,
        "conflicting_samples_preview": conflicting_samples,
    }
