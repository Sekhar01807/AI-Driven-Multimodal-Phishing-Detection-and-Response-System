"""Data ingestion, validation, splitting, and audit subpackage."""

from src.data.file_discovery import discover_dataset_files, compute_sha256
from src.data.schema_inspection import inspect_tabular_schema, infer_data_type
from src.data.label_audit import audit_class_labels
from src.data.url_audit import audit_urls
from src.data.html_audit import audit_html_collection, SafeDOMTagCounter
from src.data.image_audit import audit_image_metadata_list, parse_png_header
from src.data.cross_modality_audit import audit_cross_modality_combinations
from src.data.dataset_audit import run_full_dataset_audit

__all__ = [
    "discover_dataset_files",
    "compute_sha256",
    "inspect_tabular_schema",
    "infer_data_type",
    "audit_class_labels",
    "audit_urls",
    "audit_html_collection",
    "SafeDOMTagCounter",
    "audit_image_metadata_list",
    "parse_png_header",
    "audit_cross_modality_combinations",
    "run_full_dataset_audit",
]
