"""Unit tests for Phase 1 dataset audit and validation routines.

Uses isolated, synthetic in-memory/temporary fixtures to test:
- Dataset file discovery
- Unsupported file handling
- Empty dataset handling
- Missing columns
- Missing labels
- Duplicate URLs
- Conflicting labels
- Missing HTML
- Missing image references
- Malformed URLs
- Reproducible checksum generation
- Raw-file immutability checks
"""

import os
import tempfile
from pathlib import Path
import unittest

from src.data.file_discovery import discover_dataset_files, compute_sha256
from src.data.schema_inspection import inspect_tabular_schema, infer_data_type
from src.data.label_audit import audit_class_labels
from src.data.url_audit import audit_urls
from src.data.html_audit import audit_html_collection, SafeDOMTagCounter
from src.data.image_audit import audit_image_metadata_list, parse_png_header
from src.data.cross_modality_audit import audit_cross_modality_combinations


class TestDatasetAudit(unittest.TestCase):
    """Test suite verifying all dataset auditing and validation routines."""

    def test_reproducible_checksum_generation(self):
        """Verify that SHA-256 calculation is reproducible across identical content."""
        with tempfile.NamedTemporaryFile("wb", delete=False) as f:
            f.write(b"Test content for SHA-256 reproducibility check")
            temp_path = Path(f.name)

        try:
            checksum1 = compute_sha256(temp_path)
            checksum2 = compute_sha256(temp_path)
            self.assertEqual(checksum1, checksum2)
            self.assertEqual(len(checksum1), 64)
        finally:
            if temp_path.exists():
                os.unlink(temp_path)

    def test_dataset_file_discovery_and_unsupported_files(self):
        """Verify discovery detects valid tabular files and categorizes unsupported formats."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            # Create a supported CSV
            (tmp_path / "valid.csv").write_text("id,url,label\n1,http://a.com,1", encoding="utf-8")
            # Create an unsupported executable/binary file
            (tmp_path / "unsupported.exe").write_bytes(b"MZnonsense")

            res = discover_dataset_files(raw_data_dir=tmp_dir, workspace_root=tmp_dir)
            self.assertEqual(len(res["discovered_loose_files"]), 1)
            self.assertEqual(res["discovered_loose_files"][0]["filename"], "valid.csv")
            self.assertEqual(len(res["unsupported_files"]), 1)
            self.assertEqual(res["unsupported_files"][0]["filename"], "unsupported.exe")

    def test_empty_dataset_handling(self):
        """Verify schema and label auditors gracefully handle empty inputs without crashing."""
        schema_res = inspect_tabular_schema([], header=["id", "url", "label"])
        self.assertEqual(schema_res["total_records"], 0)
        self.assertEqual(schema_res["duplicate_urls_count"], 0)

        label_res = audit_class_labels([])
        self.assertEqual(label_res["total_samples"], 0)
        self.assertEqual(label_res["observed_labels"], [])

        url_res = audit_urls([])
        self.assertEqual(url_res["total_urls"], 0)

    def test_missing_columns_and_malformed_rows(self):
        """Verify schema inspection detects malformed rows with missing columns."""
        header = ["id", "url", "typ"]
        rows = [
            ["1", "http://example.com", "+1"],
            ["2", "http://test.com"],  # missing 3rd column
            ["3", "http://sample.com", "-1", "unexpected_extra"],  # extra column
        ]
        res = inspect_tabular_schema(rows, header)
        self.assertEqual(res["total_records"], 1)
        self.assertEqual(res["malformed_rows"], 2)

    def test_missing_labels_and_ambiguity(self):
        """Verify label audit detects missing or empty label strings."""
        labels = ["+1", "", "-1", "   ", "+1", "none"]
        res = audit_class_labels(labels)
        self.assertEqual(res["missing_count"], 3)
        self.assertIn("+1", res["observed_labels"])
        self.assertIn("-1", res["observed_labels"])

    def test_duplicate_urls_and_conflicting_labels(self):
        """Verify schema inspection flags duplicate URLs with conflicting labels."""
        header = ["id", "url", "typ"]
        rows = [
            ["1", "http://duplicate.com", "+1"],
            ["2", "http://duplicate.com", "-1"],
            ["3", "http://unique.com", "+1"],
        ]
        res = inspect_tabular_schema(rows, header)
        self.assertEqual(res["duplicate_urls_count"], 1)
        self.assertEqual(res["conflicting_labels_count"], 1)
        self.assertEqual(res["conflicting_samples_preview"][0]["url"], "http://duplicate.com")

    def test_missing_html_and_text_availability(self):
        """Verify HTML auditor identifies empty HTML and extractable visible text."""
        docs = [
            "<html><body><h1>Login Here</h1><p>Enter password</p></body></html>",
            "",
            "   ",
            "<div>Short</div>",
        ]
        res = audit_html_collection(docs)
        self.assertEqual(res["total_checked"], 4)
        self.assertEqual(res["missing_or_empty_count"], 2)
        self.assertEqual(res["valid_html_records"], 2)
        self.assertEqual(res["usable_text_count"], 1)  # Only doc 1 has > 20 characters

    def test_missing_image_references_and_png_parser(self):
        """Verify image metadata auditor correctly identifies valid and missing images."""
        valid_png_header = (
            b"\x89PNG\r\n\x1a\n"
            + b"\x00\x00\x00\rIHDR"
            + b"\x00\x00\x05\x00\x00\x00\x02\xd0\x08\x02\x00\x00\x00"  # 1280x720, 8-bit RGB
        )
        parsed = parse_png_header(valid_png_header)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["width"], 1280)
        self.assertEqual(parsed["height"], 720)
        self.assertEqual(parsed["color_mode"], "RGB (3-channel)")

        records = [
            {"class": "phishing", "has_image": True, "image_info": parsed},
            {"class": "phishing", "has_image": False, "image_info": None},
        ]
        audit_res = audit_image_metadata_list(records)
        self.assertEqual(audit_res["total_references"], 2)
        self.assertEqual(audit_res["available_images"], 1)
        self.assertEqual(audit_res["missing_or_unreadable"], 1)

    def test_malformed_urls_and_indicators(self):
        """Verify URL auditor handles malformed syntax and extracts structural indicators."""
        urls = [
            "https://login.paypal.com/auth",
            "http://192.168.1.1/admin",
            "http://xn--fsqu00a.example.com",
            "malformed::url%%broken",
        ]
        res = audit_urls(urls)
        self.assertEqual(res["total_urls"], 4)
        self.assertEqual(res["https_indicator_count"], 1)
        self.assertEqual(res["ip_address_host_count"], 1)
        self.assertEqual(res["punycode_count"], 1)

    def test_raw_file_immutability(self):
        """Verify that running audit functions does not modify source files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            source_file = tmp_path / "immutable_source.csv"
            source_file.write_bytes(b"IMMUTABLE_SOURCE_DATA_123456")

            initial_hash = compute_sha256(source_file)
            initial_mtime = source_file.stat().st_mtime_ns

            # Run discovery on the directory
            discover_dataset_files(raw_data_dir=tmp_dir, workspace_root=tmp_dir)

            post_hash = compute_sha256(source_file)
            post_mtime = source_file.stat().st_mtime_ns

            self.assertEqual(initial_hash, post_hash)
            self.assertEqual(initial_mtime, post_mtime)


if __name__ == "__main__":
    unittest.main()
