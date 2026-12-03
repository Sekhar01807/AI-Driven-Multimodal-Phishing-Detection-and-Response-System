#!/usr/bin/env python3
"""Command-line entry point to execute Phase 1 Dataset Audit.

Discovers dataset files, computes reproducible SHA-256 checksums,
audits schemas, URLs, HTML structures, and images, and outputs
both machine-readable JSON and Markdown reports with figures.
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_audit import run_full_dataset_audit


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1: Complete Dataset Audit for Multimodal Phishing Detection"
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Path to raw data directory (default: data/raw)"
    )
    parser.add_argument(
        "--workspace-root",
        type=str,
        default=".",
        help="Path to workspace root directory (default: .)"
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default="reports",
        help="Path to output reports directory (default: reports)"
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="reports/figures",
        help="Path to output figures directory (default: reports/figures)"
    )

    args = parser.parse_args()

    print("=" * 80)
    print("PHASE 1: COMPLETE DATASET AUDIT")
    print("AI-Driven Multimodal Phishing Detection and Response System")
    print("=" * 80)
    print(f"Raw Directory      : {args.raw_dir}")
    print(f"Workspace Root     : {args.workspace_root}")
    print(f"Reports Output Dir : {args.reports_dir}")
    print(f"Figures Output Dir : {args.figures_dir}")
    print("-" * 80)

    try:
        results = run_full_dataset_audit(
            raw_data_dir=args.raw_dir,
            workspace_root=args.workspace_root,
            reports_dir=args.reports_dir,
            figures_dir=args.figures_dir
        )

        print("\n[✓] Audit Completed Successfully.")
        print(f"  • Discovered Files/Archives : {len(results['discovered_files'])}")
        print(f"  • Datasets Audited          : {len(results['datasets'])}")
        for dname, dinfo in results["datasets"].items():
            print(f"    - {dname}: {dinfo.get('archive_path')} (SHA-256: {dinfo.get('sha256', '')[:12]}...)")
        
        print("\n[✓] Generated Output Artifacts:")
        print(f"  • Markdown Report : {Path(args.reports_dir) / 'dataset_audit.md'}")
        print(f"  • JSON Report     : {Path(args.reports_dir) / 'dataset_audit.json'}")
        print(f"  • Generated Plots : {args.figures_dir}")
        print("=" * 80)
        return 0

    except Exception as e:
        print(f"\n[!] Audit Failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
