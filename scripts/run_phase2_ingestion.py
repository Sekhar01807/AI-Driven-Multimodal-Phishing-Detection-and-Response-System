"""
scripts/run_phase2_ingestion.py
--------------------------------
Phase 2 orchestration script: data ingestion, schema validation, and
leakage-safe splitting for all available datasets.

Usage
-----
    # From project root (with venv activated):
    python scripts/run_phase2_ingestion.py

    # With custom data directory:
    python scripts/run_phase2_ingestion.py --data-dir path/to/zips

    # Dry-run (validate only, don't write splits):
    python scripts/run_phase2_ingestion.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import load_d1, load_mmllm_manifest
from src.data.validator import validate, ValidationError
from src.data.splitter import split_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase2")


def find_zip(data_dir: Path, patterns: list[str]) -> Path | None:
    """Return the first zip that matches any of the glob patterns."""
    for pat in patterns:
        matches = list(data_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def run(data_dir: Path, dry_run: bool = False, seed: int = 42) -> None:
    logger.info("=" * 60)
    logger.info("Phase 2 — Data Ingestion & Leakage-Safe Splitting")
    logger.info("Data dir  : %s", data_dir)
    logger.info("Dry run   : %s", dry_run)
    logger.info("Seed      : %d", seed)
    logger.info("=" * 60)

    results = {}

    # ------------------------------------------------------------------
    # D1 Dataset
    # ------------------------------------------------------------------
    d1_zip = find_zip(data_dir, ["Dataset(D1).zip", "Dataset_D1*.zip", "*D1*.zip"])
    if d1_zip:
        logger.info("\n[D1] Loading %s …", d1_zip.name)
        try:
            df_d1 = load_d1(d1_zip)
            report = validate(df_d1, dataset_name="d1", raise_on_error=True)
            print(report.summary())

            if not dry_run:
                manifests = split_dataset(
                    df_d1,
                    dataset_name="d1",
                    seed=seed,
                    output_root=PROJECT_ROOT / "data" / "splits",
                )
                results["d1"] = {
                    "status": "success",
                    "rows": len(df_d1),
                    "splits": {k: v.n_samples for k, v in manifests.items()},
                }
            else:
                results["d1"] = {"status": "dry-run", "rows": len(df_d1)}

        except ValidationError as e:
            logger.error("[D1] Validation error: %s", e)
            results["d1"] = {"status": "validation_error", "error": str(e)}
        except Exception as e:
            logger.error("[D1] Unexpected error: %s", e)
            results["d1"] = {"status": "error", "error": str(e)}
    else:
        logger.warning("[D1] ZIP not found in %s — skipping", data_dir)
        results["d1"] = {"status": "not_found"}

    # ------------------------------------------------------------------
    # MMLLM Dataset
    # ------------------------------------------------------------------
    mmllm_zip = find_zip(
        data_dir,
        ["Multimodal_LLM_Phishing_Detection-main.zip", "Multimodal*.zip", "*MMLLM*.zip"],
    )
    if mmllm_zip:
        logger.info("\n[MMLLM] Loading %s …", mmllm_zip.name)
        try:
            df_mm = load_mmllm_manifest(mmllm_zip)
            report = validate(df_mm, dataset_name="mmllm", raise_on_error=False)
            print(report.summary())

            if not dry_run and "label" in df_mm.columns:
                manifests = split_dataset(
                    df_mm,
                    dataset_name="mmllm",
                    seed=seed,
                    output_root=PROJECT_ROOT / "data" / "splits",
                )
                results["mmllm"] = {
                    "status": "success",
                    "rows": len(df_mm),
                    "splits": {k: v.n_samples for k, v in manifests.items()},
                }
            elif not dry_run:
                logger.warning(
                    "[MMLLM] No 'label' column found — manifest saved but no splits created"
                )
                out = PROJECT_ROOT / "data" / "splits" / "mmllm"
                out.mkdir(parents=True, exist_ok=True)
                df_mm.to_csv(out / "manifest.csv", index=False)
                results["mmllm"] = {"status": "no_label", "rows": len(df_mm)}
            else:
                results["mmllm"] = {"status": "dry-run", "rows": len(df_mm)}

        except Exception as e:
            logger.error("[MMLLM] Error: %s", e)
            results["mmllm"] = {"status": "error", "error": str(e)}
    else:
        logger.warning("[MMLLM] ZIP not found in %s — skipping", data_dir)
        results["mmllm"] = {"status": "not_found"}

    # ------------------------------------------------------------------
    # Phish360 — encrypted, just report status
    # ------------------------------------------------------------------
    p360_zip = find_zip(data_dir, ["phish360.zip", "phish360*.zip"])
    if p360_zip:
        logger.info(
            "\n[Phish360] Found %s — AES-99 encrypted. "
            "Manual extraction required before ingestion.",
            p360_zip.name,
        )
        results["phish360"] = {"status": "encrypted_skipped"}
    else:
        results["phish360"] = {"status": "not_found"}

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    logger.info("\n%s", "=" * 60)
    logger.info("Phase 2 Summary")
    logger.info("=" * 60)
    for ds, info in results.items():
        logger.info("  %-12s  %s", ds.upper(), info)

    any_success = any(v.get("status") == "success" for v in results.values())
    if not any_success and not dry_run:
        logger.warning(
            "No datasets were successfully split. "
            "Ensure ZIP files are present in: %s",
            data_dir,
        )
    else:
        logger.info("Phase 2 complete. Splits saved to data/splits/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Data ingestion & splitting")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing dataset ZIP files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and validate only; do not write splits",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run(data_dir=args.data_dir, dry_run=args.dry_run, seed=args.seed)


if __name__ == "__main__":
    main()
