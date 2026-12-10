#!/usr/bin/env python3
"""DeepFake SecureBank -- Video Dataset Validator and Splitter CLI.

Scans, inspects, validates, manifests, and partitions video datasets.
- Probes media containers with FFprobe (codecs, resolutions, fps, durations).
- Rejects corrupt or invalid video files.
- Checks cumulative dataset size against 10 GiB limit.
- Generates standard SampleMetadata manifests.
- Generates group-aware, leakage-free train/val/test splits.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.common.dataset_integrity import MAX_DATASET_SIZE_BYTES
from ai.common.dataset_splitter import DatasetSplitter, SplitPlan
from ai.video.data.video_validator import VideoDatasetValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("securebank.cli.video_validator")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate video dataset and generate leakage-free manifests.")
    parser.add_argument("--dataset-id", required=True, help="Identifier for the dataset (e.g. dfdc_preview, ffpp_c23)")
    parser.add_argument("--dir", default=None, help="Directory to scan (defaults to datasets/raw/<dataset_id>)")
    parser.add_argument("--skip-probe", action="store_true", help="Skip FFprobe analysis (faster, but less thorough)")
    parser.add_argument("--split", action="store_true", help="Generate group-aware train/val/test partitions")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Ratio for train split (default: 0.70)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Ratio for validation split (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Ratio for test split (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for group allocation")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = Path(args.dir).resolve() if args.dir else (project_root / "datasets" / "raw" / args.dataset_id).resolve()

    validator = VideoDatasetValidator(
        dataset_id=args.dataset_id,
        dataset_dir=dataset_dir,
        max_dataset_size_bytes=MAX_DATASET_SIZE_BYTES,
    )

    logger.info("Starting validation for dataset '%s' in %s", args.dataset_id, dataset_dir)
    report, samples = validator.validate_dataset(probe_ffprobe=not args.skip_probe)

    manifest_path, report_path = validator.save_manifest_and_report(samples, report)

    logger.info("=" * 60)
    logger.info("VALIDATION SUMMARY: %s", "PASSED" if report.is_fully_valid else "ISSUES DETECTED")
    logger.info("Total Files Scanned : %d", report.total_files_scanned)
    logger.info("Valid Video Samples : %d", report.valid_videos_count)
    logger.info("Invalid Files       : %d", report.invalid_files_count)
    logger.info("Total Dataset Bytes : %d (%.2f MB)", report.total_dataset_bytes, report.total_dataset_bytes / (1024 * 1024))
    logger.info("Unique Groups       : %d", report.unique_groups_count)
    logger.info("10 GiB Compliant    : %s", report.is_size_compliant)
    logger.info("=" * 60)

    if not report.is_size_compliant:
        logger.error("Dataset exceeds strict 10 GiB ceiling!")
        return 2

    if args.split and samples:
        try:
            logger.info("Generating group-aware splits with seed %d...", args.seed)
            plan = SplitPlan(
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                random_seed=args.seed,
            )
            split_result = DatasetSplitter.split_by_group(samples, plan)

            # Validate splits for zero leakage
            all_split_samples = split_result.train_samples + split_result.val_samples + split_result.test_samples
            is_valid, leakage_errors = DatasetSplitter.validate_splits(all_split_samples)
            if not is_valid:
                logger.error("GROUP LEAKAGE DETECTED: %s", leakage_errors)
                return 3

            # Save split manifests
            manifest_dir = manifest_path.parent
            for split_name, split_samples in [
                ("train", split_result.train_samples),
                ("val", split_result.val_samples),
                ("test", split_result.test_samples),
            ]:
                out_file = manifest_dir / f"{split_name}.json"
                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump([s.to_dict() for s in split_samples], f, indent=2)
                logger.info("Saved %s split (%d samples) to %s", split_name, len(split_samples), out_file)

            logger.info("Leakage-free group-based split complete.")
        except Exception as exc:
            logger.error("Failed to generate splits: %s", exc)
            return 4

    return 0 if report.is_fully_valid else 1


if __name__ == "__main__":
    sys.exit(main())
