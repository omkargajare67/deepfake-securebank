#!/usr/bin/env python3
"""DeepFake SecureBank -- Safe Dataset Acquisition CLI.

Command-line tool to safely acquire datasets with:
- Strict 10 GiB cumulative dataset size limit enforcement.
- Streaming byte counting and quarantine staging (.part files).
- Multi-file cumulative size accounting.
- SHA-256 hash verification and atomic promotion.
- Safe archive extraction (Zip Slip, path traversal, symlink defense).
- Acquisition manifest generation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.video.data.constants import MAX_DATASET_SIZE_BYTES
from ai.video.data.dataset_acquisition import (
    DatasetAcquisitionManager,
    DownloadResource,
)
from ai.video.data.exceptions import (
    DatasetAcquisitionError,
    DatasetSizeLimitExceededError,
    DownloadIntegrityError,
    SecurityValidationError,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("securebank.cli.acquisition")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safely acquire and verify forensic video datasets.")
    parser.add_argument("--dataset-id", required=True, help="Unique identifier for the dataset (e.g. dfdc_preview, ffpp_c23)")
    parser.add_argument("--url", help="Direct URL for a single resource download")
    parser.add_argument("--dest", default=None, help="Relative destination filename within dataset raw directory")
    parser.add_argument("--expected-sha256", default=None, help="Expected SHA-256 hex checksum")
    parser.add_argument("--expected-size", type=int, default=None, help="Expected file size in bytes")
    parser.add_argument("--manifest", help="Path to JSON file containing a list of DownloadResource items")
    parser.add_argument("--target-dir", default=None, help="Target directory (defaults to datasets/raw/<dataset_id>)")
    parser.add_argument("--extract", action="store_true", help="Safely extract archive if the acquired resource is a zip/tar")
    parser.add_argument("--allow-http", action="store_true", help="Allow unencrypted HTTP for local test servers only")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent
    target_dir = Path(args.target_dir).resolve() if args.target_dir else (project_root / "datasets" / "raw" / args.dataset_id).resolve()

    manager = DatasetAcquisitionManager(
        dataset_id=args.dataset_id,
        target_dir=target_dir,
        max_dataset_size_bytes=MAX_DATASET_SIZE_BYTES,
        allow_insecure_http_for_testing=args.allow_http,
    )

    resources: List[DownloadResource] = []

    if args.url:
        dest_filename = args.dest or Path(args.url.split("?")[0]).name
        resources.append(
            DownloadResource(
                url=args.url,
                relative_dest_path=dest_filename,
                expected_sha256=args.expected_sha256,
                expected_size_bytes=args.expected_size,
                extract_if_archive=args.extract,
            )
        )
    elif args.manifest:
        manifest_file = Path(args.manifest).resolve()
        if not manifest_file.is_file():
            logger.error("Manifest file not found: %s", manifest_file)
            return 1
        with open(manifest_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else data.get("resources", [])
        for item in items:
            resources.append(
                DownloadResource(
                    url=item["url"],
                    relative_dest_path=item["relative_dest_path"],
                    expected_sha256=item.get("expected_sha256"),
                    expected_size_bytes=item.get("expected_size_bytes"),
                    extract_if_archive=item.get("extract_if_archive", args.extract),
                )
            )
    else:
        logger.error("Either --url or --manifest must be provided.")
        return 1

    try:
        logger.info("Beginning acquisition for dataset '%s' into %s", args.dataset_id, target_dir)
        manifest = manager.acquire_dataset(resources)
        logger.info(
            "Acquisition completed successfully: %d files acquired (%d bytes total).",
            manifest.total_files,
            manifest.total_downloaded_bytes,
        )
        return 0
    except DatasetSizeLimitExceededError as exc:
        logger.error("CRITICAL SIZE LIMIT VIOLATION: %s", exc)
        return 2
    except SecurityValidationError as exc:
        logger.error("SECURITY VALIDATION REJECTION: %s", exc)
        return 3
    except DownloadIntegrityError as exc:
        logger.error("INTEGRITY / CHECKSUM MISMATCH: %s", exc)
        return 4
    except DatasetAcquisitionError as exc:
        logger.error("ACQUISITION OPERATIONAL FAILURE: %s", exc)
        return 5


if __name__ == "__main__":
    sys.exit(main())
