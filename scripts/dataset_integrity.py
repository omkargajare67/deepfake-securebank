#!/usr/bin/env python3
"""DeepFake SecureBank -- Dataset Integrity and Metadata Utilities.

Provides streaming SHA-256 calculation, metadata extraction, manifest schema validation,
exact duplicate detection, and missing file audits.
Memory-safe streaming avoids loading full file payloads into RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

CHUNK_SIZE = 65536  # 64 KB streaming buffer
MAX_DATASET_SIZE_BYTES = 10 * 1024 * 1024 * 1024  # Strict maximum of 10 GiB (10,737,418,240 bytes) per dataset

VALID_LABELS = {"genuine", "manipulated", "unknown"}
VALID_MODALITIES = {"video", "audio", "multimodal", "image", "other"}
VALID_SPLITS = {"train", "val", "test", None}


def calculate_sha256(filepath: str | Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute SHA-256 hash by streaming chunks to avoid memory exhaustion."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class SampleMetadata:
    sample_id: str
    dataset_id: str
    relative_path: str
    modality: str
    file_size_bytes: int
    sha256_hash: str
    label: str = "unknown"
    group_id: str = ""
    manipulation_type: Optional[str] = None
    split: Optional[str] = None
    duration_seconds: Optional[float] = None
    media_metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        """Validate sample metadata against standard constraints."""
        errors = []
        if not self.sample_id:
            errors.append("sample_id cannot be empty")
        if not self.dataset_id:
            errors.append("dataset_id cannot be empty")
        if not self.relative_path:
            errors.append("relative_path cannot be empty")
        if "\\" in self.relative_path:
            errors.append(f"relative_path must use forward slashes: {self.relative_path}")
        if self.label not in VALID_LABELS:
            errors.append(f"Invalid label '{self.label}'. Must be one of {sorted(VALID_LABELS)}")
        if self.modality not in VALID_MODALITIES:
            errors.append(f"Invalid modality '{self.modality}'. Must be one of {sorted(VALID_MODALITIES)}")
        if self.split not in VALID_SPLITS:
            errors.append(f"Invalid split '{self.split}'. Must be one of {sorted(str(s) for s in VALID_SPLITS)}")
        if self.file_size_bytes < 0:
            errors.append("file_size_bytes cannot be negative")
        if len(self.sha256_hash) != 64 or not all(c in "0123456789abcdefABCDEF" for c in self.sha256_hash):
            errors.append(f"Invalid SHA-256 checksum format: '{self.sha256_hash}'")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SampleMetadata:
        return cls(
            sample_id=str(data.get("sample_id", "")),
            dataset_id=str(data.get("dataset_id", "")),
            relative_path=str(data.get("relative_path", "")).replace("\\", "/"),
            modality=str(data.get("modality", "other")),
            file_size_bytes=int(data.get("file_size_bytes", 0)),
            sha256_hash=str(data.get("sha256_hash", "")).lower(),
            label=str(data.get("label", "unknown")).lower(),
            group_id=str(data.get("group_id", "")),
            manipulation_type=data.get("manipulation_type"),
            split=data.get("split"),
            duration_seconds=data.get("duration_seconds"),
            media_metadata=data.get("media_metadata", {}) or {},
        )


@dataclass
class IntegrityValidationReport:
    manifest_path: str
    total_samples: int = 0
    valid_samples: int = 0
    missing_files: List[str] = field(default_factory=list)
    size_mismatches: List[Dict[str, Any]] = field(default_factory=list)
    hash_mismatches: List[Dict[str, Any]] = field(default_factory=list)
    schema_errors: List[Dict[str, Any]] = field(default_factory=list)
    exact_duplicates: Dict[str, List[str]] = field(default_factory=dict)
    label_distribution: Dict[str, int] = field(default_factory=dict)
    group_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def is_fully_valid(self) -> bool:
        return (
            len(self.missing_files) == 0
            and len(self.size_mismatches) == 0
            and len(self.hash_mismatches) == 0
            and len(self.schema_errors) == 0
            and len(self.exact_duplicates) == 0
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DatasetIntegrityChecker:
    """Verifies file existence, SHA-256 integrity, schema conformity, and duplicates."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).resolve()

    def validate_manifest(
        self,
        manifest_path: str | Path,
        verify_hashes: bool = True,
    ) -> IntegrityValidationReport:
        path = Path(manifest_path).resolve()
        report = IntegrityValidationReport(manifest_path=str(path))

        if not path.is_file():
            report.schema_errors.append({"error": f"Manifest file does not exist: {path}"})
            return report

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            report.schema_errors.append({"error": f"Failed to parse manifest JSON: {e}"})
            return report

        samples_list = data if isinstance(data, list) else data.get("samples", [])
        if not isinstance(samples_list, list):
            report.schema_errors.append({"error": "Manifest must be a JSON list or contain a 'samples' list"})
            return report

        hash_to_paths: Dict[str, List[str]] = {}
        total_manifest_bytes = 0

        for item in samples_list:
            report.total_samples += 1
            sample = SampleMetadata.from_dict(item)

            # Schema validation
            errors = sample.validate()
            if errors:
                report.schema_errors.append({"sample_id": sample.sample_id, "errors": errors})
                continue

            total_manifest_bytes += sample.file_size_bytes
            if total_manifest_bytes > MAX_DATASET_SIZE_BYTES:
                report.schema_errors.append({
                    "sample_id": sample.sample_id,
                    "errors": [
                        f"Dataset exceeds strict maximum limit of 10 GiB: cumulative size {total_manifest_bytes} bytes exceeds {MAX_DATASET_SIZE_BYTES} bytes."
                    ],
                })
                continue

            # Path traversal defense: resolve path and ensure it remains inside root_dir
            full_path = (self.root_dir / sample.relative_path).resolve()
            try:
                full_path.relative_to(self.root_dir)
            except ValueError:
                report.schema_errors.append({
                    "sample_id": sample.sample_id,
                    "errors": [f"Path traversal detected: path escapes dataset root directory ({sample.relative_path})"],
                })
                continue

            # Check duplicates
            hash_to_paths.setdefault(sample.sha256_hash, []).append(sample.relative_path)

            # Track distribution
            report.label_distribution[sample.label] = report.label_distribution.get(sample.label, 0) + 1
            if sample.group_id:
                report.group_counts[sample.group_id] = report.group_counts.get(sample.group_id, 0) + 1

            # Check local file existence on disk
            full_path = self.root_dir / sample.relative_path
            if not full_path.is_file():
                report.missing_files.append(sample.relative_path)
                continue

            # Verify size
            actual_size = full_path.stat().st_size
            if actual_size != sample.file_size_bytes:
                report.size_mismatches.append(
                    {
                        "relative_path": sample.relative_path,
                        "expected_bytes": sample.file_size_bytes,
                        "actual_bytes": actual_size,
                    }
                )

            # Verify SHA-256 hash if requested
            if verify_hashes:
                actual_hash = calculate_sha256(full_path)
                if actual_hash.lower() != sample.sha256_hash.lower():
                    report.hash_mismatches.append(
                        {
                            "relative_path": sample.relative_path,
                            "expected_hash": sample.sha256_hash,
                            "actual_hash": actual_hash,
                        }
                    )

            report.valid_samples += 1

        # Record exact duplicates (identical hash appearing in multiple paths)
        for h, paths in hash_to_paths.items():
            if len(paths) > 1:
                report.exact_duplicates[h] = paths

        return report


def render_integrity_summary(report: IntegrityValidationReport) -> str:
    """Render human-readable integrity audit summary."""
    lines = [
        "=" * 70,
        "DEEPFAKE SECUREBANK -- DATASET INTEGRITY AUDIT",
        "=" * 70,
        f"Manifest Path     : {report.manifest_path}",
        f"Total Samples     : {report.total_samples}",
        f"Valid Samples     : {report.valid_samples}",
        f"Overall Status    : {'PASSED [OK]' if report.is_fully_valid else 'FAILED [ISSUES DETECTED]'}",
        "-" * 70,
        "LABEL DISTRIBUTION:",
    ]
    for lbl, count in sorted(report.label_distribution.items()):
        lines.append(f"  - {lbl.capitalize():<14}: {count:>6} samples")

    lines.append(f"Total Unique Groups: {len(report.group_counts)}")

    if report.schema_errors:
        lines.append("-" * 70)
        lines.append(f"SCHEMA ERRORS ({len(report.schema_errors)}):")
        for err in report.schema_errors[:5]:
            lines.append(f"  * {err}")

    if report.missing_files:
        lines.append("-" * 70)
        lines.append(f"MISSING ON DISK ({len(report.missing_files)}):")
        for mf in report.missing_files[:5]:
            lines.append(f"  * {mf}")
        if len(report.missing_files) > 5:
            lines.append(f"  ... and {len(report.missing_files) - 5} more")

    if report.size_mismatches:
        lines.append("-" * 70)
        lines.append(f"FILE SIZE MISMATCHES ({len(report.size_mismatches)}):")
        for sm in report.size_mismatches[:5]:
            lines.append(f"  * {sm}")

    if report.hash_mismatches:
        lines.append("-" * 70)
        lines.append(f"SHA-256 HASH MISMATCHES ({len(report.hash_mismatches)}):")
        for hm in report.hash_mismatches[:5]:
            lines.append(f"  * {hm}")

    if report.exact_duplicates:
        lines.append("-" * 70)
        lines.append(f"EXACT DUPLICATES DETECTED ({len(report.exact_duplicates)} hashes with multiple paths):")
        for h, paths in list(report.exact_duplicates.items())[:3]:
            lines.append(f"  * Hash: {h[:16]}... -> {paths}")

    lines.append("=" * 70)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Audit dataset manifests and file integrity.")
    parser.add_argument("manifest", help="Path to manifest JSON file to audit")
    parser.add_argument(
        "--root-dir",
        "-r",
        default=".",
        help="Project root directory relative to which paths are resolved (default: current directory)",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Skip re-computing SHA-256 hashes for faster existence checks",
    )
    parser.add_argument(
        "--json-out",
        "-o",
        default=None,
        help="Output path for JSON audit report",
    )

    args = parser.parse_args()
    checker = DatasetIntegrityChecker(root_dir=args.root_dir)
    report = checker.validate_manifest(args.manifest, verify_hashes=not args.skip_hashes)
    print(render_integrity_summary(report))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"Detailed JSON report written to: {args.json_out}")

    sys.exit(0 if report.is_fully_valid else 1)


if __name__ == "__main__":
    main()
