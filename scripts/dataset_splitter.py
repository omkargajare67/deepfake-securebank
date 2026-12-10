#!/usr/bin/env python3
"""DeepFake SecureBank -- Leakage-Resistant Dataset Splitting Utility.

Partitions dataset samples into Train, Validation, and Test splits strictly by group
(identity, speaker, or source video). Guarantees zero group overlap across splits.
Supports audit validation of existing official splits and reproducible pseudo-random allocation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from ai.common.dataset_integrity import SampleMetadata
except ImportError:
    from dataset_integrity import SampleMetadata


@dataclass
class SplitPlan:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    group_field: str = "group_id"

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"Split ratios must sum to 1.0 (got {total:.4f})")
        if self.train_ratio <= 0 or self.val_ratio < 0 or self.test_ratio < 0:
            raise ValueError("Split ratios must be non-negative, and train_ratio must be > 0")


@dataclass
class SplitResult:
    train_samples: List[SampleMetadata]
    val_samples: List[SampleMetadata]
    test_samples: List[SampleMetadata]
    group_assignments: Dict[str, str]  # group_id -> "train" | "val" | "test"
    seed: int
    method: str
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "method": self.method,
            "stats": self.stats,
            "group_assignments": self.group_assignments,
            "train_count": len(self.train_samples),
            "val_count": len(self.val_samples),
            "test_count": len(self.test_samples),
        }


class LeakageError(Exception):
    """Raised when group or sample leakage is detected across splits."""
    pass


class DatasetSplitter:
    """Provides group-aware, leakage-resistant dataset partitioning."""

    @staticmethod
    def validate_splits(samples: List[SampleMetadata]) -> Tuple[bool, List[str]]:
        """Verify that existing split assignments have zero group or path overlap."""
        split_paths: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        split_groups: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        errors: List[str] = []

        unassigned_count = 0
        missing_group_count = 0

        for s in samples:
            if not s.split:
                unassigned_count += 1
                continue
            if s.split not in split_paths:
                errors.append(f"Sample '{s.sample_id}' has unrecognized split '{s.split}'")
                continue

            # Path check
            if s.relative_path in split_paths[s.split]:
                errors.append(f"Duplicate relative_path within {s.split}: {s.relative_path}")
            split_paths[s.split].add(s.relative_path)

            # Group check
            if not s.group_id:
                missing_group_count += 1
            else:
                split_groups[s.split].add(s.group_id)

        # Cross-partition path collision check
        train_val_path_overlap = split_paths["train"] & split_paths["val"]
        train_test_path_overlap = split_paths["train"] & split_paths["test"]
        val_test_path_overlap = split_paths["val"] & split_paths["test"]

        if train_val_path_overlap:
            errors.append(f"Path overlap between train and val ({len(train_val_path_overlap)} files)")
        if train_test_path_overlap:
            errors.append(f"Path overlap between train and test ({len(train_test_path_overlap)} files)")
        if val_test_path_overlap:
            errors.append(f"Path overlap between val and test ({len(val_test_path_overlap)} files)")

        # Cross-partition group collision check (LEAKAGE)
        train_val_group_overlap = split_groups["train"] & split_groups["val"]
        train_test_group_overlap = split_groups["train"] & split_groups["test"]
        val_test_group_overlap = split_groups["val"] & split_groups["test"]

        if train_val_group_overlap:
            errors.append(
                f"CRITICAL GROUP LEAKAGE: {len(train_val_group_overlap)} groups exist in BOTH train and val! "
                f"Examples: {list(train_val_group_overlap)[:3]}"
            )
        if train_test_group_overlap:
            errors.append(
                f"CRITICAL GROUP LEAKAGE: {len(train_test_group_overlap)} groups exist in BOTH train and test! "
                f"Examples: {list(train_test_group_overlap)[:3]}"
            )
        if val_test_group_overlap:
            errors.append(
                f"CRITICAL GROUP LEAKAGE: {len(val_test_group_overlap)} groups exist in BOTH val and test! "
                f"Examples: {list(val_test_group_overlap)[:3]}"
            )

        if missing_group_count > 0:
            errors.append(f"Warning: {missing_group_count} samples are missing group_id; leakage cannot be verified for them")

        is_valid = len(errors) == 0
        return is_valid, errors

    @classmethod
    def split_by_group(cls, samples: List[SampleMetadata], plan: SplitPlan) -> SplitResult:
        """Partition samples into train/val/test strictly by group."""
        plan.validate()

        if not samples:
            raise ValueError("Cannot split an empty sample list.")

        # Check for missing groups
        missing_groups = [s.sample_id for s in samples if not s.group_id]
        if missing_groups:
            raise ValueError(
                f"Cannot perform leakage-resistant group split: {len(missing_groups)} samples are missing '{plan.group_field}'. "
                f"Examples: {missing_groups[:5]}. Group identifiers are mandatory to prevent identity contamination."
            )

        # Cluster samples by group
        group_to_samples: Dict[str, List[SampleMetadata]] = {}
        for s in samples:
            group_to_samples.setdefault(s.group_id, []).append(s)

        unique_groups = list(group_to_samples.keys())
        rng = random.Random(plan.random_seed)
        rng.shuffle(unique_groups)

        total_groups = len(unique_groups)
        num_train = max(1, int(round(total_groups * plan.train_ratio)))
        num_val = int(round(total_groups * plan.val_ratio))
        if num_train + num_val > total_groups:
            num_val = total_groups - num_train
        num_test = total_groups - (num_train + num_val)

        train_groups = set(unique_groups[:num_train])
        val_groups = set(unique_groups[num_train : num_train + num_val])
        test_groups = set(unique_groups[num_train + num_val :])

        # Defensive assertions
        assert train_groups.isdisjoint(val_groups), "Internal error: train and val groups overlap!"
        assert train_groups.isdisjoint(test_groups), "Internal error: train and test groups overlap!"
        assert val_groups.isdisjoint(test_groups), "Internal error: val and test groups overlap!"

        train_samples: List[SampleMetadata] = []
        val_samples: List[SampleMetadata] = []
        test_samples: List[SampleMetadata] = []
        group_assignments: Dict[str, str] = {}

        for g in train_groups:
            group_assignments[g] = "train"
            for s in group_to_samples[g]:
                s.split = "train"
                train_samples.append(s)

        for g in val_groups:
            group_assignments[g] = "val"
            for s in group_to_samples[g]:
                s.split = "val"
                val_samples.append(s)

        for g in test_groups:
            group_assignments[g] = "test"
            for s in group_to_samples[g]:
                s.split = "test"
                test_samples.append(s)

        # Run independent verification
        all_split_samples = train_samples + val_samples + test_samples
        is_valid, leakage_errors = cls.validate_splits(all_split_samples)
        if not is_valid:
            raise LeakageError(f"Split generated violates leakage criteria: {leakage_errors}")

        stats = {
            "total_groups": total_groups,
            "train_groups": len(train_groups),
            "val_groups": len(val_groups),
            "test_groups": len(test_groups),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "test_samples": len(test_samples),
            "train_class_distribution": cls._calc_distribution(train_samples),
            "val_class_distribution": cls._calc_distribution(val_samples),
            "test_class_distribution": cls._calc_distribution(test_samples),
        }

        return SplitResult(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            group_assignments=group_assignments,
            seed=plan.random_seed,
            method="group_disjoint_stratified",
            stats=stats,
        )

    @staticmethod
    def _calc_distribution(sample_list: List[SampleMetadata]) -> Dict[str, int]:
        dist: Dict[str, int] = {}
        for s in sample_list:
            dist[s.label] = dist.get(s.label, 0) + 1
        return dist

    @staticmethod
    def export_manifests(
        result: SplitResult,
        output_dir: str | Path,
        base_name: str = "dataset",
    ) -> Dict[str, Path]:
        """Save separate JSON manifest files for train, val, and test splits."""
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)

        paths = {}
        for split_name, samples in [
            ("train", result.train_samples),
            ("val", result.val_samples),
            ("test", result.test_samples),
        ]:
            file_path = out / f"{base_name}_{split_name}_manifest.json"
            content = {
                "manifest_name": f"{base_name}_{split_name}",
                "split": split_name,
                "split_seed": result.seed,
                "split_method": result.method,
                "sample_count": len(samples),
                "samples": [s.to_dict() for s in samples],
            }
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(content, f, indent=2)
            paths[split_name] = file_path

        # Export split plan metadata
        summary_path = out / f"{base_name}_split_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
        paths["summary"] = summary_path

        return paths


def render_split_summary(result: SplitResult) -> str:
    """Render a clean summary of split results."""
    st = result.stats
    lines = [
        "=" * 70,
        "DEEPFAKE SECUREBANK -- LEAKAGE-RESISTANT SPLIT SUMMARY",
        "=" * 70,
        f"Partitioning Method: {result.method}",
        f"Random Seed        : {result.seed}",
        f"Total Groups       : {st.get('total_groups', 0)}",
        "-" * 70,
        f"{'Partition':<10} | {'Groups':<8} | {'Samples':<8} | {'Class Distribution'}",
        "-" * 70,
        f"{'Train':<10} | {st.get('train_groups', 0):<8} | {st.get('train_samples', 0):<8} | {st.get('train_class_distribution')}",
        f"{'Validation':<10} | {st.get('val_groups', 0):<8} | {st.get('val_samples', 0):<8} | {st.get('val_class_distribution')}",
        f"{'Test':<10} | {st.get('test_groups', 0):<8} | {st.get('test_samples', 0):<8} | {st.get('test_class_distribution')}",
        "=" * 70,
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Create or audit leakage-resistant dataset splits.")
    parser.add_argument("manifest", help="Input manifest JSON file")
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing splits for leakage")
    parser.add_argument("--out-dir", "-o", default="datasets/manifests", help="Output directory for manifests")
    parser.add_argument("--prefix", "-p", default="split", help="Prefix for exported split manifests")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Reproducible random seed")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train ratio (default: 0.70)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Val ratio (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test ratio (default: 0.15)")

    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"Error: manifest file '{manifest_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples_raw = data if isinstance(data, list) else data.get("samples", [])
    samples = [SampleMetadata.from_dict(item) for item in samples_raw]

    if args.validate_only:
        is_valid, errors = DatasetSplitter.validate_splits(samples)
        if is_valid:
            print("[PASS] Split validation successful: Zero group or path leakage detected.")
            sys.exit(0)
        else:
            print("[FAIL] Leakage detected in splits:")
            for err in errors:
                print(f"  * {err}")
            sys.exit(1)

    plan = SplitPlan(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )

    try:
        result = DatasetSplitter.split_by_group(samples, plan)
        print(render_split_summary(result))
        saved = DatasetSplitter.export_manifests(result, args.out_dir, base_name=args.prefix)
        print("\nExported Split Manifests:")
        for name, p in saved.items():
            print(f"  - {name:<8}: {p}")
    except Exception as e:
        print(f"Error generating splits: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
