"""Step 02 Data Management, Integrity, and Leakage-Resistant Splitting Test Suite.

Rigorously tests:
- Dataset inventory scanner (empty dirs, supported/unsupported extensions, zero-byte files, paths with spaces)
- SHA-256 streaming calculation and duplicate hash detection
- Metadata schema validation, missing file checks, and size/hash mismatches
- Leakage-resistant group-based dataset partitioning and reproducible seeds
- Cross-partition identity leakage detection
- Missing group ID failure modes
"""

import hashlib
import json
import os
from pathlib import Path
import pytest

from ai.common.dataset_inventory import DatasetInventory, format_bytes, classify_extension
from ai.common.dataset_integrity import (
    DatasetIntegrityChecker,
    SampleMetadata,
    calculate_sha256,
)
from ai.common.dataset_splitter import (
    DatasetSplitter,
    SplitPlan,
    SplitResult,
    LeakageError,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestDatasetInventory:
    """Tests for DatasetInventory scanning, classification, and reporting."""

    def test_empty_directory_handling(self, tmp_path):
        scanner = DatasetInventory(tmp_path)
        report = scanner.scan()
        assert report.overall.total_files == 0
        assert report.overall.total_bytes == 0
        assert len(report.overall.zero_byte_files) == 0

    def test_supported_and_unsupported_extensions(self, tmp_path):
        # Create media across various categories
        (tmp_path / "clip.mp4").write_bytes(b"dummy_video_data_12345")
        (tmp_path / "audio.wav").write_bytes(b"dummy_audio_data_12345")
        (tmp_path / "meta.json").write_bytes(b"{}")
        (tmp_path / "pack.zip").write_bytes(b"PK00dummy_zip")
        (tmp_path / "unsupported.xyz").write_bytes(b"unsupported_payload")

        scanner = DatasetInventory(tmp_path)
        report = scanner.scan()

        assert report.overall.total_files == 5
        assert report.overall.category_counts["video"] == 1
        assert report.overall.category_counts["audio"] == 1
        assert report.overall.category_counts["metadata"] == 1
        assert report.overall.category_counts["archive"] == 1
        assert report.overall.category_counts["other"] == 1

    def test_zero_byte_detection_and_gitkeep_exclusion(self, tmp_path):
        # Regular zero-byte file should be flagged
        (tmp_path / "corrupt_empty.mp4").write_bytes(b"")
        # .gitkeep should NOT be flagged as an anomaly
        (tmp_path / ".gitkeep").write_bytes(b"")

        scanner = DatasetInventory(tmp_path)
        report = scanner.scan()

        assert "corrupt_empty.mp4" in report.overall.zero_byte_files[0]
        assert not any(".gitkeep" in z for z in report.overall.zero_byte_files)

    def test_paths_with_spaces_and_nested_dirs(self, tmp_path):
        nested = tmp_path / "Video KYC Batch" / "Actor 01 Clips"
        nested.mkdir(parents=True)
        sample = nested / "KYC sample recording.mov"
        sample.write_bytes(b"mov_data_bytes_test")

        scanner = DatasetInventory(tmp_path)
        report = scanner.scan()

        assert report.overall.total_files == 1
        assert report.overall.category_counts["video"] == 1
        assert report.overall.total_bytes == len(b"mov_data_bytes_test")

    def test_missing_directory_graceful_handling(self, tmp_path):
        non_existent = tmp_path / "does_not_exist_folder"
        scanner = DatasetInventory(non_existent)
        report = scanner.scan()
        assert report.overall.total_files == 0
        # Expected dataset subdirectories should be reported as missing
        assert len(report.missing_expected_dirs) > 0


class TestDatasetIntegrity:
    """Tests for SHA-256 calculation, metadata validation, and duplicate detection."""

    def test_sha256_streaming_calculation(self, tmp_path):
        test_file = tmp_path / "stream_test.bin"
        content = b"Forensic Security Verification Stream Test " * 5000
        test_file.write_bytes(content)

        expected_hash = hashlib.sha256(content).hexdigest()
        calculated_hash = calculate_sha256(test_file, chunk_size=256)

        assert calculated_hash == expected_hash

    def test_sample_metadata_validation(self):
        valid = SampleMetadata(
            sample_id="vid_001",
            dataset_id="ffpp",
            relative_path="datasets/raw/video/sample.mp4",
            modality="video",
            file_size_bytes=1024,
            sha256_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            label="genuine",
            group_id="actor_01",
        )
        assert valid.validate() == []

        # Test invalid labels and path formatting
        invalid = SampleMetadata(
            sample_id="vid_bad",
            dataset_id="ffpp",
            relative_path="datasets\\raw\\video\\sample.mp4",  # backslash invalid
            modality="laser_beam",  # invalid modality
            file_size_bytes=-10,  # negative size invalid
            sha256_hash="bad_hash",  # invalid hash length
            label="super_fake",  # invalid label
            group_id="actor_01",
        )
        errors = invalid.validate()
        assert any("forward slashes" in e for e in errors)
        assert any("Invalid label" in e for e in errors)
        assert any("Invalid modality" in e for e in errors)
        assert any("negative" in e for e in errors)
        assert any("format" in e for e in errors)

    def test_duplicate_hash_detection(self, tmp_path):
        # Create two distinct files with identical content
        content = b"Identical Biometric Waveform Payload"
        file1 = tmp_path / "file1.wav"
        file2 = tmp_path / "file2.wav"
        file1.write_bytes(content)
        file2.write_bytes(content)

        h = hashlib.sha256(content).hexdigest()
        manifest_data = {
            "samples": [
                {
                    "sample_id": "s1",
                    "dataset_id": "test_ds",
                    "relative_path": "file1.wav",
                    "modality": "audio",
                    "file_size_bytes": len(content),
                    "sha256_hash": h,
                    "label": "genuine",
                    "group_id": "spk_01",
                },
                {
                    "sample_id": "s2",
                    "dataset_id": "test_ds",
                    "relative_path": "file2.wav",
                    "modality": "audio",
                    "file_size_bytes": len(content),
                    "sha256_hash": h,
                    "label": "genuine",
                    "group_id": "spk_01",
                },
            ]
        }
        manifest_file = tmp_path / "manifest.json"
        manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

        checker = DatasetIntegrityChecker(root_dir=tmp_path)
        report = checker.validate_manifest(manifest_file, verify_hashes=True)

        assert h in report.exact_duplicates
        assert len(report.exact_duplicates[h]) == 2
        assert not report.is_fully_valid  # Has exact duplicates

    def test_missing_files_and_hash_mismatch(self, tmp_path):
        existing_file = tmp_path / "actual.mp4"
        existing_file.write_bytes(b"original_content")
        actual_hash = hashlib.sha256(b"original_content").hexdigest()

        manifest_data = {
            "samples": [
                {
                    "sample_id": "s_missing",
                    "dataset_id": "test",
                    "relative_path": "not_on_disk.mp4",
                    "modality": "video",
                    "file_size_bytes": 100,
                    "sha256_hash": "a" * 64,
                    "label": "manipulated",
                    "group_id": "g1",
                },
                {
                    "sample_id": "s_tampered",
                    "dataset_id": "test",
                    "relative_path": "actual.mp4",
                    "modality": "video",
                    "file_size_bytes": len(b"original_content"),
                    "sha256_hash": "0" * 64,  # wrong hash
                    "label": "genuine",
                    "group_id": "g2",
                },
            ]
        }
        manifest_file = tmp_path / "tampered_manifest.json"
        manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

        checker = DatasetIntegrityChecker(root_dir=tmp_path)
        report = checker.validate_manifest(manifest_file, verify_hashes=True)

        assert "not_on_disk.mp4" in report.missing_files
        assert any(item["relative_path"] == "actual.mp4" for item in report.hash_mismatches)
        assert not report.is_fully_valid

    def test_synthetic_fixture_manifest_schema(self):
        fixture_path = ROOT_DIR / "datasets/metadata/synthetic_fixture_manifest.json"
        schema_path = ROOT_DIR / "datasets/metadata/sample_metadata_schema.json"
        assert fixture_path.is_file(), "Synthetic fixture manifest must exist"
        assert schema_path.is_file(), "Sample metadata JSON schema must exist"

        data = json.loads(fixture_path.read_text(encoding="utf-8"))
        for s in data["samples"]:
            meta = SampleMetadata.from_dict(s)
            assert meta.validate() == [], f"Fixture sample {s['sample_id']} failed validation"


class TestDatasetSplitter:
    """Tests for group-aware partitioning, reproducible seeds, and leakage detection."""

    def _generate_synthetic_samples(self, num_groups: int = 10, samples_per_group: int = 4):
        samples = []
        for g_idx in range(num_groups):
            group_id = f"identity_{g_idx:03d}"
            for s_idx in range(samples_per_group):
                is_fake = (s_idx % 2) == 1
                samples.append(
                    SampleMetadata(
                        sample_id=f"{group_id}_sample_{s_idx:02d}",
                        dataset_id="synth_bench",
                        relative_path=f"datasets/raw/{group_id}_{s_idx}.mp4",
                        modality="video",
                        file_size_bytes=1000,
                        sha256_hash=f"{g_idx:x}".zfill(32) + f"{s_idx:x}".zfill(32),
                        label="manipulated" if is_fake else "genuine",
                        group_id=group_id,
                    )
                )
        return samples

    def test_reproducible_split_planning(self):
        samples = self._generate_synthetic_samples(num_groups=12)
        plan = SplitPlan(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42)

        result_1 = DatasetSplitter.split_by_group(samples, plan)
        result_2 = DatasetSplitter.split_by_group(samples, plan)

        assert result_1.group_assignments == result_2.group_assignments
        assert [s.sample_id for s in result_1.train_samples] == [s.sample_id for s in result_2.train_samples]

    def test_leakage_resistance_disjointness(self):
        samples = self._generate_synthetic_samples(num_groups=15, samples_per_group=3)
        plan = SplitPlan(train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_seed=123)
        result = DatasetSplitter.split_by_group(samples, plan)

        train_groups = {s.group_id for s in result.train_samples}
        val_groups = {s.group_id for s in result.val_samples}
        test_groups = {s.group_id for s in result.test_samples}

        # Check disjointness
        assert train_groups.isdisjoint(val_groups), "Train and Val groups must be strictly disjoint!"
        assert train_groups.isdisjoint(test_groups), "Train and Test groups must be strictly disjoint!"
        assert val_groups.isdisjoint(test_groups), "Val and Test groups must be strictly disjoint!"

    def test_group_leakage_detection_catches_overlap(self):
        samples = self._generate_synthetic_samples(num_groups=4, samples_per_group=2)
        # Deliberately contaminate: assign same group to both train and val
        for s in samples:
            if s.group_id == "identity_000":
                s.split = "train" if s.sample_id.endswith("_00") else "val"
            else:
                s.split = "train"

        is_valid, errors = DatasetSplitter.validate_splits(samples)
        assert not is_valid
        assert any("CRITICAL GROUP LEAKAGE" in e for e in errors)
        assert any("identity_000" in e for e in errors)

    def test_missing_group_identifier_fails(self):
        samples = self._generate_synthetic_samples(num_groups=3)
        # Wipe group_id from one sample
        samples[0].group_id = ""

        plan = SplitPlan(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        with pytest.raises(ValueError, match="Cannot perform leakage-resistant group split"):
            DatasetSplitter.split_by_group(samples, plan)

    def test_export_manifests(self, tmp_path):
        samples = self._generate_synthetic_samples(num_groups=6, samples_per_group=2)
        plan = SplitPlan(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_seed=99)
        result = DatasetSplitter.split_by_group(samples, plan)

        exported = DatasetSplitter.export_manifests(result, output_dir=tmp_path, base_name="test_video")

        assert (tmp_path / "test_video_train_manifest.json").is_file()
        assert (tmp_path / "test_video_val_manifest.json").is_file()
        assert (tmp_path / "test_video_test_manifest.json").is_file()
        assert (tmp_path / "test_video_split_summary.json").is_file()

        train_data = json.loads((tmp_path / "test_video_train_manifest.json").read_text(encoding="utf-8"))
        assert train_data["split"] == "train"
        assert len(train_data["samples"]) == len(result.train_samples)
