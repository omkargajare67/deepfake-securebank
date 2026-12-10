"""Dataset loading, manifest validation, and speaker-disjointness enforcement for audio model training.

Ensures:
- Consumes Step 10 validated AudioDatasetManifest and AudioSampleMetadata records.
- Enforces the mandatory 10 GiB (10,737,418,240 bytes) per-dataset size limit.
- Canonical label convention: 'genuine' -> 0, 'spoof' -> 1.
- Strict path containment preventing directory traversal outside dataset_root.
- Strict speaker-disjoint / group-disjoint partitioning across train/val/test.
- Bounded-batch feature extraction with memory cleanup.
- Explicit reporting of invalid/corrupt/missing samples (never silent skipping).
"""

from __future__ import annotations

import gc
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ai.audio.data.audio_metadata import (
    AudioDatasetManifest,
    AudioSampleMetadata,
    load_manifest,
    normalize_audio_label,
)
from ai.audio.data.audio_splitter import verify_speaker_disjointness
from ai.audio.data.audio_validator import AudioDatasetValidator
from ai.audio.data.constants import DEFAULT_CHUNK_SIZE, MAX_DATASET_SIZE_BYTES
from ai.audio.data.exceptions import (
    AudioDatasetSizeLimitExceededError,
    AudioLeakageError,
    AudioSecurityValidationError,
    AudioValidationError,
)
from ai.audio.preprocessing.feature_extractor import (
    AudioFeatureConfig,
    AudioFeatureExtractor,
    AudioPreprocessingError,
)

logger = logging.getLogger("securebank.audio.dataset")

# Canonical forensic binary label mapping (Step 10/11 standard)
AUDIO_LABEL_TO_INT: Dict[str, int] = {
    "genuine": 0,
    "spoof": 1,
}

INT_TO_AUDIO_LABEL: Dict[int, str] = {
    0: "genuine",
    1: "spoof",
}


@dataclass
class LoadedAudioBatch:
    """Extracted feature matrix and corresponding target labels for a dataset partition."""

    features: np.ndarray  # Shape: (N, D)
    labels: np.ndarray  # Shape: (N,)
    sample_ids: List[str]
    speaker_ids: List[str]
    group_ids: List[str]
    relative_paths: List[str]
    split_name: str
    failed_samples: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class AudioDatasetPartitions:
    """Validated train, validation, and test sample partitions with provenance."""

    dataset_id: str
    manifest_sha256: str
    is_synthetic: bool
    total_size_bytes: int
    train_samples: List[AudioSampleMetadata]
    val_samples: List[AudioSampleMetadata]
    test_samples: List[AudioSampleMetadata]
    provenance: Dict[str, Any] = field(default_factory=dict)


def compute_manifest_sha256(manifest_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a manifest JSON file."""
    h = hashlib.sha256()
    with open(manifest_path, "rb") as f:
        while chunk := f.read(DEFAULT_CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest().lower()


class AudioDatasetLoader:
    """Loads Step 10 audio manifests, validates integrity/provenance, and extracts features."""

    def __init__(
        self,
        dataset_root: str | Path,
        feature_config: Optional[AudioFeatureConfig] = None,
        feature_extractor: Optional[AudioFeatureExtractor] = None,
        validator: Optional[AudioDatasetValidator] = None,
        max_dataset_size_bytes: int = MAX_DATASET_SIZE_BYTES,
    ):
        self.dataset_root = Path(dataset_root).resolve()
        self.feature_config = feature_config or AudioFeatureConfig()
        self.feature_extractor = feature_extractor or AudioFeatureExtractor(self.feature_config)
        self.validator = validator or AudioDatasetValidator(
            min_duration_seconds=0.05,
            max_duration_seconds=self.feature_config.max_duration_seconds,
        )
        self.max_dataset_size_bytes = max_dataset_size_bytes

    def resolve_safe_audio_path(self, relative_path: str) -> Path:
        """Resolve relative_path ensuring strict containment within dataset_root."""
        clean = str(relative_path).strip().replace("\\", "/")
        if not clean or clean.startswith("/") or ":" in clean or ".." in clean.split("/"):
            raise AudioSecurityValidationError(
                f"Unsafe audio path rejected (traversal or absolute path): '{relative_path}'"
            )
        target = (self.dataset_root / clean).resolve()
        try:
            target.relative_to(self.dataset_root)
        except ValueError as exc:
            raise AudioSecurityValidationError(
                f"Path escape detected: '{relative_path}' resolves outside dataset root."
            ) from exc
        return target

    def load_manifest_partitions(
        self,
        manifest_path: str | Path,
        require_provenance: bool = False,
    ) -> AudioDatasetPartitions:
        """Load an AudioDatasetManifest, verify 10 GiB limit, provenance, and partition disjointness."""
        m_path = Path(manifest_path).resolve()
        manifest: AudioDatasetManifest = load_manifest(m_path)
        manifest_sha = compute_manifest_sha256(m_path)

        # 1. Enforce 10 GiB limit
        total_bytes = sum(s.file_size_bytes for s in manifest.samples)
        if total_bytes > self.max_dataset_size_bytes or manifest.total_size_bytes > self.max_dataset_size_bytes:
            raise AudioDatasetSizeLimitExceededError(
                f"Dataset '{manifest.dataset_id}' size ({total_bytes} bytes) exceeds 10 GiB limit "
                f"({self.max_dataset_size_bytes} bytes)."
            )

        if not manifest.samples:
            raise AudioValidationError(f"Manifest '{m_path.name}' contains 0 samples.")

        # 2. Provenance & license check if requested
        meta = manifest.metadata or {}
        is_synthetic = bool(meta.get("is_synthetic", False))
        if require_provenance and not is_synthetic:
            license_val = meta.get("license")
            source_val = meta.get("source_url") or meta.get("source_directory")
            if not license_val or not source_val:
                raise AudioValidationError(
                    f"Dataset '{manifest.dataset_id}' lacks required license or source provenance metadata."
                )

        # 3. Separate partitions strictly
        train_samples: List[AudioSampleMetadata] = []
        val_samples: List[AudioSampleMetadata] = []
        test_samples: List[AudioSampleMetadata] = []

        for s in manifest.samples:
            # Verify label is canonical
            norm_label = normalize_audio_label(s.label)
            if norm_label not in AUDIO_LABEL_TO_INT:
                raise AudioValidationError(f"Sample '{s.sample_id}' has unsupported label '{s.label}'.")

            # Verify safe path
            self.resolve_safe_audio_path(s.relative_path)

            if s.split == "train":
                train_samples.append(s)
            elif s.split == "val":
                val_samples.append(s)
            elif s.split == "test":
                test_samples.append(s)
            else:
                raise AudioValidationError(
                    f"Sample '{s.sample_id}' has unassigned or invalid split '{s.split}'. "
                    "All samples must be explicitly assigned to 'train', 'val', or 'test'."
                )

        # 4. Enforce speaker-disjointness
        verify_speaker_disjointness(train_samples, val_samples, test_samples)

        return AudioDatasetPartitions(
            dataset_id=manifest.dataset_id,
            manifest_sha256=manifest_sha,
            is_synthetic=is_synthetic,
            total_size_bytes=total_bytes,
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            provenance=meta,
        )

    def validate_partitions_leakage(
        self,
        train_samples: List[AudioSampleMetadata],
        val_samples: List[AudioSampleMetadata],
        test_samples: Optional[List[AudioSampleMetadata]] = None,
    ) -> None:
        """Verify zero speaker/group overlap across splits."""
        verify_speaker_disjointness(train_samples, val_samples, test_samples or [])

    def extract_feature_matrix(
        self,
        samples: List[AudioSampleMetadata],
        split_name: str = "train",
        batch_size: int = 16,
        validate_files: bool = True,
        strict: bool = True,
    ) -> LoadedAudioBatch:
        """Extract forensic feature matrix for a partition in bounded batches.

        Args:
            samples: List of AudioSampleMetadata for a single partition.
            split_name: Partition name for reporting ('train', 'val', 'test').
            batch_size: Batch size for periodic garbage collection.
            validate_files: Whether to run container validation before feature extraction.
            strict: If True, raises immediately on missing/corrupt files; if False, logs and records in failed_samples.
        """
        if not samples:
            raise AudioValidationError(f"Cannot extract features from empty '{split_name}' partition.")

        features_list: List[np.ndarray] = []
        labels_list: List[int] = []
        sample_ids: List[str] = []
        speaker_ids: List[str] = []
        group_ids: List[str] = []
        relative_paths: List[str] = []
        failed_samples: List[Dict[str, str]] = []

        total = len(samples)
        logger.info("Extracting %s features for %d '%s' samples (batch_size=%d)...",
                    self.feature_config.feature_type.upper(), total, split_name, batch_size)

        for idx, sample in enumerate(samples):
            try:
                norm_label = normalize_audio_label(sample.label)
                target = AUDIO_LABEL_TO_INT[norm_label]

                audio_path = self.resolve_safe_audio_path(sample.relative_path)
                if not audio_path.is_file():
                    raise FileNotFoundError(
                        f"Audio file missing on disk for sample '{sample.sample_id}': {sample.relative_path}"
                    )

                if validate_files:
                    val_res = self.validator.validate_file(audio_path)
                    if not val_res.is_valid:
                        raise AudioValidationError(
                            f"Audio file '{sample.relative_path}' failed validation: {val_res.error_message}"
                        )

                feats = self.feature_extractor.extract_features_from_file(audio_path)
                features_list.append(feats.feature_vector)
                labels_list.append(target)
                sample_ids.append(sample.sample_id)
                speaker_ids.append(sample.speaker_id)
                group_ids.append(sample.group_id)
                relative_paths.append(sample.relative_path)

            except Exception as exc:
                err_info = {
                    "sample_id": sample.sample_id,
                    "relative_path": sample.relative_path,
                    "error": str(exc),
                }
                failed_samples.append(err_info)
                logger.error("Failed processing sample '%s' (%s): %s", sample.sample_id, sample.relative_path, exc)
                if strict:
                    raise

            if (idx + 1) % max(1, batch_size) == 0:
                gc.collect()

        if not features_list:
            raise AudioValidationError(f"Zero valid samples extracted for '{split_name}' partition.")

        X = np.stack(features_list, axis=0).astype(np.float32)
        y = np.asarray(labels_list, dtype=np.int32)

        return LoadedAudioBatch(
            features=X,
            labels=y,
            sample_ids=sample_ids,
            speaker_ids=speaker_ids,
            group_ids=group_ids,
            relative_paths=relative_paths,
            split_name=split_name,
            failed_samples=failed_samples,
        )
