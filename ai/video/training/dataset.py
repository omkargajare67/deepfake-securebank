"""Dataset loading, manifest validation, and leakage verification for video model training.

Ensures:
- Validates sample existence and label integrity ('genuine' -> 0, 'manipulated' -> 1).
- Enforces strict group-aware separation: halts if leakage between train/val/test partitions is detected.
- Streams frame extraction and feature calculation in bounded batches with garbage collection.
- Preserves identity and source group tracking.
"""

from __future__ import annotations

import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ai.common.dataset_integrity import SampleMetadata
from ai.common.dataset_splitter import DatasetSplitter, LeakageError
from ai.video.preprocessing.frame_extractor import (
    FrameExtractionConfig,
    VideoFrameExtractor,
    VideoPreprocessingError,
)
from ai.video.training.feature_extractor import VideoFeatureExtractor

logger = logging.getLogger("securebank.video.dataset")

# Standard forensic binary label mapping
LABEL_TO_INT: Dict[str, int] = {
    "genuine": 0,
    "authentic": 0,
    "real": 0,
    "manipulated": 1,
    "deepfake": 1,
    "fake": 1,
}

INT_TO_LABEL: Dict[int, str] = {
    0: "genuine",
    1: "manipulated",
}


@dataclass
class LoadedVideoBatch:
    """Preprocessed feature matrix and corresponding target labels."""
    features: np.ndarray  # Shape: (N, D)
    labels: np.ndarray  # Shape: (N,)
    sample_ids: List[str]
    group_ids: List[str]
    relative_paths: List[str]


class VideoDatasetLoader:
    """Loads manifests, enforces leakage prevention, and extracts forensic feature matrices."""

    def __init__(
        self,
        project_root: str | Path,
        frame_config: Optional[FrameExtractionConfig] = None,
        feature_extractor: Optional[VideoFeatureExtractor] = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.frame_extractor = VideoFrameExtractor(frame_config)
        self.feature_extractor = feature_extractor or VideoFeatureExtractor()

    def load_manifest(self, manifest_path: str | Path) -> List[SampleMetadata]:
        """Loads and parses a list of SampleMetadata records from a JSON manifest."""
        path = Path(manifest_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Manifest file does not exist: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        items = data if isinstance(data, list) else data.get("samples", [])
        if not isinstance(items, list):
            raise ValueError(f"Manifest '{path.name}' must be a JSON array or contain a 'samples' key.")

        samples = [SampleMetadata.from_dict(item) for item in items]
        if not samples:
            raise ValueError(f"Manifest '{path.name}' contains 0 samples. Cannot proceed with empty dataset.")

        return samples

    def validate_partitions_leakage(
        self,
        train_samples: List[SampleMetadata],
        val_samples: List[SampleMetadata],
        test_samples: Optional[List[SampleMetadata]] = None,
    ) -> None:
        """Verifies zero group leakage between Train, Validation, and Test partitions."""
        # Annotate splits if not already set
        for s in train_samples:
            s.split = "train"
        for s in val_samples:
            s.split = "val"
        if test_samples:
            for s in test_samples:
                s.split = "test"

        all_samples = train_samples + val_samples + (test_samples or [])
        is_valid, errors = DatasetSplitter.validate_splits(all_samples)
        if not is_valid:
            error_msg = "; ".join(errors)
            raise LeakageError(f"Data leakage detected across dataset splits: {error_msg}")

        logger.info(
            "Partition leakage validation passed: Train=%d, Val=%d, Test=%d samples. Zero group overlap.",
            len(train_samples),
            len(val_samples),
            len(test_samples or []),
        )

    def extract_feature_matrix(
        self,
        samples: List[SampleMetadata],
        batch_size: int = 16,
    ) -> LoadedVideoBatch:
        """Extracts features for all samples in bounded batches, returning LoadedVideoBatch."""
        features_list: List[np.ndarray] = []
        labels_list: List[int] = []
        valid_sample_ids: List[str] = []
        valid_group_ids: List[str] = []
        valid_paths: List[str] = []

        total = len(samples)
        logger.info("Extracting features for %d video samples (batch_size=%d)...", total, batch_size)

        for i, sample in enumerate(samples):
            # Resolve target label
            label_lower = sample.label.lower()
            if label_lower not in LABEL_TO_INT:
                raise ValueError(
                    f"Sample '{sample.sample_id}' has invalid label '{sample.label}'. "
                    f"Must be one of: {sorted(LABEL_TO_INT.keys())}"
                )
            target = LABEL_TO_INT[label_lower]

            # Resolve physical video path
            video_full_path = (self.project_root / sample.relative_path).resolve()
            if not video_full_path.is_file():
                raise FileNotFoundError(
                    f"Media file missing on disk for sample '{sample.sample_id}': {video_full_path}"
                )

            try:
                payload = self.frame_extractor.extract_frames(video_full_path)
                if payload is None or len(payload.frames) == 0:
                    raise VideoPreprocessingError(f"Zero frames returned for {sample.sample_id}")

                feat_obj = self.feature_extractor.extract_features_from_frames(payload.frames)
                features_list.append(feat_obj.feature_vector)
                labels_list.append(target)
                valid_sample_ids.append(sample.sample_id)
                valid_group_ids.append(sample.group_id or sample.sample_id)
                valid_paths.append(sample.relative_path)

            except Exception as exc:
                logger.error("Failed to extract features for '%s': %s", sample.sample_id, exc)
                raise VideoPreprocessingError(
                    f"Feature extraction failed for sample '{sample.sample_id}': {exc}"
                ) from exc

            # Periodic garbage collection for memory safety
            if (i + 1) % batch_size == 0:
                gc.collect()

        X = np.stack(features_list, axis=0)
        y = np.array(labels_list, dtype=np.int32)

        logger.info("Successfully extracted feature matrix: X=%s, y=%s", X.shape, y.shape)
        return LoadedVideoBatch(
            features=X,
            labels=y,
            sample_ids=valid_sample_ids,
            group_ids=valid_group_ids,
            relative_paths=valid_paths,
        )

