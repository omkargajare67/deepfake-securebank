"""Audio dataset metadata schemas, validation, and manifest models for DeepFake SecureBank.

Defines:
- AudioSampleMetadata: Validated record for an individual audio sample.
- AudioDatasetManifest: Manifest schema representing a complete audio dataset.
- Helper functions for label normalization and manifest loading/saving.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field, field_validator, model_validator

from ai.audio.data.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_DATASET_SIZE_BYTES,
    MAX_SINGLE_AUDIO_FILE_BYTES,
    VALID_AUDIO_LABELS,
    VALID_AUDIO_SPLITS,
)
from ai.audio.data.exceptions import AudioSecurityValidationError, AudioValidationError

_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_SAMPLE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\.]+$")


def normalize_audio_label(raw_label: str) -> str:
    """Normalize raw label strings into canonical 'genuine' or 'spoof'."""
    cleaned = str(raw_label).strip().lower()
    if cleaned in ("genuine", "bonafide", "real", "human", "authentic", "0"):
        return "genuine"
    if cleaned in ("spoof", "fake", "manipulated", "synthetic", "cloned", "deepfake", "1"):
        return "spoof"
    raise AudioValidationError(
        f"Unrecognized audio label '{raw_label}'. Expected one of: genuine, spoof, bonafide, real, fake."
    )


class AudioSampleMetadata(BaseModel):
    """Metadata schema representing a single validated audio file."""

    sample_id: str = Field(..., description="Unique sample identifier within dataset")
    dataset_id: str = Field(..., description="Identifier of the dataset (e.g. asvspoof2019_la)")
    relative_path: str = Field(..., description="Normalized relative path with forward slashes")
    label: str = Field(..., description="Forensic label: 'genuine' or 'spoof'")
    speaker_id: str = Field(default="unknown", description="Speaker identity or 'unknown'")
    attack_type: str = Field(default="unknown", description="Attack algorithm or 'bonafide' / 'none'")
    sample_rate: int = Field(..., gt=0, description="Audio sample rate in Hz")
    duration_seconds: float = Field(..., gt=0.0, description="Duration of audio in seconds")
    num_channels: int = Field(..., gt=0, le=32, description="Number of audio channels (e.g. 1 for mono)")
    codec: str = Field(default="pcm_s16le", description="Audio codec identifier (e.g. pcm_s16le, flac)")
    file_size_bytes: int = Field(..., gt=0, le=MAX_SINGLE_AUDIO_FILE_BYTES, description="File size in bytes")
    sha256: str = Field(..., description="Lowercase SHA-256 hex digest (64 chars)")
    group_id: str = Field(default="", description="Group identifier for leakage-free splitting")
    split: Optional[str] = Field(default=None, description="Assigned split: 'train', 'val', 'test', or None")
    media_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional probe metadata")

    @field_validator("sample_id")
    @classmethod
    def validate_sample_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("sample_id cannot be empty")
        if not _SAFE_SAMPLE_ID_PATTERN.match(s):
            raise ValueError(f"sample_id contains invalid characters: '{v}'")
        return s

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("dataset_id cannot be empty")
        return s

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, v: str) -> str:
        path_str = str(v).strip().replace("\\", "/")
        if not path_str:
            raise AudioSecurityValidationError("relative_path cannot be empty")
        if path_str.startswith("/") or path_str.startswith("\\"):
            raise AudioSecurityValidationError(f"relative_path cannot be absolute: {v}")
        if ":" in path_str:
            raise AudioSecurityValidationError(f"relative_path cannot contain Windows drive letters: {v}")
        parts = path_str.split("/")
        if any(p == ".." for p in parts):
            raise AudioSecurityValidationError(f"Path traversal detected in relative_path: {v}")
        
        # Verify allowed audio extension
        ext = Path(path_str).suffix.lower()
        if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise AudioValidationError(f"Unsupported audio file extension '{ext}' in relative_path '{v}'")
        return path_str

    @field_validator("label")
    @classmethod
    def validate_label(cls, v: str) -> str:
        normalized = normalize_audio_label(v)
        if normalized not in VALID_AUDIO_LABELS:
            raise ValueError(f"Label must be one of {VALID_AUDIO_LABELS}, got '{v}'")
        return normalized

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        s = v.strip().lower()
        if not _SHA256_HEX_PATTERN.match(s):
            raise ValueError(f"Invalid SHA-256 hex string: '{v}'")
        return s

    @field_validator("split")
    @classmethod
    def validate_split(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().lower()
        if s not in VALID_AUDIO_SPLITS:
            raise ValueError(f"Invalid split '{v}'. Must be one of {VALID_AUDIO_SPLITS}")
        return s

    @model_validator(mode="after")
    def set_default_group_id(self) -> AudioSampleMetadata:
        if not self.group_id:
            self.group_id = self.speaker_id if self.speaker_id and self.speaker_id != "unknown" else self.sample_id
        return self


class AudioDatasetManifest(BaseModel):
    """Manifest schema representing a complete, validated audio dataset."""

    dataset_id: str = Field(..., description="Identifier of the dataset")
    version: str = Field(default="1.0.0", description="Dataset schema/release version")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC creation timestamp"
    )
    total_samples: int = Field(default=0, ge=0, description="Total number of audio samples")
    total_size_bytes: int = Field(default=0, ge=0, description="Total uncompressed dataset size in bytes")
    label_distribution: Dict[str, int] = Field(default_factory=dict, description="Counts per label ('genuine', 'spoof')")
    split_distribution: Dict[str, int] = Field(default_factory=dict, description="Counts per split ('train', 'val', 'test')")
    speaker_distribution: Dict[str, int] = Field(default_factory=dict, description="Counts per speaker")
    samples: List[AudioSampleMetadata] = Field(default_factory=list, description="List of sample records")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary dataset provenance and parameters")

    @model_validator(mode="after")
    def validate_manifest_totals(self) -> AudioDatasetManifest:
        # Enforce mandatory 10 GiB limit
        if self.total_size_bytes > MAX_DATASET_SIZE_BYTES:
            raise AudioValidationError(
                f"Dataset total size ({self.total_size_bytes} bytes) exceeds the mandatory "
                f"10 GiB limit ({MAX_DATASET_SIZE_BYTES} bytes)."
            )
        # Compute/verify aggregate consistency if samples are present
        if self.samples:
            self.total_samples = len(self.samples)
            calc_size = sum(s.file_size_bytes for s in self.samples)
            self.total_size_bytes = calc_size
            if self.total_size_bytes > MAX_DATASET_SIZE_BYTES:
                raise AudioValidationError(
                    f"Aggregate sample size ({self.total_size_bytes} bytes) exceeds the mandatory "
                    f"10 GiB limit ({MAX_DATASET_SIZE_BYTES} bytes)."
                )

            # Recompute distributions
            labels: Dict[str, int] = {}
            splits: Dict[str, int] = {}
            speakers: Dict[str, int] = {}
            for s in self.samples:
                labels[s.label] = labels.get(s.label, 0) + 1
                if s.split:
                    splits[s.split] = splits.get(s.split, 0) + 1
                if s.speaker_id:
                    speakers[s.speaker_id] = speakers.get(s.speaker_id, 0) + 1
            self.label_distribution = labels
            self.split_distribution = splits
            self.speaker_distribution = speakers

        return self


def load_manifest(manifest_path: str | Path) -> AudioDatasetManifest:
    """Load and validate an audio dataset manifest from a JSON file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return AudioDatasetManifest.model_validate(data)


def save_manifest(manifest: AudioDatasetManifest, output_path: str | Path) -> Path:
    """Atomically save an audio dataset manifest to a JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(manifest.model_dump_json(indent=2))
    os.replace(temp_path, path)
    return path

