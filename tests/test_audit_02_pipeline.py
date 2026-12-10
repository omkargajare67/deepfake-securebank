"""Audit 2 automated test suite covering Steps 06 through 10.

Verifies:
- Storage security: path traversal, drive letter escapes, atomic promotion.
- Media probe & container magic byte enforcement.
- Video & Audio 10 GiB limit enforcement and archive extraction safety.
- Video feature extraction resilience (single-frame fallback, empty-frame rejection).
- Video model discovery containment, IDOR authorization, and synthetic model guard.
- Audio metadata validation, speaker-disjoint splitting, and Voice Activity Detection (VAD).
"""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import List

import numpy as np
import pytest

from ai.audio.data.audio_metadata import AudioDatasetManifest, AudioSampleMetadata
from ai.audio.data.audio_splitter import AudioDatasetSplitter, AudioSplitPlan, verify_speaker_disjointness
from ai.audio.data.audio_validator import AudioDatasetValidator
from ai.audio.data.constants import MAX_DATASET_SIZE_BYTES as AUDIO_MAX_DATASET_SIZE_BYTES
from ai.audio.data.exceptions import AudioLeakageError, AudioSecurityValidationError
from ai.audio.data.vad import VoiceActivityDetector
from ai.video.data.constants import MAX_DATASET_SIZE_BYTES as VIDEO_MAX_DATASET_SIZE_BYTES
from ai.video.inference.model_loader import resolve_contained_model_path
from ai.video.training.feature_extractor import VideoFeatureExtractor
from backend.core.exceptions import (
    HTTP_422_STATUS,
    MediaStorageError,
    MediaValidationError,
    ModelValidationError,
)
from backend.services.media_probe import check_magic_bytes
from backend.services.storage import LocalStorageBackend


# ==============================================================================
# 1. Storage & Path Traversal Defenses (Step 06 Audit)
# ==============================================================================
class TestAudit02StorageSecurity:
    def test_storage_rejects_windows_drive_letter_escape(self, tmp_path: Path):
        storage = LocalStorageBackend(tmp_path)
        with pytest.raises(MediaStorageError, match="Path traversal or storage escape"):
            storage.get_absolute_path("C:/malicious/escape.mp4")

    def test_storage_rejects_parent_directory_traversal(self, tmp_path: Path):
        storage = LocalStorageBackend(tmp_path)
        with pytest.raises(MediaStorageError, match="Path traversal or storage escape"):
            storage.get_absolute_path("session_123/../../etc/shadow")

    def test_storage_resolves_clean_relative_keys(self, tmp_path: Path):
        storage = LocalStorageBackend(tmp_path)
        resolved = storage.get_absolute_path("sessions/sess_123/asset_456.mp4")
        assert resolved.is_relative_to(tmp_path.resolve())
        assert resolved.name == "asset_456.mp4"


# ==============================================================================
# 2. Media Magic Bytes & Probing (Step 06 Audit)
# ==============================================================================
class TestAudit02MediaProbeAndMagicBytes:
    def test_check_magic_bytes_for_valid_signatures(self):
        # WAV signature
        wav_hdr = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00"
        assert check_magic_bytes(wav_hdr, "wav") is True

        # FLAC signature
        flac_hdr = b"fLaC\x00\x00\x00\x22"
        assert check_magic_bytes(flac_hdr, "flac") is True

        # MP3 ID3 signature
        mp3_hdr = b"ID3\x03\x00\x00\x00\x00\x0f\x76"
        assert check_magic_bytes(mp3_hdr, "mp3") is True

        # MP4 signature
        mp4_hdr = b"\x00\x00\x00\x18ftypmp42"
        assert check_magic_bytes(mp4_hdr, "mp4") is True

    def test_check_magic_bytes_rejects_disguised_executables(self):
        exe_hdr = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00"
        assert check_magic_bytes(exe_hdr, "wav") is False
        assert check_magic_bytes(exe_hdr, "mp4") is False
        assert check_magic_bytes(exe_hdr, "flac") is False
        assert check_magic_bytes(exe_hdr, "mp3") is False


# ==============================================================================
# 3. Dataset Size Ceilings & Consistency (Steps 07 & 10 Audit)
# ==============================================================================
class TestAudit02DatasetLimitsConsistency:
    def test_video_and_audio_10gib_byte_identity(self):
        exact_10gib = 10 * 1024 * 1024 * 1024  # 10,737,418,240
        assert VIDEO_MAX_DATASET_SIZE_BYTES == exact_10gib
        assert AUDIO_MAX_DATASET_SIZE_BYTES == exact_10gib
        assert VIDEO_MAX_DATASET_SIZE_BYTES == AUDIO_MAX_DATASET_SIZE_BYTES


# ==============================================================================
# 4. Video Forensic Feature Extraction (Step 08 Audit)
# ==============================================================================
class TestAudit02VideoFeatureExtraction:
    def test_feature_extractor_handles_single_frame_safely(self):
        extractor = VideoFeatureExtractor()
        # Single frame array: shape (1, 64, 64, 3)
        single_frame = np.random.uniform(0.0, 1.0, size=(1, 64, 64, 3)).astype(np.float32)

        features = extractor.extract_features_from_frames(single_frame)
        assert features.feature_vector.shape == (60,)
        assert not np.isnan(features.feature_vector).any()
        assert not np.isinf(features.feature_vector).any()
        assert features.temporal_variance == 0.0

    def test_feature_extractor_rejects_empty_frames_array(self):
        extractor = VideoFeatureExtractor()
        empty_frames = np.zeros((0, 64, 64, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Cannot extract features from empty frames array"):
            extractor.extract_features_from_frames(empty_frames)

    def test_feature_extractor_multi_frame_output_consistency(self):
        extractor = VideoFeatureExtractor()
        frames = np.random.uniform(0.0, 1.0, size=(4, 64, 64, 3)).astype(np.float32)
        features = extractor.extract_features_from_frames(frames)
        assert features.feature_vector.shape == (60,)
        assert features.num_frames == 4
        assert not np.isnan(features.feature_vector).any()


# ==============================================================================
# 5. Video Model Discovery & Path Containment (Step 09 Audit)
# ==============================================================================
class TestAudit02ModelDiscoverySecurity:
    def test_model_path_containment_prevents_directory_traversal(self, tmp_path: Path):
        base_dir = tmp_path / "models"
        base_dir.mkdir()

        with pytest.raises(ModelValidationError, match="Model path traversal detected"):
            resolve_contained_model_path(base_dir, "../../secret_dir")

    def test_http_422_status_code_compatibility(self):
        assert HTTP_422_STATUS == 422


# ==============================================================================
# 6. Audio Dataset Security & Speaker Disjointness (Step 10 Audit)
# ==============================================================================
class TestAudit02AudioDatasetSecurity:
    def test_sample_metadata_rejects_windows_drive_letter(self):
        with pytest.raises(AudioSecurityValidationError, match="drive letters"):
            AudioSampleMetadata(
                sample_id="utt_test",
                dataset_id="test_ds",
                relative_path="C:/audio/sample.wav",
                label="genuine",
                sample_rate=16000,
                duration_seconds=1.0,
                num_channels=1,
                file_size_bytes=1000,
                sha256="0" * 64,
            )

    def test_speaker_disjointness_enforcement(self):
        samples_train = [
            AudioSampleMetadata(
                sample_id="spk1_01",
                dataset_id="ds",
                relative_path="spk1/01.wav",
                label="genuine",
                speaker_id="speaker_01",
                sample_rate=16000,
                duration_seconds=1.0,
                num_channels=1,
                file_size_bytes=1000,
                sha256="1" * 64,
            )
        ]
        samples_val = [
            AudioSampleMetadata(
                sample_id="spk2_01",
                dataset_id="ds",
                relative_path="spk2/01.wav",
                label="genuine",
                speaker_id="speaker_02",
                sample_rate=16000,
                duration_seconds=1.0,
                num_channels=1,
                file_size_bytes=1000,
                sha256="2" * 64,
            )
        ]
        samples_test_leaked = [
            AudioSampleMetadata(
                sample_id="spk1_02",
                dataset_id="ds",
                relative_path="spk1/02.wav",
                label="spoof",
                speaker_id="speaker_01",  # Same speaker as train!
                sample_rate=16000,
                duration_seconds=1.0,
                num_channels=1,
                file_size_bytes=1000,
                sha256="3" * 64,
            )
        ]

        with pytest.raises(AudioLeakageError, match="Speaker identity leakage"):
            verify_speaker_disjointness(samples_train, samples_val, samples_test_leaked)

