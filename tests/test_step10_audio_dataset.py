"""Automated test suite for Step 10: Audio Dataset Preparation and Acquisition Infrastructure.

Verifies:
- Mandatory 10 GiB ceiling (10,737,418,240 bytes) enforcement across all stages.
- Path traversal defense, label normalization, and AudioSampleMetadata schema validation.
- Non-destructive container inspection with AudioDatasetValidator.
- Storage accounting, duplicate hash detection, and manifest reconciliation via AudioDatasetInventory.
- Pure Python/NumPy Voice Activity Detection (VAD) and silence trimming.
- Speaker-disjoint, group-aware partitioning with zero identity leakage.
- SSRF defense, streaming limit abort, and dry-run planning in AudioDatasetAcquisitionManager.
- Command-line manifest generation via scripts/generate_audio_manifest.py.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import List

import httpx
import numpy as np
import pytest

from ai.audio.data.audio_acquisition import (
    AudioDatasetAcquisitionManager,
    AudioDatasetPlan,
    AudioDownloadResource,
    CANDIDATE_DATASET_PROFILES,
)
from ai.audio.data.audio_inventory import AudioDatasetInventory
from ai.audio.data.audio_metadata import (
    AudioDatasetManifest,
    AudioSampleMetadata,
    load_manifest,
    normalize_audio_label,
    save_manifest,
)
from ai.audio.data.audio_splitter import (
    AudioDatasetSplitter,
    AudioSplitPlan,
    verify_speaker_disjointness,
)
from ai.audio.data.audio_validator import (
    AudioDatasetValidator,
    compute_audio_sha256,
)
from ai.audio.data.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    CANONICAL_SAMPLE_RATE,
    MAX_DATASET_SIZE_BYTES,
    MAX_SINGLE_AUDIO_FILE_BYTES,
    MIN_AUDIO_DURATION_SECONDS,
    VALID_AUDIO_LABELS,
)
from ai.audio.data.exceptions import (
    AudioDatasetAcquisitionError,
    AudioDatasetSizeLimitExceededError,
    AudioLeakageError,
    AudioSecurityValidationError,
    AudioValidationError,
)
from ai.audio.data.vad import SpeechInterval, VoiceActivityDetector, load_wav_as_float32
from scripts.generate_audio_manifest import build_audio_manifest


# ==============================================================================
# Helper Functions: Synthetic Audio Fixtures
# ==============================================================================
def create_synthetic_wav(
    filepath: Path,
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    frequency: float = 440.0,
    n_channels: int = 1,
    amplitude: float = 0.5,
) -> Path:
    """Create a synthetic 16-bit PCM WAV file with a pure sine tone."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_s * sample_rate)
    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(amplitude * 32767.0 * math.sin(2.0 * math.pi * frequency * i / sample_rate))
            # clamp to int16
            val = max(-32768, min(32767, val))
            sample_bytes = struct.pack("<h", val)
            for _ in range(n_channels):
                frames.extend(sample_bytes)
        wf.writeframes(frames)
    return filepath


def create_corrupt_file(filepath: Path, content: bytes = b"INVALID_CORRUPT_BYTES") -> Path:
    """Create an invalid mock file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_bytes(content)
    return filepath


# ==============================================================================
# 1. Constants and 10 GiB Limit Tests
# ==============================================================================
class TestAudioConstantsAndLimits:
    def test_authoritative_10gib_byte_constant(self):
        expected_bytes = 10 * 1024 * 1024 * 1024
        assert MAX_DATASET_SIZE_BYTES == 10_737_418_240
        assert MAX_DATASET_SIZE_BYTES == expected_bytes

    def test_canonical_parameters(self):
        assert CANONICAL_SAMPLE_RATE == 16000
        assert MIN_AUDIO_DURATION_SECONDS == 0.5
        assert ".wav" in ALLOWED_AUDIO_EXTENSIONS
        assert ".flac" in ALLOWED_AUDIO_EXTENSIONS
        assert "genuine" in VALID_AUDIO_LABELS
        assert "spoof" in VALID_AUDIO_LABELS


# ==============================================================================
# 2. Metadata Schema & Path Traversal Prevention
# ==============================================================================
class TestAudioSampleMetadataSchema:
    def test_valid_audio_metadata_creation(self):
        meta = AudioSampleMetadata(
            sample_id="spk01_utt001",
            dataset_id="asvspoof2019_la",
            relative_path="train/spk01_utt001.wav",
            label="genuine",
            speaker_id="spk01",
            attack_type="bonafide",
            sample_rate=16000,
            duration_seconds=3.25,
            num_channels=1,
            file_size_bytes=104000,
            sha256="a" * 64,
        )
        assert meta.sample_id == "spk01_utt001"
        assert meta.label == "genuine"
        assert meta.group_id == "spk01"

    @pytest.mark.parametrize(
        "unsafe_path",
        [
            "../escape.wav",
            "train/../../etc/passwd",
            "/absolute/root/file.wav",
            "\\root\\file.wav",
            "C:/Windows/System32/calc.wav",
            "D:\\secret.wav",
        ],
    )
    def test_path_traversal_escapes_rejected(self, unsafe_path: str):
        with pytest.raises(AudioSecurityValidationError):
            AudioSampleMetadata(
                sample_id="utt_unsafe",
                dataset_id="test_ds",
                relative_path=unsafe_path,
                label="genuine",
                sample_rate=16000,
                duration_seconds=2.0,
                num_channels=1,
                file_size_bytes=50000,
                sha256="b" * 64,
            )

    def test_unsupported_audio_extension_rejected(self):
        with pytest.raises(AudioValidationError, match="Unsupported audio file extension"):
            AudioSampleMetadata(
                sample_id="utt_exe",
                dataset_id="test_ds",
                relative_path="malicious/payload.exe",
                label="genuine",
                sample_rate=16000,
                duration_seconds=1.0,
                num_channels=1,
                file_size_bytes=1000,
                sha256="c" * 64,
            )

    @pytest.mark.parametrize(
        "raw_label,expected",
        [
            ("bonafide", "genuine"),
            ("genuine", "genuine"),
            ("real", "genuine"),
            ("human", "genuine"),
            ("0", "genuine"),
            ("spoof", "spoof"),
            ("fake", "spoof"),
            ("synthetic", "spoof"),
            ("cloned", "spoof"),
            ("1", "spoof"),
        ],
    )
    def test_label_normalization(self, raw_label: str, expected: str):
        assert normalize_audio_label(raw_label) == expected

    def test_invalid_label_raises_error(self):
        with pytest.raises(AudioValidationError):
            normalize_audio_label("unknown_alien_speech")

    def test_manifest_exceeding_10gib_rejected(self):
        with pytest.raises(AudioValidationError, match="exceeds the mandatory 10 GiB limit"):
            AudioDatasetManifest(
                dataset_id="oversized_ds",
                total_samples=1,
                total_size_bytes=MAX_DATASET_SIZE_BYTES + 1,
            )

    def test_manifest_atomic_save_and_load(self, tmp_path: Path):
        meta = AudioSampleMetadata(
            sample_id="sample_01",
            dataset_id="kyc_test",
            relative_path="audio/sample_01.wav",
            label="genuine",
            speaker_id="user_123",
            sample_rate=16000,
            duration_seconds=2.5,
            num_channels=1,
            file_size_bytes=80000,
            sha256="d" * 64,
            split="train",
        )
        manifest = AudioDatasetManifest(
            dataset_id="kyc_test",
            samples=[meta],
        )
        out_file = tmp_path / "manifest.json"
        save_manifest(manifest, out_file)
        assert out_file.exists()

        loaded = load_manifest(out_file)
        assert loaded.dataset_id == "kyc_test"
        assert loaded.total_samples == 1
        assert loaded.samples[0].sample_id == "sample_01"
        assert loaded.label_distribution == {"genuine": 1}
        assert loaded.split_distribution == {"train": 1}


# ==============================================================================
# 3. Audio Container & Header Validator
# ==============================================================================
class TestAudioDatasetValidator:
    def test_valid_synthetic_wav_passes(self, tmp_path: Path):
        wav_path = tmp_path / "clean_16k.wav"
        create_synthetic_wav(wav_path, duration_s=1.5, sample_rate=16000, n_channels=1)

        validator = AudioDatasetValidator()
        res = validator.validate_file(wav_path)
        assert res.is_valid is True
        assert res.sample_rate == 16000
        assert res.num_channels == 1
        assert 1.49 <= res.duration_seconds <= 1.51
        assert res.codec == "pcm_s16le"
        assert len(res.sha256_hash) == 64

    def test_missing_file_fails(self, tmp_path: Path):
        validator = AudioDatasetValidator()
        res = validator.validate_file(tmp_path / "non_existent.wav")
        assert res.is_valid is False
        assert "does not exist" in res.error_message

    def test_empty_file_fails(self, tmp_path: Path):
        empty_wav = tmp_path / "empty.wav"
        empty_wav.write_bytes(b"")

        validator = AudioDatasetValidator()
        res = validator.validate_file(empty_wav)
        assert res.is_valid is False
        assert "empty" in res.error_message

    def test_corrupted_wav_header_fails(self, tmp_path: Path):
        corrupt_wav = tmp_path / "corrupt.wav"
        create_corrupt_file(corrupt_wav, b"RIFF\x24\x00\x00\x00NOT_WAVE_HEADER")

        validator = AudioDatasetValidator()
        res = validator.validate_file(corrupt_wav)
        assert res.is_valid is False
        assert "Invalid WAV header" in res.error_message

    def test_duration_below_minimum_fails(self, tmp_path: Path):
        short_wav = tmp_path / "sub_phoneme.wav"
        create_synthetic_wav(short_wav, duration_s=0.2, sample_rate=16000)

        validator = AudioDatasetValidator(min_duration_seconds=0.5)
        res = validator.validate_file(short_wav)
        assert res.is_valid is False
        assert "below minimum threshold" in res.error_message

    def test_duration_above_maximum_fails(self, tmp_path: Path):
        long_wav = tmp_path / "too_long.wav"
        create_synthetic_wav(long_wav, duration_s=3.0, sample_rate=16000)

        validator = AudioDatasetValidator(max_duration_seconds=2.0)
        res = validator.validate_file(long_wav)
        assert res.is_valid is False
        assert "exceeds maximum threshold" in res.error_message

    def test_canonical_sample_rate_enforcement(self, tmp_path: Path):
        wav_44k = tmp_path / "sample_44k.wav"
        create_synthetic_wav(wav_44k, duration_s=1.0, sample_rate=44100)

        validator_strict = AudioDatasetValidator(require_canonical_sample_rate=True)
        res_strict = validator_strict.validate_file(wav_44k)
        assert res_strict.is_valid is False
        assert "does not match required canonical" in res_strict.error_message

        validator_lenient = AudioDatasetValidator(require_canonical_sample_rate=False)
        res_lenient = validator_lenient.validate_file(wav_44k)
        assert res_lenient.is_valid is True
        assert res_lenient.sample_rate == 44100


# ==============================================================================
# 4. Audio Inventory and Duplicate Hash Detection
# ==============================================================================
class TestAudioDatasetInventory:
    def test_inventory_directory_scan_and_deduplication(self, tmp_path: Path):
        # Create 3 unique files and 1 duplicate file
        wav1 = create_synthetic_wav(tmp_path / "genuine" / "spk1_01.wav", frequency=440.0)
        wav2 = create_synthetic_wav(tmp_path / "genuine" / "spk1_02.wav", frequency=880.0)
        wav3 = create_synthetic_wav(tmp_path / "spoof" / "spk2_01.wav", frequency=1200.0)
        # Duplicate of wav1
        wav_dup = tmp_path / "spoof" / "duplicate_of_spk1.wav"
        wav_dup.write_bytes(wav1.read_bytes())

        inventory = AudioDatasetInventory()
        report = inventory.scan_directory(tmp_path, dataset_id="test_inv")

        assert report.total_audio_files == 4
        assert report.total_size_bytes > 0
        assert report.is_size_compliant is True
        assert report.genuine_count == 2
        assert report.spoof_count == 2
        assert report.duplicate_hash_count == 1
        assert len(list(report.duplicate_groups.values())[0]) == 2

    def test_inventory_manifest_reconciliation(self, tmp_path: Path):
        wav1 = create_synthetic_wav(tmp_path / "audio_01.wav")
        wav_unmanifested = create_synthetic_wav(tmp_path / "extra_audio.wav")

        meta = AudioSampleMetadata(
            sample_id="audio_01",
            dataset_id="rec_ds",
            relative_path="audio_01.wav",
            label="genuine",
            sample_rate=16000,
            duration_seconds=1.0,
            num_channels=1,
            file_size_bytes=wav1.stat().st_size,
            sha256=compute_audio_sha256(wav1),
        )
        meta_missing = AudioSampleMetadata(
            sample_id="ghost_audio",
            dataset_id="rec_ds",
            relative_path="ghost_audio.wav",
            label="genuine",
            sample_rate=16000,
            duration_seconds=1.0,
            num_channels=1,
            file_size_bytes=1000,
            sha256="e" * 64,
        )
        manifest = AudioDatasetManifest(
            dataset_id="rec_ds",
            samples=[meta, meta_missing],
        )

        inventory = AudioDatasetInventory()
        report = inventory.scan_directory(tmp_path, dataset_id="rec_ds", manifest=manifest)

        assert "ghost_audio.wav" in report.missing_manifest_files
        assert "extra_audio.wav" in report.unmanifested_files

    def test_inventory_quota_violation_flagged(self, tmp_path: Path):
        wav = create_synthetic_wav(tmp_path / "audio.wav")
        # Initialize inventory with 10 bytes quota
        inventory = AudioDatasetInventory(max_allowed_bytes=10)
        report = inventory.scan_directory(tmp_path)
        assert report.is_size_compliant is False


# ==============================================================================
# 5. Voice Activity Detection (VAD)
# ==============================================================================
class TestVoiceActivityDetector:
    def test_is_silent_on_zero_signal(self):
        vad = VoiceActivityDetector()
        zero_signal = np.zeros(16000, dtype=np.float32)
        assert vad.is_silent(zero_signal) is True

    def test_detect_speech_on_tone_with_silence_padding(self):
        sample_rate = 16000
        # 0.5s silence + 1.0s sine wave + 0.5s silence = 2.0s total
        silence_lead = np.zeros(int(0.5 * sample_rate), dtype=np.float32)
        tone_time = np.linspace(0, 1.0, int(1.0 * sample_rate), endpoint=False)
        tone = 0.6 * np.sin(2 * np.pi * 300 * tone_time).astype(np.float32)
        silence_trail = np.zeros(int(0.5 * sample_rate), dtype=np.float32)

        audio = np.concatenate([silence_lead, tone, silence_trail])
        vad = VoiceActivityDetector()

        assert vad.is_silent(audio) is False

        intervals = vad.extract_speech_intervals(audio, sample_rate)
        assert len(intervals) >= 1
        first_seg = intervals[0]
        # Active segment should be around [0.5s, 1.5s]
        assert 0.45 <= first_seg.start_second <= 0.55
        assert 1.45 <= first_seg.end_second <= 1.55

    def test_trim_silence_reduces_length(self):
        sample_rate = 16000
        silence_lead = np.zeros(int(1.0 * sample_rate), dtype=np.float32)
        tone = 0.5 * np.sin(2 * np.pi * 400 * np.linspace(0, 1.0, int(1.0 * sample_rate))).astype(np.float32)
        silence_trail = np.zeros(int(1.0 * sample_rate), dtype=np.float32)

        audio = np.concatenate([silence_lead, tone, silence_trail])
        vad = VoiceActivityDetector()
        trimmed = vad.trim_silence(audio, sample_rate)

        assert len(trimmed) < len(audio)
        # Should be roughly 1 second of speech remaining
        assert 0.9 * sample_rate <= len(trimmed) <= 1.2 * sample_rate

    def test_load_wav_as_float32(self, tmp_path: Path):
        wav_file = tmp_path / "test_float.wav"
        create_synthetic_wav(wav_file, duration_s=1.0, sample_rate=16000, amplitude=0.5)

        data, sr = load_wav_as_float32(wav_file)
        assert sr == 16000
        assert data.dtype == np.float32
        assert -1.0 <= np.min(data) <= 0.0
        assert 0.0 <= np.max(data) <= 1.0


# ==============================================================================
# 6. Speaker-Disjoint Splitting & Leakage Verification
# ==============================================================================
class TestAudioDatasetSplitter:
    def _create_mock_samples(self, speaker_counts: dict[str, int]) -> List[AudioSampleMetadata]:
        samples: List[AudioSampleMetadata] = []
        for spk, count in speaker_counts.items():
            for i in range(count):
                label = "genuine" if i % 2 == 0 else "spoof"
                samples.append(
                    AudioSampleMetadata(
                        sample_id=f"{spk}_sample_{i:03d}",
                        dataset_id="test_split",
                        relative_path=f"{spk}/{spk}_{i:03d}.wav",
                        label=label,
                        speaker_id=spk,
                        sample_rate=16000,
                        duration_seconds=2.0,
                        num_channels=1,
                        file_size_bytes=64000,
                        sha256="f" * 64,
                    )
                )
        return samples

    def test_speaker_disjoint_allocation(self):
        # 10 speakers with 10 samples each (100 total samples)
        spk_map = {f"spk_{i:02d}": 10 for i in range(10)}
        samples = self._create_mock_samples(spk_map)

        splitter = AudioDatasetSplitter(AudioSplitPlan(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42))
        res = splitter.split(samples)

        assert len(res.train_samples) > 0
        assert len(res.val_samples) > 0
        assert len(res.test_samples) > 0
        assert len(res.train_samples) + len(res.val_samples) + len(res.test_samples) == 100

        # Assert zero speaker overlap
        train_spks = {s.speaker_id for s in res.train_samples}
        val_spks = {s.speaker_id for s in res.val_samples}
        test_spks = {s.speaker_id for s in res.test_samples}

        assert len(train_spks.intersection(val_spks)) == 0
        assert len(train_spks.intersection(test_spks)) == 0
        assert len(val_spks.intersection(test_spks)) == 0

        # Run verify_speaker_disjointness
        verify_speaker_disjointness(res.train_samples, res.val_samples, res.test_samples)

    def test_leakage_detector_raises_error(self):
        samples_train = self._create_mock_samples({"spk_leaked": 3, "spk_safe_1": 3})
        samples_val = self._create_mock_samples({"spk_safe_2": 3})
        samples_test = self._create_mock_samples({"spk_leaked": 2, "spk_safe_3": 3})

        with pytest.raises(AudioLeakageError, match="Speaker identity leakage between Train and Test"):
            verify_speaker_disjointness(samples_train, samples_val, samples_test)


# ==============================================================================
# 7. Audio Acquisition Safety & Dry-Run Planning
# ==============================================================================
class TestAudioDatasetAcquisitionSafety:
    def test_candidate_dataset_dry_run_planning(self, tmp_path: Path):
        acq = AudioDatasetAcquisitionManager(tmp_path)

        # 1. ASVspoof 2019 LA plan
        la_plan = acq.plan_acquisition("asvspoof2019_la")
        assert la_plan.dataset_id == "asvspoof2019_la"
        assert la_plan.is_size_compliant is True
        assert la_plan.expected_size_bytes < MAX_DATASET_SIZE_BYTES
        assert la_plan.access_status == "PLANNED_COMPLIANT"

        # 2. WaveFake plan
        wf_plan = acq.plan_acquisition("wavefake")
        assert wf_plan.dataset_id == "wavefake"
        assert wf_plan.is_size_compliant is True
        assert wf_plan.access_status == "PLANNED_COMPLIANT"

        # 3. ASVspoof 2021 DF plan (exceeds limit)
        df_plan = acq.plan_acquisition("asvspoof2021_df")
        assert df_plan.dataset_id == "asvspoof2021_df"
        assert df_plan.is_size_compliant is False
        assert df_plan.access_status == "REJECTED_EXCEEDS_QUOTA"

    @pytest.mark.parametrize(
        "unsafe_url",
        [
            "http://localhost:8000/audio.zip",
            "http://127.0.0.1:8080/audio.zip",
            "http://192.168.1.10/audio.zip",
            "http://10.0.0.1/audio.zip",
            "http://169.254.169.254/latest/meta-data/",
            "ftp://files.example.com/audio.zip",
            "file:///etc/passwd",
        ],
    )
    def test_ssrf_and_protocol_defense(self, tmp_path: Path, unsafe_url: str):
        acq = AudioDatasetAcquisitionManager(tmp_path)
        with pytest.raises(AudioSecurityValidationError):
            acq.validate_url_security(unsafe_url)

    def test_pre_download_expected_size_limit_rejection(self, tmp_path: Path):
        acq = AudioDatasetAcquisitionManager(tmp_path, max_dataset_size_bytes=1000)
        res = AudioDownloadResource(
            url="https://legitimate-source.org/audio.zip",
            relative_dest_path="audio.zip",
            expected_size_bytes=1001,
        )
        with pytest.raises(AudioDatasetSizeLimitExceededError):
            acq.acquire_resource(res, tmp_path, cumulative_bytes_so_far=0)


# ==============================================================================
# 8. Command-Line Manifest Generation Utility
# ==============================================================================
class TestAudioManifestCLI:
    def test_build_audio_manifest_end_to_end(self, tmp_path: Path):
        ds_dir = tmp_path / "raw_audio"
        # Create 6 synthetic audio files across 3 speakers
        create_synthetic_wav(ds_dir / "spk_A" / "spk_A_01.wav", duration_s=1.0)
        create_synthetic_wav(ds_dir / "spk_A" / "spk_A_02.wav", duration_s=1.0)
        create_synthetic_wav(ds_dir / "spk_B" / "spk_B_01.wav", duration_s=1.0)
        create_synthetic_wav(ds_dir / "spk_B" / "spk_B_02.wav", duration_s=1.0)
        create_synthetic_wav(ds_dir / "spk_C" / "spk_C_01.wav", duration_s=1.0)
        create_synthetic_wav(ds_dir / "spk_C" / "spk_C_02.wav", duration_s=1.0)

        out_manifest = tmp_path / "manifest.json"

        manifest = build_audio_manifest(
            dataset_dir=ds_dir,
            dataset_id="test_cli_dataset",
            output_manifest=out_manifest,
            train_ratio=0.50,
            val_ratio=0.25,
            test_ratio=0.25,
            seed=42,
        )

        assert manifest.total_samples == 6
        assert manifest.dataset_id == "test_cli_dataset"
        assert out_manifest.exists()

        loaded = load_manifest(out_manifest)
        assert loaded.total_samples == 6
        assert len(loaded.split_distribution) >= 2

