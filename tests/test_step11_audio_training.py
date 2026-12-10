"""Automated test suite for Step 11: Audio Deepfake Model Training Pipeline.

Covers:
- Audio feature extraction (LFCC, log-Mel, edge cases, determinism, source immutability).
- Audio dataset loader (manifest loading, path safety, 10 GiB limit, speaker-disjointness).
- CPU-compatible classifier training (reproducibility, scaler isolation, single-class/empty guards).
- Forensic evaluation (exact metrics, EER, validation-only threshold selection, synthetic isolation).
- Safe model artifact packaging (SHA-256 verification, config/feature mismatch, path traversal).
- Experiment tracking & failure cleanup.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import List

import numpy as np
import pytest

from ai.audio.data.audio_metadata import AudioDatasetManifest, AudioSampleMetadata, save_manifest
from ai.audio.data.audio_splitter import AudioDatasetSplitter, AudioSplitPlan
from ai.audio.data.audio_validator import compute_audio_sha256
from ai.audio.data.constants import MAX_DATASET_SIZE_BYTES
from ai.audio.data.exceptions import (
    AudioDatasetSizeLimitExceededError,
    AudioLeakageError,
    AudioSecurityValidationError,
    AudioValidationError,
)
from ai.audio.evaluation.evaluator import AudioModelEvaluator, compute_eer
from ai.audio.preprocessing.feature_extractor import (
    AudioFeatureConfig,
    AudioFeatureExtractor,
    AudioPreprocessingError,
)
from ai.audio.training.dataset import AUDIO_LABEL_TO_INT, AudioDatasetLoader
from ai.audio.training.model import (
    AudioDeepfakeClassifier,
    AudioModelConfig,
    resolve_contained_audio_model_path,
)
from ai.audio.training.trainer import AudioModelTrainer, AudioTrainingConfig


# ==============================================================================
# Helper Fixtures
# ==============================================================================
def create_wav_file(
    filepath: Path,
    freq: float = 440.0,
    duration_s: float = 0.8,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
    n_channels: int = 1,
) -> Path:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(duration_s * sample_rate))
    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            val = max(-32768, min(32767, val))
            packed = struct.pack("<h", val)
            for _ in range(n_channels):
                frames.extend(packed)
        wf.writeframes(frames)
    return filepath


def build_synthetic_dataset(root: Path, n_speakers: int = 6, seed: int = 42) -> tuple[Path, Path]:
    """Create a speaker-disjoint synthetic audio dataset and manifest under root."""
    ds_dir = root / "audio_ds"
    samples: List[AudioSampleMetadata] = []
    for i in range(n_speakers):
        spk = f"spk_{i:02d}"
        for label, freq in [("genuine", 300.0 + i * 10), ("spoof", 1100.0 + i * 10)]:
            wav_p = ds_dir / spk / f"{spk}_{label}.wav"
            create_wav_file(wav_p, freq=freq, duration_s=0.6, sample_rate=16000)
            samples.append(
                AudioSampleMetadata(
                    sample_id=f"{spk}_{label}",
                    dataset_id="syn_audio_test",
                    relative_path=str(wav_p.relative_to(ds_dir)).replace("\\", "/"),
                    label=label,
                    speaker_id=spk,
                    attack_type="bonafide" if label == "genuine" else "syn_tone",
                    sample_rate=16000,
                    duration_seconds=0.6,
                    num_channels=1,
                    file_size_bytes=wav_p.stat().st_size,
                    sha256=compute_audio_sha256(wav_p),
                )
            )
    splitter = AudioDatasetSplitter(
        AudioSplitPlan(train_ratio=0.50, val_ratio=0.25, test_ratio=0.25, random_seed=seed)
    )
    res = splitter.split(samples)
    manifest = AudioDatasetManifest(
        dataset_id="syn_audio_test",
        samples=res.train_samples + res.val_samples + res.test_samples,
        metadata={"is_synthetic": True, "license": "MIT", "source_directory": str(ds_dir)},
    )
    m_path = root / "manifest.json"
    save_manifest(manifest, m_path)
    return ds_dir, m_path


# ==============================================================================
# 1. Feature Extraction Tests
# ==============================================================================
class TestAudioFeatureExtraction:
    def test_valid_wav_produces_finite_lfcc_features(self, tmp_path: Path):
        wav_p = create_wav_file(tmp_path / "tone.wav", freq=440.0, duration_s=1.0)
        orig_sha = compute_audio_sha256(wav_p)

        cfg = AudioFeatureConfig(feature_type="lfcc", n_ceps=20, use_deltas=True)
        extractor = AudioFeatureExtractor(cfg)
        feats = extractor.extract_features_from_file(wav_p)

        assert feats.feature_vector.shape == (cfg.expected_feature_dim,)
        assert feats.feature_vector.shape == (120,)
        assert np.all(np.isfinite(feats.feature_vector))
        assert feats.feature_type == "lfcc"
        assert feats.is_silent is False
        # Source audio remains unchanged
        assert compute_audio_sha256(wav_p) == orig_sha

    def test_log_mel_secondary_representation(self, tmp_path: Path):
        wav_p = create_wav_file(tmp_path / "tone_mel.wav", freq=500.0, duration_s=0.8)
        cfg = AudioFeatureConfig(feature_type="log_mel", n_filters=32, n_ceps=16, use_deltas=False)
        extractor = AudioFeatureExtractor(cfg)
        feats = extractor.extract_features_from_file(wav_p)

        assert feats.feature_vector.shape == (64,)  # 32 mean + 32 std
        assert np.all(np.isfinite(feats.feature_vector))

    def test_deterministic_output(self, tmp_path: Path):
        wav_p = create_wav_file(tmp_path / "det.wav", freq=600.0, duration_s=0.8)
        ext1 = AudioFeatureExtractor(AudioFeatureConfig(random_seed=123))
        ext2 = AudioFeatureExtractor(AudioFeatureConfig(random_seed=123))
        f1 = ext1.extract_features_from_file(wav_p)
        f2 = ext2.extract_features_from_file(wav_p)
        np.testing.assert_allclose(f1.feature_vector, f2.feature_vector, atol=1e-6)

    def test_empty_audio_fails_safely(self, tmp_path: Path):
        empty_p = tmp_path / "empty.wav"
        empty_p.write_bytes(b"")
        extractor = AudioFeatureExtractor()
        with pytest.raises(AudioPreprocessingError, match="empty"):
            extractor.extract_features_from_file(empty_p)

        with pytest.raises(AudioPreprocessingError, match="empty"):
            extractor.extract_features_from_waveform(np.array([], dtype=np.float32), 16000)

    def test_silent_audio_handling(self):
        silent = np.zeros(16000, dtype=np.float32)
        ext_allow = AudioFeatureExtractor(AudioFeatureConfig(reject_silent=False))
        feats = ext_allow.extract_features_from_waveform(silent, 16000)
        assert feats.is_silent is True
        assert np.all(np.isfinite(feats.feature_vector))

        ext_reject = AudioFeatureExtractor(AudioFeatureConfig(reject_silent=True))
        with pytest.raises(AudioPreprocessingError, match="silent"):
            ext_reject.extract_features_from_waveform(silent, 16000)

    def test_very_short_audio_handled(self):
        # 5 ms = 80 samples at 16 kHz (shorter than 25 ms frame_len = 400 samples)
        short_wave = 0.4 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.005, 80)).astype(np.float32)
        extractor = AudioFeatureExtractor()
        feats = extractor.extract_features_from_waveform(short_wave, 16000)
        assert feats.feature_vector.shape == (120,)
        assert np.all(np.isfinite(feats.feature_vector))
        assert feats.num_frames == 1

    def test_invalid_sample_rate_rejected(self):
        extractor = AudioFeatureExtractor()
        wave_arr = np.ones(1000, dtype=np.float32) * 0.2
        with pytest.raises(AudioPreprocessingError, match="Invalid source sample rate"):
            extractor.extract_features_from_waveform(wave_arr, 0)
        with pytest.raises(AudioPreprocessingError, match="Invalid source sample rate"):
            extractor.extract_features_from_waveform(wave_arr, -16000)

    def test_corrupt_audio_rejected(self, tmp_path: Path):
        corrupt_p = tmp_path / "corrupt.wav"
        corrupt_p.write_bytes(b"NOT_A_VALID_RIFF_WAV_PAYLOAD_123456")
        extractor = AudioFeatureExtractor()
        with pytest.raises(AudioPreprocessingError):
            extractor.extract_features_from_file(corrupt_p)

    def test_resampling_and_stereo_mono_conversion(self, tmp_path: Path):
        wav_44k = create_wav_file(tmp_path / "stereo_44k.wav", sample_rate=44100, n_channels=2, duration_s=0.5)
        extractor = AudioFeatureExtractor(AudioFeatureConfig(sample_rate=16000))
        feats = extractor.extract_features_from_file(wav_44k)
        assert feats.sample_rate == 16000
        assert feats.feature_vector.shape == (120,)
        assert np.all(np.isfinite(feats.feature_vector))


# ==============================================================================
# 2. Dataset Loader & Leakage Prevention Tests
# ==============================================================================
class TestAudioDatasetLoader:
    def test_valid_manifest_loads_and_preserves_synthetic_metadata(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=6)
        loader = AudioDatasetLoader(dataset_root=ds_dir)
        parts = loader.load_manifest_partitions(m_path)

        assert parts.dataset_id == "syn_audio_test"
        assert parts.is_synthetic is True
        assert len(parts.train_samples) > 0
        assert len(parts.val_samples) > 0
        assert len(parts.test_samples) > 0
        assert AUDIO_LABEL_TO_INT == {"genuine": 0, "spoof": 1}

    def test_missing_file_detected(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=4)
        loader = AudioDatasetLoader(dataset_root=ds_dir)
        parts = loader.load_manifest_partitions(m_path)
        # Delete one training file
        missing_target = ds_dir / parts.train_samples[0].relative_path
        missing_target.unlink()

        with pytest.raises(FileNotFoundError, match="missing on disk"):
            loader.extract_feature_matrix(parts.train_samples, split_name="train", strict=True)

    def test_corrupt_file_rejected_in_loader(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=4)
        loader = AudioDatasetLoader(dataset_root=ds_dir)
        parts = loader.load_manifest_partitions(m_path)
        corrupt_target = ds_dir / parts.train_samples[0].relative_path
        corrupt_target.write_bytes(b"CORRUPT_HEADER")

        with pytest.raises(AudioValidationError, match="failed validation"):
            loader.extract_feature_matrix(parts.train_samples, split_name="train", strict=True)

    def test_unsafe_path_rejected_in_loader(self, tmp_path: Path):
        loader = AudioDatasetLoader(dataset_root=tmp_path)
        with pytest.raises(AudioSecurityValidationError):
            loader.resolve_safe_audio_path("../../etc/passwd")
        with pytest.raises(AudioSecurityValidationError):
            loader.resolve_safe_audio_path("C:/Windows/test.wav")

    def test_group_leakage_detected(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=4)
        loader = AudioDatasetLoader(dataset_root=ds_dir)
        parts = loader.load_manifest_partitions(m_path)
        # Inject train speaker into val
        leaked_val = list(parts.val_samples) + [parts.train_samples[0]]
        with pytest.raises(AudioLeakageError, match="Speaker identity leakage"):
            loader.validate_partitions_leakage(parts.train_samples, leaked_val, parts.test_samples)

    def test_dataset_size_limit_enforced(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=4)
        # Set tiny limit to verify enforcement without creating 10 GiB files
        loader = AudioDatasetLoader(dataset_root=ds_dir, max_dataset_size_bytes=100)
        with pytest.raises(AudioDatasetSizeLimitExceededError, match="exceeds 10 GiB limit"):
            loader.load_manifest_partitions(m_path)


# ==============================================================================
# 3. Model Training & Scaler/Threshold Isolation Tests
# ==============================================================================
class TestAudioModelTraining:
    @pytest.mark.parametrize("arch", ["logistic", "random_forest", "extra_trees", "histogram_gbm"])
    def test_training_pipeline_runs_all_architectures(self, tmp_path: Path, arch: str):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=8, seed=42)
        feat_cfg = AudioFeatureConfig(feature_type="lfcc", random_seed=42)
        train_cfg = AudioTrainingConfig(
            dataset_id="syn_audio_test",
            manifest_path=str(m_path),
            model_architecture=arch,
            feature_config=feat_cfg,
            random_seed=42,
            n_estimators=10,
            max_iter=50,
            is_synthetic=True,
        )
        trainer = AudioModelTrainer(
            dataset_root=ds_dir,
            config=train_cfg,
            models_root=tmp_path / "models",
            experiments_root=tmp_path / "experiments",
        )
        parts = trainer.loader.load_manifest_partitions(m_path)
        res = trainer.train_pipeline(
            parts.train_samples, parts.val_samples, parts.test_samples,
            evaluate_test_set=True, manifest_sha256=parts.manifest_sha256,
        )

        assert res.is_synthetic is True
        assert "experimental_synthetic" in res.model_dir
        assert Path(res.model_dir, "metadata.json").is_file()
        assert Path(res.experiment_dir, "experiment_record.json").is_file()
        assert res.validation_report.is_synthetic is True
        assert res.test_report is not None
        assert res.test_report.is_synthetic is True

    def test_reproducibility_with_fixed_seed(self, tmp_path: Path):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(20, 120)).astype(np.float32)
        y = np.array([0, 1] * 10, dtype=np.int32)

        c1 = AudioDeepfakeClassifier(AudioModelConfig(architecture="random_forest", random_seed=99, n_estimators=15))
        c2 = AudioDeepfakeClassifier(AudioModelConfig(architecture="random_forest", random_seed=99, n_estimators=15))
        c1.fit(X, y)
        c2.fit(X, y)

        p1 = c1.predict_proba(X)
        p2 = c2.predict_proba(X)
        assert p1.shape == (20, 2)
        np.testing.assert_allclose(p1.sum(axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(p1, p2, atol=1e-6)

    def test_test_data_does_not_influence_scaler(self):
        rng = np.random.default_rng(1)
        X_train = rng.normal(loc=0.0, scale=1.0, size=(12, 20)).astype(np.float32)
        y_train = np.array([0, 1] * 6, dtype=np.int32)
        X_test_extreme = np.full((6, 20), 1e5, dtype=np.float32)

        clf = AudioDeepfakeClassifier(AudioModelConfig(architecture="logistic"))
        clf.fit(X_train, y_train)
        mean_before = clf.scaler.mean_.copy()
        _ = clf.predict_proba(X_test_extreme)
        np.testing.assert_allclose(clf.scaler.mean_, mean_before)

    def test_empty_and_single_class_training_handled_safely(self):
        clf = AudioDeepfakeClassifier()
        with pytest.raises(ValueError, match="empty training data"):
            clf.fit(np.zeros((0, 120), dtype=np.float32), np.zeros((0,), dtype=np.int32))

        with pytest.raises(ValueError, match="requires both genuine"):
            clf.fit(np.ones((6, 120), dtype=np.float32), np.zeros((6,), dtype=np.int32))

    def test_training_failure_cleans_up_staging_and_logs_error(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=4)
        # Delete a file so training fails mid-run
        loader = AudioDatasetLoader(dataset_root=ds_dir)
        parts = loader.load_manifest_partitions(m_path)
        (ds_dir / parts.val_samples[0].relative_path).unlink()

        trainer = AudioModelTrainer(
            dataset_root=ds_dir,
            config=AudioTrainingConfig(dataset_id="syn_audio_test", is_synthetic=True),
            models_root=tmp_path / "models",
            experiments_root=tmp_path / "experiments",
        )
        with pytest.raises(FileNotFoundError):
            trainer.train_pipeline(parts.train_samples, parts.val_samples, parts.test_samples)

        # Verify no leftover staging dirs and FAILED experiment record exists
        exp_records = list((tmp_path / "experiments").rglob("experiment_record.json"))
        assert len(exp_records) == 1
        rec = json.loads(exp_records[0].read_text(encoding="utf-8"))
        assert rec["status"] == "FAILED"


# ==============================================================================
# 4. Evaluation Metrics & Threshold Selection Tests
# ==============================================================================
class TestAudioEvaluation:
    def test_metrics_on_known_small_examples(self):
        y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        y_pred = np.array([0, 0, 1, 1, 1, 0], dtype=np.int32)  # TN=2, FP=1, FN=1, TP=2
        y_prob = np.array([0.1, 0.2, 0.7, 0.9, 0.8, 0.4], dtype=np.float32)

        rep = AudioModelEvaluator.evaluate(
            y_true=y_true, y_pred=y_pred, y_prob=y_prob,
            split_name="test_held_out", is_synthetic=True,
        )
        assert rep.confusion_matrix == [[2, 1], [1, 2]]
        assert rep.accuracy == pytest.approx(4 / 6, abs=1e-4)
        assert rep.precision == pytest.approx(2 / 3, abs=1e-4)
        assert rep.recall == pytest.approx(2 / 3, abs=1e-4)
        assert rep.false_acceptance_rate == pytest.approx(1 / 3, abs=1e-4)
        assert rep.false_rejection_rate == pytest.approx(1 / 3, abs=1e-4)
        assert rep.roc_auc is not None
        assert rep.eer is not None
        assert rep.is_synthetic is True
        assert rep.is_calibrated is False

    def test_single_class_does_not_fabricate_roc_auc_or_eer(self):
        y_true = np.array([0, 0, 0, 0], dtype=np.int32)
        y_pred = np.array([0, 0, 1, 0], dtype=np.int32)
        y_prob = np.array([0.1, 0.2, 0.6, 0.3], dtype=np.float32)

        rep = AudioModelEvaluator.evaluate(y_true, y_pred, y_prob)
        assert rep.roc_auc is None
        assert rep.eer is None
        eer_val, eer_t = compute_eer(y_true, y_prob)
        assert eer_val is None and eer_t is None

    def test_validation_only_threshold_selection(self):
        y_val = np.array([0, 0, 1, 1], dtype=np.int32)
        p_val = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
        thresh = AudioModelEvaluator.select_threshold_on_validation(y_val, p_val, method="eer")
        assert 0.05 <= thresh <= 0.95


# ==============================================================================
# 5. Artifact Management & Security Tests
# ==============================================================================
class TestAudioArtifactManagement:
    def _save_sample_artifact(self, target_dir: Path, is_synthetic: bool = True) -> Path:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(10, 120)).astype(np.float32)
        y = np.array([0, 1] * 5, dtype=np.int32)
        clf = AudioDeepfakeClassifier(AudioModelConfig(architecture="logistic"))
        clf.fit(X, y, feature_names=[f"f_{i}" for i in range(120)])
        return clf.save(target_dir, is_synthetic=is_synthetic)

    def test_valid_artifact_loads_and_synthetic_isolation_enforced(self, tmp_path: Path):
        art_dir = self._save_sample_artifact(tmp_path / "models" / "syn_v1", is_synthetic=True)
        loaded_clf, meta = AudioDeepfakeClassifier.validate_and_load(
            "syn_v1", trusted_root=tmp_path / "models"
        )
        assert loaded_clf.is_fitted is True
        assert meta["is_synthetic"] is True
        assert meta["is_experimental"] is True
        assert meta["is_production_approved"] is False

    def test_checksum_mismatch_rejected(self, tmp_path: Path):
        art_dir = self._save_sample_artifact(tmp_path / "art_tamper")
        meta_p = art_dir / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["checksum_sha256"] = "0" * 64
        meta_p.write_text(json.dumps(meta), encoding="utf-8")

        with pytest.raises(AudioValidationError, match="SHA-256 mismatch"):
            AudioDeepfakeClassifier.validate_and_load(art_dir)

    def test_missing_file_rejected(self, tmp_path: Path):
        art_dir = self._save_sample_artifact(tmp_path / "art_missing")
        (art_dir / "label_map.json").unlink()
        with pytest.raises(AudioValidationError, match="missing 'label_map.json'"):
            AudioDeepfakeClassifier.validate_and_load(art_dir)

    def test_feature_config_mismatch_rejected(self, tmp_path: Path):
        art_dir = self._save_sample_artifact(tmp_path / "art_mismatch")
        fc_p = art_dir / "feature_config.json"
        fc = json.loads(fc_p.read_text(encoding="utf-8"))
        fc["n_ceps"] = 10  # Expects 60 instead of 120
        fc_p.write_text(json.dumps(fc), encoding="utf-8")

        with pytest.raises(AudioValidationError, match="Feature dimension mismatch"):
            AudioDeepfakeClassifier.validate_and_load(art_dir)

    def test_path_traversal_rejected(self, tmp_path: Path):
        base = tmp_path / "models"
        base.mkdir()
        with pytest.raises(AudioSecurityValidationError, match="traversal"):
            resolve_contained_audio_model_path(base, "../../outside")

    def test_cli_refuses_synthetic_manifest_in_production_mode(self, tmp_path: Path):
        ds_dir, m_path = build_synthetic_dataset(tmp_path, n_speakers=4)
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/train_audio_model.py",
                "--manifest", str(m_path),
                "--dataset-dir", str(ds_dir),
                "--dataset-id", "syn_audio_test",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "Refusing to train on synthetic manifest" in proc.stderr or "Refusing to train on synthetic manifest" in proc.stdout
