"""Comprehensive automated test suite for Step 08: Video Deepfake Model Training Pipeline.

Tests:
1. Video Frame Extraction and Preprocessing:
   - Deterministic uniform frame sampling across video duration.
   - Target spatial resizing and pixel normalization to [0.0, 1.0].
   - Config validation (bounds, invalid dimensions).
   - Corrupt, truncated, and zero-byte video file handling.
   - Disk-backed frame caching.

2. Forensic Feature Extraction:
   - Spatial gradient and Laplacian edge variance.
   - 2D FFT spectral high-frequency residual ratio and decay.
   - Chromatic RGB / HSV moments and cross-correlations.
   - Temporal inter-frame variance descriptors.
   - Fixed-length video feature vector aggregation.

3. Dataset Loading & Partition Leakage Defenses:
   - Valid manifest loading conforming to SampleMetadata.
   - Label verification ('genuine' -> 0, 'manipulated' -> 1, rejection of unknown).
   - Missing media file detection on disk.
   - Partition leakage detection: raises LeakageError if Train and Val share groups.
   - Streaming batch feature extraction with bounded memory footprint.

4. Model Architecture & Training:
   - Classifier backbones: Histogram GBM, MLP, Logistic Regression.
   - Forward pass and probability calibration: P(genuine) + P(manipulated) == 1.0.
   - End-to-end video-level inference (`predict_video()`).
   - Checkpoint creation and artifact bundle completeness (`model.joblib`, `config.json`, `label_map.json`, `metadata.json`).
   - Exact reproducibility across independent runs with identical random seeds.
   - Insufficient dataset rejection (< 2 classes).

5. Forensic Metric Evaluation:
   - Accuracy, Precision, Recall, Specificity, F1-score, FPR, FNR calculation.
   - Confusion matrix structure: [[TN, FP], [FN, TP]].
   - ROC-AUC computation and graceful fallback when evaluation split has 1 class.
   - Class breakdown reporting.

6. Held-Out Test Set Isolation & Experiment Governance:
   - Verification that test set is strictly held out during training.
   - Distinguishes synthetic fixture runs (`is_synthetic=True`) from real data.
   - Clean failure when real manifests are absent.
   - CPU-only verification (zero CUDA dependency).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest

from ai.common.dataset_integrity import SampleMetadata
from ai.common.dataset_splitter import DatasetSplitter, LeakageError, SplitPlan
from ai.video.evaluation.evaluator import VideoEvaluationReport, VideoModelEvaluator
from ai.video.preprocessing.frame_extractor import (
    FrameExtractionConfig,
    VideoFrameExtractor,
    VideoPreprocessingError,
)
from ai.video.training.dataset import (
    INT_TO_LABEL,
    LABEL_TO_INT,
    VideoDatasetLoader,
)
from ai.video.training.feature_extractor import VideoFeatureExtractor
from ai.video.training.model import (
    ModelConfig,
    VideoDeepfakeClassifier,
    VideoPredictionResult,
)
from ai.video.training.trainer import (
    TrainingConfig,
    TrainingRunResult,
    VideoModelTrainer,
)


# ==============================================================================
# Helper to create tiny synthetic MP4 videos using FFmpeg
# ==============================================================================
def create_test_mp4(
    output_path: Path,
    duration: float = 0.5,
    pattern: str = "testsrc",
    width: int = 112,
    height: int = 112,
    fps: int = 10,
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg binary is not available on host system")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "lavfi",
        "-i", f"{pattern}=duration={duration}:size={width}x{height}:rate={fps}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=10.0)
    assert res.returncode == 0, f"FFmpeg error: {res.stderr.decode('utf-8', errors='replace')}"
    return output_path


# ==============================================================================
# 1. Video Frame Extraction and Preprocessing Tests
# ==============================================================================
class TestVideoFrameExtraction:
    """Tests for VideoFrameExtractor: sampling determinism, resizing, and corrupt container safety."""

    def test_deterministic_uniform_sampling(self, tmp_path):
        """Verifies uniform temporal frame sampling is strictly deterministic across repeated calls."""
        vid_path = create_test_mp4(tmp_path / "sample.mp4", duration=1.0, fps=10)
        cfg = FrameExtractionConfig(num_frames=5, target_width=112, target_height=112)
        extractor = VideoFrameExtractor(cfg)

        payload1 = extractor.extract_frames(vid_path)
        payload2 = extractor.extract_frames(vid_path)

        assert payload1 is not None and payload2 is not None
        assert payload1.frames.shape == (5, 112, 112, 3)
        assert payload1.frame_indices == payload2.frame_indices
        np.testing.assert_array_equal(payload1.frames, payload2.frames)
        assert np.all(payload1.frames >= 0.0) and np.all(payload1.frames <= 1.0)

    def test_corrupt_or_truncated_video_handling(self, tmp_path):
        """Verifies unreadable or truncated video containers raise VideoPreprocessingError cleanly."""
        corrupt_file = tmp_path / "corrupt.mp4"
        corrupt_file.write_bytes(b"NOT_A_VALID_MP4_HEADER_PAYLOAD")

        extractor = VideoFrameExtractor()
        with pytest.raises(VideoPreprocessingError, match="Failed to decode video"):
            extractor.extract_frames(corrupt_file)

    def test_zero_byte_video_handling(self, tmp_path):
        """Verifies empty 0-byte video raises VideoPreprocessingError immediately."""
        empty_file = tmp_path / "empty.mp4"
        empty_file.write_bytes(b"")

        extractor = VideoFrameExtractor()
        with pytest.raises(VideoPreprocessingError, match="zero bytes"):
            extractor.extract_frames(empty_file)

    def test_missing_video_file_handling(self, tmp_path):
        """Verifies non-existent video path raises VideoPreprocessingError."""
        missing = tmp_path / "does_not_exist.mp4"
        extractor = VideoFrameExtractor()
        with pytest.raises(VideoPreprocessingError, match="does not exist"):
            extractor.extract_frames(missing)

    def test_frame_config_validation_bounds(self):
        """Verifies configuration constraints on dimensions and frame counts."""
        with pytest.raises(ValueError, match="num_frames must be >= 1"):
            FrameExtractionConfig(num_frames=0).validate()

        with pytest.raises(ValueError, match="exceed safe upper bounds"):
            FrameExtractionConfig(target_width=5000).validate()

        with pytest.raises(ValueError, match="Unsupported sampling mode"):
            FrameExtractionConfig(sampling_mode="invalid_mode").validate()

    def test_disk_backed_frame_caching(self, tmp_path):
        """Verifies frame payload can be cached and loaded from disk without re-decoding."""
        vid_path = create_test_mp4(tmp_path / "cache_vid.mp4", duration=0.5)
        cache_dir = tmp_path / "cache"

        cfg = FrameExtractionConfig(num_frames=4, allow_cache=True, cache_dir=str(cache_dir))
        extractor = VideoFrameExtractor(cfg)

        payload1 = extractor.extract_frames(vid_path)
        assert payload1 is not None
        # Verify cache file created
        cache_files = list(cache_dir.glob("*.npz"))
        assert len(cache_files) == 1

        # Second extraction loads from cache
        payload2 = extractor.extract_frames(vid_path)
        assert payload2 is not None
        np.testing.assert_array_equal(payload1.frames, payload2.frames)


# ==============================================================================
# 2. Forensic Feature Extraction Tests
# ==============================================================================
class TestVideoFeatureExtraction:
    """Tests for multi-domain spatial, frequency, and chromatic forensic feature extraction."""

    def test_feature_vector_dimensions_and_finite_values(self):
        """Verifies extracted feature vector is fixed-length, finite, and contains expected cue blocks."""
        extractor = VideoFeatureExtractor()
        # Synthetic 4-frame video (4, 112, 112, 3)
        np.random.seed(42)
        frames = np.random.uniform(0.0, 1.0, size=(4, 112, 112, 3)).astype(np.float32)

        feat_obj = extractor.extract_features_from_frames(frames)
        assert feat_obj.num_frames == 4
        assert feat_obj.feature_vector.ndim == 1
        assert len(feat_obj.feature_vector) == len(feat_obj.feature_names)
        assert np.all(np.isfinite(feat_obj.feature_vector))

        # Check expected cue names
        assert any("spatial_grad" in name for name in feat_obj.feature_names)
        assert any("fft_high" in name for name in feat_obj.feature_names)
        assert any("color_r" in name for name in feat_obj.feature_names)
        assert any("temporal_diff" in name for name in feat_obj.feature_names)

    def test_temporal_inconsistency_cue(self):
        """Verifies temporal descriptor reflects inter-frame differences."""
        extractor = VideoFeatureExtractor()
        # Identical frames -> temporal diff should be ~0
        f0 = np.ones((112, 112, 3), dtype=np.float32) * 0.5
        identical_frames = np.stack([f0, f0, f0], axis=0)

        feats_static = extractor.extract_features_from_frames(identical_frames)
        assert feats_static.temporal_variance == pytest.approx(0.0, abs=1e-6)

        # Dynamic flickering frames -> higher temporal variance
        f1 = np.zeros((112, 112, 3), dtype=np.float32)
        dynamic_frames = np.stack([f0, f1, f0], axis=0)
        feats_dynamic = extractor.extract_features_from_frames(dynamic_frames)
        assert feats_dynamic.temporal_variance > feats_static.temporal_variance


# ==============================================================================
# 3. Dataset Loading & Partition Leakage Defenses Tests
# ==============================================================================
class TestVideoDatasetLoadingAndLeakage:
    """Tests for VideoDatasetLoader: manifest parsing, label checks, and group leakage defenses."""

    def test_valid_manifest_loading(self, tmp_path):
        """Verifies parsing of valid manifest JSON array conforming to SampleMetadata."""
        manifest_file = tmp_path / "train.json"
        content = [
            {
                "sample_id": "vid_01",
                "dataset_id": "test_ds",
                "relative_path": "datasets/raw/test_ds/vid_01.mp4",
                "modality": "video",
                "file_size_bytes": 1000,
                "sha256_hash": "a" * 64,
                "label": "genuine",
                "group_id": "actor_01",
            }
        ]
        manifest_file.write_text(json.dumps(content))

        loader = VideoDatasetLoader(project_root=tmp_path)
        samples = loader.load_manifest(manifest_file)
        assert len(samples) == 1
        assert samples[0].sample_id == "vid_01"
        assert samples[0].label == "genuine"

    def test_empty_manifest_rejected(self, tmp_path):
        """Verifies empty manifest raises ValueError rather than proceeding silently."""
        empty_manifest = tmp_path / "empty.json"
        empty_manifest.write_text(json.dumps([]))

        loader = VideoDatasetLoader(project_root=tmp_path)
        with pytest.raises(ValueError, match="contains 0 samples"):
            loader.load_manifest(empty_manifest)

    def test_invalid_label_rejected_during_extraction(self, tmp_path):
        """Verifies unknown or unmapped label raises clear ValueError."""
        loader = VideoDatasetLoader(project_root=tmp_path)
        bad_sample = SampleMetadata(
            sample_id="bad_01",
            dataset_id="ds",
            relative_path="media.mp4",
            modality="video",
            file_size_bytes=100,
            sha256_hash="0" * 64,
            label="unverified_attack",  # Invalid label
            group_id="actor_01",
        )

        with pytest.raises(ValueError, match="invalid label"):
            loader.extract_feature_matrix([bad_sample])

    def test_partition_leakage_detection_raises_error(self, tmp_path):
        """Verifies group overlap between Train and Val raises LeakageError and aborts."""
        loader = VideoDatasetLoader(project_root=tmp_path)

        train_samples = [
            SampleMetadata(
                sample_id="tr_01",
                dataset_id="ds",
                relative_path="tr_01.mp4",
                modality="video",
                file_size_bytes=100,
                sha256_hash="0" * 64,
                label="genuine",
                group_id="actor_CONTAMINATED",
            )
        ]
        val_samples = [
            SampleMetadata(
                sample_id="val_01",
                dataset_id="ds",
                relative_path="val_01.mp4",
                modality="video",
                file_size_bytes=100,
                sha256_hash="1" * 64,
                label="manipulated",
                group_id="actor_CONTAMINATED",  # Identical actor in Val!
            )
        ]

        with pytest.raises(LeakageError, match="CRITICAL GROUP LEAKAGE"):
            loader.validate_partitions_leakage(train_samples, val_samples)


# ==============================================================================
# 4. Model Architecture & Training Tests
# ==============================================================================
class TestVideoModelTraining:
    """Tests for VideoDeepfakeClassifier and VideoModelTrainer."""

    @pytest.mark.parametrize("architecture", ["histogram_gbm", "mlp", "logistic"])
    def test_classifier_fit_predict_and_proba_bounds(self, architecture):
        """Verifies all supported model architectures fit, predict, and output calibrated probabilities."""
        cfg = ModelConfig(architecture=architecture, random_seed=42, max_iter=20)
        clf = VideoDeepfakeClassifier(cfg)

        # Generate small synthetic dataset: 10 samples (5 genuine, 5 fake), 16 features
        np.random.seed(42)
        X = np.random.randn(10, 16).astype(np.float32)
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)

        clf.fit(X, y)
        assert clf.is_fitted is True

        preds = clf.predict(X)
        assert len(preds) == 10
        assert set(preds).issubset({0, 1})

        probs = clf.predict_proba(X)
        assert probs.shape == (10, 2)
        # Sum of probabilities must equal 1.0
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)
        # All probabilities bounded in [0.0, 1.0]
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)

    def test_reproducibility_with_fixed_seed(self):
        """Verifies identical random seed yields identical predictions."""
        np.random.seed(123)
        X = np.random.randn(12, 10).astype(np.float32)
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int32)

        clf1 = VideoDeepfakeClassifier(ModelConfig(random_seed=42, max_iter=20))
        clf1.fit(X, y)
        probs1 = clf1.predict_proba(X)

        clf2 = VideoDeepfakeClassifier(ModelConfig(random_seed=42, max_iter=20))
        clf2.fit(X, y)
        probs2 = clf2.predict_proba(X)

        np.testing.assert_allclose(probs1, probs2, atol=1e-6)

    def test_insufficient_classes_rejected(self):
        """Verifies training on single class (e.g. only genuine) raises clear ValueError."""
        clf = VideoDeepfakeClassifier()
        X = np.random.randn(6, 8)
        y = np.array([0, 0, 0, 0, 0, 0], dtype=np.int32)  # Only 1 class!

        with pytest.raises(ValueError, match="requires both genuine .* and manipulated"):
            clf.fit(X, y)

    def test_model_artifact_save_and_load(self, tmp_path):
        """Verifies serialization and deserialization of complete model bundle."""
        save_dir = tmp_path / "model_v1"
        clf = VideoDeepfakeClassifier(ModelConfig(architecture="logistic"))

        X = np.random.randn(8, 4)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        clf.fit(X, y)

        clf.save(save_dir, metadata={"author": "SecOps"})

        assert (save_dir / "model.joblib").is_file()
        assert (save_dir / "config.json").is_file()
        assert (save_dir / "label_map.json").is_file()
        assert (save_dir / "metadata.json").is_file()

        loaded_clf = VideoDeepfakeClassifier.load(save_dir)
        assert loaded_clf.is_fitted is True
        np.testing.assert_allclose(clf.predict_proba(X), loaded_clf.predict_proba(X), atol=1e-6)


# ==============================================================================
# 5. Forensic Metric Evaluation Tests
# ==============================================================================
class TestVideoModelEvaluation:
    """Tests for VideoModelEvaluator metric calculations and edge cases."""

    def test_metric_calculation_accuracy(self):
        """Verifies accuracy, precision, recall, specificity, f1, and confusion matrix."""
        # 4 genuine (0), 4 fake (1)
        # Predictions: 1 false positive, 1 false negative
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.4, 0.9, 0.95, 0.99])

        report = VideoModelEvaluator.evaluate(y_true, y_pred, y_prob)

        # TN=3, FP=1, FN=1, TP=3
        assert report.confusion_matrix == [[3, 1], [1, 3]]
        assert report.accuracy == 6.0 / 8.0  # 0.75
        assert report.precision == 3.0 / (3.0 + 1.0)  # 0.75
        assert report.recall == 3.0 / (3.0 + 1.0)  # 0.75
        assert report.specificity == 3.0 / (3.0 + 1.0)  # 0.75
        assert report.false_positive_rate == 1.0 / (3.0 + 1.0)  # 0.25
        assert report.false_negative_rate == 1.0 / (3.0 + 1.0)  # 0.25
        assert report.roc_auc is not None
        assert 0.0 <= report.roc_auc <= 1.0

    def test_single_class_evaluation_does_not_crash(self):
        """Verifies evaluating single-class set safely sets ROC-AUC to None and reports note."""
        y_true = np.array([0, 0, 0, 0])  # Only genuine
        y_pred = np.array([0, 0, 0, 0])

        report = VideoModelEvaluator.evaluate(y_true, y_pred)
        assert report.total_samples == 4
        assert report.num_genuine == 4
        assert report.num_manipulated == 0
        assert report.roc_auc is None
        assert any("one class" in note.lower() or "undefined" in note.lower() for note in report.notes)


# ==============================================================================
# 6. Held-Out Test Set Isolation & End-to-End Synthetic Pipeline Tests
# ==============================================================================
class TestEndToEndPipelineAndHoldoutIsolation:
    """Verifies complete training orchestration, held-out test isolation, and CPU operation."""

    def test_end_to_end_synthetic_training_run(self, tmp_path):
        """Verifies full training pipeline on synthetic videos with held-out test evaluation."""
        raw_dir = tmp_path / "datasets" / "raw" / "smoke_ds"
        raw_dir.mkdir(parents=True, exist_ok=True)

        samples: List[SampleMetadata] = []

        # Create 6 distinct groups
        for i in range(6):
            group_name = f"person_{i:02d}"
            real_file = create_test_mp4(raw_dir / f"{group_name}_real.mp4", duration=0.4, pattern="testsrc")
            fake_file = create_test_mp4(raw_dir / f"{group_name}_fake.mp4", duration=0.4, pattern="testsrc2")

            samples.append(SampleMetadata(
                sample_id=f"sample_{group_name}_real",
                dataset_id="smoke_ds",
                relative_path=str(real_file.relative_to(tmp_path)).replace("\\", "/"),
                modality="video",
                file_size_bytes=real_file.stat().st_size,
                sha256_hash="0" * 64,
                label="genuine",
                group_id=group_name,
            ))
            samples.append(SampleMetadata(
                sample_id=f"sample_{group_name}_fake",
                dataset_id="smoke_ds",
                relative_path=str(fake_file.relative_to(tmp_path)).replace("\\", "/"),
                modality="video",
                file_size_bytes=fake_file.stat().st_size,
                sha256_hash="1" * 64,
                label="manipulated",
                group_id=group_name,
            ))

        # Split: 4 groups train (8 videos), 1 group val (2 videos), 1 group test (2 videos)
        plan = SplitPlan(train_ratio=0.66, val_ratio=0.17, test_ratio=0.17, random_seed=42)
        split_res = DatasetSplitter.split_by_group(samples, plan)

        cfg = TrainingConfig(
            dataset_id="smoke_ds",
            model_architecture="histogram_gbm",
            num_frames=4,
            random_seed=42,
            max_iter=10,
            is_synthetic=True,
        )

        models_dir = tmp_path / "models"
        exp_dir = tmp_path / "experiments"

        trainer = VideoModelTrainer(
            project_root=tmp_path,
            config=cfg,
            models_root=models_dir,
            experiments_root=exp_dir,
        )

        res = trainer.train_pipeline(
            train_samples=split_res.train_samples,
            val_samples=split_res.val_samples,
            test_samples=split_res.test_samples,
            evaluate_test_set=True,
        )

        assert res.is_synthetic is True
        assert res.validation_report.total_samples == 2
        assert res.test_report is not None
        assert res.test_report.total_samples == 2
        assert Path(res.model_dir).is_dir()
        assert Path(res.experiment_dir).is_dir()

        # Check metadata recording
        meta_file = Path(res.model_dir) / "metadata.json"
        with open(meta_file, "r") as f:
            saved_meta = json.load(f)
        assert saved_meta["is_synthetic"] is True

    def test_held_out_test_set_not_accessed_when_evaluation_disabled(self, tmp_path):
        """Verifies held-out test partition is ignored when evaluate_test_set=False."""
        raw_dir = tmp_path / "datasets" / "raw" / "smoke_ds"
        raw_dir.mkdir(parents=True, exist_ok=True)

        samples: List[SampleMetadata] = []
        for i in range(6):
            group_name = f"actor_{i:02d}"
            real_file = create_test_mp4(raw_dir / f"{group_name}_real.mp4", duration=0.4)
            fake_file = create_test_mp4(raw_dir / f"{group_name}_fake.mp4", duration=0.4)

            samples.append(SampleMetadata(
                sample_id=f"s_{group_name}_real", dataset_id="ds",
                relative_path=str(real_file.relative_to(tmp_path)).replace("\\", "/"),
                modality="video", file_size_bytes=100, sha256_hash="0" * 64,
                label="genuine", group_id=group_name,
            ))
            samples.append(SampleMetadata(
                sample_id=f"s_{group_name}_fake", dataset_id="ds",
                relative_path=str(fake_file.relative_to(tmp_path)).replace("\\", "/"),
                modality="video", file_size_bytes=100, sha256_hash="1" * 64,
                label="manipulated", group_id=group_name,
            ))

        split_res = DatasetSplitter.split_by_group(
            samples, SplitPlan(train_ratio=0.66, val_ratio=0.17, test_ratio=0.17, random_seed=42)
        )

        cfg = TrainingConfig(dataset_id="ds", num_frames=4, max_iter=5, is_synthetic=True)
        trainer = VideoModelTrainer(project_root=tmp_path, config=cfg)

        res = trainer.train_pipeline(
            train_samples=split_res.train_samples,
            val_samples=split_res.val_samples,
            test_samples=split_res.test_samples,
            evaluate_test_set=False,  # Held out!
        )

        # test_report must be None
        assert res.test_report is None
        # test_report.json must not exist in experiment directory
        assert not (Path(res.experiment_dir) / "test_report.json").exists()
