#!/usr/bin/env python3
"""DeepFake SecureBank -- Audio Deepfake Model Training CLI.

Orchestrates:
- Step 10 validated audio dataset manifest loading and 10 GiB limit checking.
- Speaker-disjointness verification across train/val/test partitions.
- Reproducible LFCC (or log-Mel) feature extraction.
- CPU-compatible classifier training (logistic, random_forest, extra_trees, histogram_gbm).
- Validation-only threshold selection and optional held-out test evaluation.
- Integrity-checked model artifact packaging and JSON experiment tracking.

Usage:
    # Synthetic smoke test (temporary fixtures, isolated experimental artifact):
    python scripts/train_audio_model.py --synthetic-smoke-test --evaluate-test

    # Real dataset manifest training (when authorized dataset is available):
    python scripts/train_audio_model.py \\
        --manifest datasets/manifests/asvspoof2019_la_manifest.json \\
        --dataset-dir datasets/raw/audio/asvspoof2019_la \\
        --dataset-id asvspoof2019_la \\
        --model-type logistic --evaluate-test
"""

from __future__ import annotations

import argparse
import logging
import math
import struct
import sys
import tempfile
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.audio.data.audio_metadata import AudioDatasetManifest, AudioSampleMetadata, save_manifest
from ai.audio.data.audio_splitter import AudioDatasetSplitter, AudioSplitPlan
from ai.audio.data.audio_validator import compute_audio_sha256
from ai.audio.preprocessing.feature_extractor import AudioFeatureConfig
from ai.audio.training.dataset import AudioDatasetLoader
from ai.audio.training.model import VALID_AUDIO_ARCHITECTURES
from ai.audio.training.trainer import AudioModelTrainer, AudioTrainingConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("securebank.cli.train_audio")


def _write_synthetic_wav(path: Path, freq: float, duration_s: float = 0.8, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_s * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(0.5 * 32767.0 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", max(-32768, min(32767, val))))
        wf.writeframes(frames)


def run_synthetic_smoke_test(args: argparse.Namespace) -> int:
    """Generate small synthetic WAV fixtures and run the full CPU training pipeline."""
    logger.info("======================================================================")
    logger.info("NOTICE: RUNNING AUDIO SYNTHETIC SMOKE TEST")
    logger.info("Synthetic fixtures verify pipeline execution and mathematical correctness.")
    logger.info("Results MUST NEVER be presented as real audio deepfake accuracy.")
    logger.info("======================================================================")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ds_dir = tmp / "datasets" / "raw" / "synthetic_audio"
        samples: list[AudioSampleMetadata] = []

        # Create 8 disjoint speakers: genuine (350 Hz) vs spoof (950 Hz)
        for i in range(8):
            spk = f"syn_spk_{i:02d}"
            for label, freq in [("genuine", 350.0 + i * 5), ("spoof", 950.0 + i * 5)]:
                wav_path = ds_dir / spk / f"{spk}_{label}.wav"
                _write_synthetic_wav(wav_path, freq=freq, duration_s=0.8, sr=16000)
                samples.append(
                    AudioSampleMetadata(
                        sample_id=f"{spk}_{label}",
                        dataset_id="synthetic_audio_smoke",
                        relative_path=str(wav_path.relative_to(ds_dir)).replace("\\", "/"),
                        label=label,
                        speaker_id=spk,
                        attack_type="bonafide" if label == "genuine" else "synthetic_tone",
                        sample_rate=16000,
                        duration_seconds=0.8,
                        num_channels=1,
                        file_size_bytes=wav_path.stat().st_size,
                        sha256=compute_audio_sha256(wav_path),
                    )
                )

        splitter = AudioDatasetSplitter(AudioSplitPlan(train_ratio=0.50, val_ratio=0.25, test_ratio=0.25, random_seed=args.seed))
        split_res = splitter.split(samples)
        all_samples = split_res.train_samples + split_res.val_samples + split_res.test_samples

        manifest = AudioDatasetManifest(
            dataset_id="synthetic_audio_smoke",
            samples=all_samples,
            metadata={"is_synthetic": True},
        )
        manifest_path = tmp / "manifest.json"
        save_manifest(manifest, manifest_path)

        feat_cfg = AudioFeatureConfig(feature_type=args.feature_type, random_seed=args.seed)
        train_cfg = AudioTrainingConfig(
            dataset_id="synthetic_audio_smoke",
            manifest_path=str(manifest_path),
            model_architecture=args.model_type,
            feature_config=feat_cfg,
            random_seed=args.seed,
            threshold_selection_method=args.threshold_method,
            experiment_name=args.experiment_name,
            is_synthetic=True,
            dry_run=args.dry_run,
            overwrite_existing=True,
        )

        trainer = AudioModelTrainer(
            dataset_root=ds_dir,
            config=train_cfg,
            models_root=tmp / "models",
            experiments_root=tmp / "experiments",
        )
        loader = AudioDatasetLoader(dataset_root=ds_dir, feature_config=feat_cfg)
        parts = loader.load_manifest_partitions(manifest_path)

        res = trainer.train_pipeline(
            train_samples=parts.train_samples,
            val_samples=parts.val_samples,
            test_samples=parts.test_samples,
            evaluate_test_set=args.evaluate_test,
            manifest_sha256=parts.manifest_sha256,
        )

        logger.info("Synthetic smoke test completed in %.3fs.", res.training_duration_seconds)
        logger.info("\n%s", res.validation_report.summary())
        if res.test_report:
            logger.info("\n%s", res.test_report.summary())
        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepFake SecureBank -- Train and Evaluate Audio Deepfake Models.")
    parser.add_argument("--manifest", help="Path to validated Step 10 AudioDatasetManifest JSON.")
    parser.add_argument("--dataset-dir", help="Root directory containing audio files referenced by manifest.")
    parser.add_argument("--dataset-id", default="asvspoof2019_la", help="Dataset identifier.")
    parser.add_argument(
        "--model-type",
        choices=sorted(VALID_AUDIO_ARCHITECTURES),
        default="logistic",
        help="CPU-compatible classifier architecture.",
    )
    parser.add_argument(
        "--feature-type",
        choices=["lfcc", "log_mel"],
        default="lfcc",
        help="Acoustic feature representation.",
    )
    parser.add_argument("--experiment-name", default="audio_baseline", help="Experiment identifier prefix.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output-dir", default=None, help="Target models output directory.")
    parser.add_argument(
        "--threshold-method",
        choices=["default", "eer", "youden"],
        default="default",
        help="Validation-only threshold selection method.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and partitions without training.")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate held-out test partition.")
    parser.add_argument("--overwrite-existing", action="store_true", help="Allow overwriting existing model directory.")
    parser.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Run end-to-end training verification on temporary synthetic audio fixtures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.synthetic_smoke_test:
        return run_synthetic_smoke_test(args)

    if not args.manifest or not args.dataset_dir:
        logger.error("Both --manifest and --dataset-dir are required for manifest-based training.")
        return 1

    feat_cfg = AudioFeatureConfig(feature_type=args.feature_type, random_seed=args.seed)
    loader = AudioDatasetLoader(dataset_root=args.dataset_dir, feature_config=feat_cfg)
    partitions = loader.load_manifest_partitions(args.manifest, require_provenance=True)

    # Refuse synthetic fixtures in production/real training mode
    if partitions.is_synthetic:
        logger.error(
            "Refusing to train on synthetic manifest '%s' in non-synthetic mode. "
            "Use --synthetic-smoke-test for synthetic pipeline verification.",
            args.manifest,
        )
        return 1

    train_cfg = AudioTrainingConfig(
        dataset_id=args.dataset_id,
        manifest_path=str(Path(args.manifest).resolve()),
        model_architecture=args.model_type,
        feature_config=feat_cfg,
        random_seed=args.seed,
        threshold_selection_method=args.threshold_method,
        experiment_name=args.experiment_name,
        is_synthetic=False,
        dry_run=args.dry_run,
        overwrite_existing=args.overwrite_existing,
    )

    trainer = AudioModelTrainer(
        dataset_root=args.dataset_dir,
        config=train_cfg,
        models_root=args.output_dir or (PROJECT_ROOT / "models" / "audio"),
        experiments_root=PROJECT_ROOT / "experiments" / "audio",
    )

    res = trainer.train_pipeline(
        train_samples=partitions.train_samples,
        val_samples=partitions.val_samples,
        test_samples=partitions.test_samples,
        evaluate_test_set=args.evaluate_test,
        manifest_sha256=partitions.manifest_sha256,
    )

    logger.info("Training completed. Run ID: %s | Model Dir: %s", res.run_id, res.model_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
