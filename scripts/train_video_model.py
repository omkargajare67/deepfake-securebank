#!/usr/bin/env python3
"""DeepFake SecureBank -- Video Model Training CLI.

Orchestrates:
- Dataset and manifest validation (with group leakage prevention).
- Video frame extraction and forensic feature calculation.
- Model training (Histogram GBM, MLP, Logistic Regression).
- Validation and optional held-out test evaluation.
- Full artifact and experiment tracking.

Explicitly distinguishes:
- Pipeline Validation (dry-run)
- Synthetic Fixture Testing (--synthetic-smoke-test)
- Real-Data Training
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.common.dataset_integrity import SampleMetadata
from ai.common.dataset_splitter import DatasetSplitter, SplitPlan
from ai.video.training.dataset import VideoDatasetLoader
from ai.video.training.trainer import TrainingConfig, VideoModelTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("securebank.cli.train_video")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepFake SecureBank -- Train and Evaluate Video Deepfake Detection Models.")
    parser.add_argument("--dataset-id", default="ffpp_c23", help="Target dataset identifier (e.g. ffpp_c23, dfdc_preview)")
    parser.add_argument("--manifest-dir", default=None, help="Directory containing train.json, val.json, test.json")
    parser.add_argument("--model-type", choices=["histogram_gbm", "mlp", "logistic"], default="histogram_gbm", help="Classifier architecture")
    parser.add_argument("--num-frames", type=int, default=8, help="Number of frames deterministically sampled per video")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs/iterations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--lr", type=float, default=0.05, help="Learning rate")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifests and pipeline without training")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate on held-out test partition after training")
    parser.add_argument("--synthetic-smoke-test", action="store_true", help="Generate temporary synthetic fixtures to verify pipeline execution")
    return parser.parse_args()


def run_synthetic_smoke_test(args: argparse.Namespace) -> int:
    """Generates synthetic video fixtures and runs an end-to-end CPU smoke test."""
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.error("FFmpeg binary not found. Cannot generate synthetic video smoke test.")
        return 1

    logger.info("======================================================================")
    logger.info("NOTICE: RUNNING SYNTHETIC SMOKE TEST")
    logger.info("Synthetic fixtures verify code execution and mathematical correctness.")
    logger.info("Results MUST NEVER be presented as real deepfake detection accuracy.")
    logger.info("======================================================================")

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_path = Path(tmpdir)
        raw_dir = temp_path / "datasets" / "raw" / "synthetic_demo"
        raw_dir.mkdir(parents=True, exist_ok=True)

        samples: list[SampleMetadata] = []

        # Create 6 distinct groups (actors) with real and synthetic videos
        for i in range(6):
            group_name = f"actor_{i:02d}"
            real_file = raw_dir / f"{group_name}_real.mp4"
            fake_file = raw_dir / f"{group_name}_fake.mp4"

            # Generate tiny 0.5s MP4 videos
            cmd_real = [
                ffmpeg_bin, "-y", "-f", "lavfi",
                "-i", "testsrc=duration=0.5:size=112x112:rate=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(real_file)
            ]
            cmd_fake = [
                ffmpeg_bin, "-y", "-f", "lavfi",
                "-i", "testsrc2=duration=0.5:size=112x112:rate=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(fake_file)
            ]
            subprocess.run(cmd_real, capture_output=True, check=True)
            subprocess.run(cmd_fake, capture_output=True, check=True)

            samples.append(SampleMetadata(
                sample_id=f"syn_{group_name}_real",
                dataset_id="synthetic_demo",
                relative_path=str(real_file.relative_to(temp_path)).replace("\\", "/"),
                modality="video",
                file_size_bytes=real_file.stat().st_size,
                sha256_hash="0" * 64,
                label="genuine",
                group_id=group_name,
            ))
            samples.append(SampleMetadata(
                sample_id=f"syn_{group_name}_fake",
                dataset_id="synthetic_demo",
                relative_path=str(fake_file.relative_to(temp_path)).replace("\\", "/"),
                modality="video",
                file_size_bytes=fake_file.stat().st_size,
                sha256_hash="1" * 64,
                label="manipulated",
                group_id=group_name,
            ))

        # Split by group: 4 train, 1 val, 1 test
        plan = SplitPlan(train_ratio=0.66, val_ratio=0.17, test_ratio=0.17, random_seed=args.seed)
        split_res = DatasetSplitter.split_by_group(samples, plan)

        cfg = TrainingConfig(
            dataset_id="synthetic_demo",
            model_architecture=args.model_type,
            num_frames=args.num_frames,
            random_seed=args.seed,
            max_iter=args.epochs,
            learning_rate=args.lr,
            is_synthetic=True,
            dry_run=args.dry_run,
        )

        trainer = VideoModelTrainer(
            project_root=temp_path,
            config=cfg,
            models_root=temp_path / "models",
            experiments_root=temp_path / "experiments",
        )

        res = trainer.train_pipeline(
            train_samples=split_res.train_samples,
            val_samples=split_res.val_samples,
            test_samples=split_res.test_samples,
            evaluate_test_set=args.evaluate_test,
        )

        logger.info("Synthetic smoke test completed successfully in %.2f seconds.", res.training_duration_seconds)
        logger.info("Validation Accuracy: %.4f | F1: %.4f", res.validation_report.accuracy, res.validation_report.f1_score)
        return 0


def main() -> int:
    args = parse_args()

    if args.synthetic_smoke_test:
        return run_synthetic_smoke_test(args)

    manifest_dir = (
        Path(args.manifest_dir).resolve()
        if args.manifest_dir
        else (PROJECT_ROOT / "datasets" / "manifests" / args.dataset_id).resolve()
    )

    train_file = manifest_dir / "train.json"
    val_file = manifest_dir / "val.json"
    test_file = manifest_dir / "test.json"

    if not train_file.is_file() or not val_file.is_file():
        logger.error(
            "Missing dataset manifests in %s.\n"
            "Required: train.json and val.json.\n"
            "Note: Real dataset acquisition is currently pending external access authorization.\n"
            "To test pipeline functionality, run with: python scripts/train_video_model.py --synthetic-smoke-test",
            manifest_dir,
        )
        return 2

    loader = VideoDatasetLoader(PROJECT_ROOT)
    try:
        train_samples = loader.load_manifest(train_file)
        val_samples = loader.load_manifest(val_file)
        test_samples = loader.load_manifest(test_file) if test_file.is_file() else None
    except Exception as exc:
        logger.error("Failed to load manifests: %s", exc)
        return 3

    config = TrainingConfig(
        dataset_id=args.dataset_id,
        model_architecture=args.model_type,
        num_frames=args.num_frames,
        random_seed=args.seed,
        max_iter=args.epochs,
        learning_rate=args.lr,
        is_synthetic=False,
        dry_run=args.dry_run,
    )

    trainer = VideoModelTrainer(PROJECT_ROOT, config)
    try:
        res = trainer.train_pipeline(
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            evaluate_test_set=args.evaluate_test,
        )
        logger.info("Training pipeline completed successfully in %.2f seconds.", res.training_duration_seconds)
        return 0
    except Exception as exc:
        logger.error("Training pipeline failed: %s", exc)
        return 4


if __name__ == "__main__":
    sys.exit(main())

