"""Reproducible training and experiment orchestration engine for audio deepfake models.

Guarantees:
- Fixed random seeds across Python and NumPy.
- Strict speaker-disjointness validation before training.
- Training-only scaler fitting and validation-only threshold selection.
- Strict isolation of synthetic/experimental artifacts from production directories.
- Atomic artifact staging with cleanup on failure.
- Lightweight JSON experiment tracking.
"""

from __future__ import annotations

import datetime
import json
import logging
import platform
import random
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai.audio.data.audio_metadata import AudioSampleMetadata
from ai.audio.data.exceptions import AudioValidationError
from ai.audio.evaluation.evaluator import AudioEvaluationReport, AudioModelEvaluator
from ai.audio.preprocessing.feature_extractor import AudioFeatureConfig, AudioFeatureExtractor
from ai.audio.training.dataset import AudioDatasetLoader
from ai.audio.training.model import AudioDeepfakeClassifier, AudioModelConfig

logger = logging.getLogger("securebank.audio.trainer")


@dataclass
class AudioTrainingConfig:
    """Complete configuration specification for audio deepfake model training."""

    dataset_id: str
    manifest_path: Optional[str] = None
    model_architecture: str = "logistic"  # "logistic", "random_forest", "extra_trees", "histogram_gbm"
    feature_config: AudioFeatureConfig = field(default_factory=AudioFeatureConfig)
    random_seed: int = 42
    max_iter: int = 500
    n_estimators: int = 100
    max_depth: Optional[int] = 10
    l2_regularization: float = 1.0
    learning_rate: float = 0.05
    batch_size: int = 16
    threshold_selection_method: str = "default"  # "default", "eer", "youden"
    decision_threshold: float = 0.50
    model_version: str = "1.0.0"
    experiment_name: str = "audio_baseline"
    is_synthetic: bool = False
    dry_run: bool = False
    overwrite_existing: bool = False

    def to_model_config(
        self,
        experiment_id: str = "",
        manifest_sha256: str = "",
        split_identifiers: Optional[Dict[str, int]] = None,
    ) -> AudioModelConfig:
        return AudioModelConfig(
            architecture=self.model_architecture,
            feature_config=self.feature_config.to_dict(),
            random_seed=self.random_seed,
            max_iter=self.max_iter,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            l2_regularization=self.l2_regularization,
            learning_rate=self.learning_rate,
            decision_threshold=self.decision_threshold,
            model_version=self.model_version,
            experiment_id=experiment_id,
            dataset_id=self.dataset_id,
            manifest_sha256=manifest_sha256,
            split_identifiers=split_identifiers or {},
        )


@dataclass
class AudioTrainingRunResult:
    """Result summary of a completed audio training run."""

    run_id: str
    model_dir: str
    experiment_dir: str
    train_report: Optional[AudioEvaluationReport]
    validation_report: AudioEvaluationReport
    test_report: Optional[AudioEvaluationReport]
    selected_threshold: float
    training_duration_seconds: float
    is_synthetic: bool
    artifact_checksum: str
    config: AudioTrainingConfig

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model_dir": self.model_dir,
            "experiment_dir": self.experiment_dir,
            "selected_threshold": self.selected_threshold,
            "training_duration_seconds": round(self.training_duration_seconds, 4),
            "is_synthetic": self.is_synthetic,
            "artifact_checksum": self.artifact_checksum,
            "train_metrics": self.train_report.to_dict() if self.train_report else None,
            "validation_metrics": self.validation_report.to_dict(),
            "test_metrics": self.test_report.to_dict() if self.test_report else None,
            "config": asdict(self.config),
        }


class AudioModelTrainer:
    """Orchestrates end-to-end audio dataset loading, training, evaluation, and artifact persistence."""

    def __init__(
        self,
        dataset_root: str | Path,
        config: AudioTrainingConfig,
        models_root: Optional[str | Path] = None,
        experiments_root: Optional[str | Path] = None,
    ):
        self.dataset_root = Path(dataset_root).resolve()
        self.config = config
        self.config.feature_config.validate()

        self.models_root = (
            Path(models_root).resolve()
            if models_root
            else (self.dataset_root / "models" / "audio")
        )
        self.experiments_root = (
            Path(experiments_root).resolve()
            if experiments_root
            else (self.dataset_root / "experiments" / "audio")
        )

        self.feature_extractor = AudioFeatureExtractor(self.config.feature_config)
        self.loader = AudioDatasetLoader(
            dataset_root=self.dataset_root,
            feature_config=self.config.feature_config,
            feature_extractor=self.feature_extractor,
        )

    def _resolve_target_model_dir(self) -> Path:
        """Isolate synthetic artifacts from production model directories."""
        folder_name = f"v_{self.config.model_version}_{self.config.model_architecture}"
        if self.config.is_synthetic:
            return self.models_root / "experimental_synthetic" / folder_name
        return self.models_root / folder_name

    def _check_overwrite_safety(self, target_dir: Path) -> None:
        """Refuse to silently overwrite an existing approved model artifact."""
        meta_path = target_dir / "metadata.json"
        if target_dir.exists() and meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                existing_meta = json.load(f)
            if existing_meta.get("is_production_approved", False) and not self.config.overwrite_existing:
                raise AudioValidationError(
                    f"Refusing to overwrite production-approved model artifact at '{target_dir}'. "
                    "Use a new model version or pass overwrite_existing=True explicitly."
                )
            if not self.config.overwrite_existing:
                raise AudioValidationError(
                    f"Model artifact directory '{target_dir}' already exists. "
                    "Pass overwrite_existing=True or increment model_version."
                )

    def train_pipeline(
        self,
        train_samples: List[AudioSampleMetadata],
        val_samples: List[AudioSampleMetadata],
        test_samples: Optional[List[AudioSampleMetadata]] = None,
        evaluate_test_set: bool = False,
        manifest_sha256: str = "",
    ) -> AudioTrainingRunResult:
        """Execute full training workflow with leakage checks, atomic artifact saving, and experiment logging."""
        random.seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

        start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        start_perf = time.perf_counter()
        ts_compact = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"{self.config.experiment_name}_{self.config.dataset_id}_{self.config.model_architecture}_{ts_compact}"

        experiment_run_dir = self.experiments_root / run_id
        experiment_run_dir.mkdir(parents=True, exist_ok=True)
        target_model_dir = self._resolve_target_model_dir()

        logger.info("=" * 60)
        logger.info("STARTING AUDIO MODEL TRAINING PIPELINE")
        logger.info("Run ID       : %s", run_id)
        logger.info("Dataset      : %s (Synthetic: %s)", self.config.dataset_id, self.config.is_synthetic)
        logger.info("Architecture : %s | Features: %s",
                    self.config.model_architecture, self.config.feature_config.feature_type)
        logger.info("Random Seed  : %d", self.config.random_seed)
        logger.info("=" * 60)

        staging_dir: Optional[Path] = None
        try:
            # 1. Enforce speaker-disjointness
            self.loader.validate_partitions_leakage(train_samples, val_samples, test_samples)

            if self.config.dry_run:
                logger.info("Dry-run requested. Manifest and leakage checks passed without training.")
                empty_report = AudioEvaluationReport(
                    total_samples=0,
                    num_genuine=0,
                    num_spoof=0,
                    accuracy=0.0,
                    precision=0.0,
                    recall=0.0,
                    specificity=0.0,
                    f1_score=0.0,
                    false_acceptance_rate=0.0,
                    false_rejection_rate=0.0,
                    roc_auc=None,
                    eer=None,
                    eer_threshold=None,
                    confusion_matrix=[[0, 0], [0, 0]],
                    split_name="validation_dry_run",
                    dataset_id=self.config.dataset_id,
                    is_synthetic=self.config.is_synthetic,
                    notes=["Dry run execution; no model trained."],
                )
                return AudioTrainingRunResult(
                    run_id=run_id,
                    model_dir=str(target_model_dir),
                    experiment_dir=str(experiment_run_dir),
                    train_report=None,
                    validation_report=empty_report,
                    test_report=None,
                    selected_threshold=self.config.decision_threshold,
                    training_duration_seconds=0.0,
                    is_synthetic=self.config.is_synthetic,
                    artifact_checksum="",
                    config=self.config,
                )

            # Verify overwrite safety before spending CPU time
            self._check_overwrite_safety(target_model_dir)

            # 2. Extract features for training & validation separately
            train_batch = self.loader.extract_feature_matrix(
                train_samples, split_name="train", batch_size=self.config.batch_size
            )
            val_batch = self.loader.extract_feature_matrix(
                val_samples, split_name="validation", batch_size=self.config.batch_size
            )

            # 3. Fit classifier (scaler fit ONLY on train_batch.features)
            split_counts = {
                "train": len(train_samples),
                "val": len(val_samples),
                "test": len(test_samples) if test_samples else 0,
            }
            model_cfg = self.config.to_model_config(
                experiment_id=run_id,
                manifest_sha256=manifest_sha256,
                split_identifiers=split_counts,
            )
            classifier = AudioDeepfakeClassifier(model_cfg)
            feat_names = self.feature_extractor.extract_features_from_waveform(
                np.zeros(self.config.feature_config.sample_rate, dtype=np.float32),
                self.config.feature_config.sample_rate,
            ).feature_names
            classifier.fit(train_batch.features, train_batch.labels, feature_names=feat_names)

            # 4. Select threshold using validation data ONLY
            val_probs = classifier.predict_proba(val_batch.features)
            selected_thresh = AudioModelEvaluator.select_threshold_on_validation(
                y_true_val=val_batch.labels,
                y_prob_val=val_probs,
                method=self.config.threshold_selection_method,
                default_threshold=self.config.decision_threshold,
            )
            classifier.config.decision_threshold = selected_thresh

            # 5. Evaluate train & validation splits
            train_probs = classifier.predict_proba(train_batch.features)
            train_preds = (train_probs[:, 1] >= selected_thresh).astype(np.int32)
            train_report = AudioModelEvaluator.evaluate(
                y_true=train_batch.labels,
                y_pred=train_preds,
                y_prob=train_probs,
                split_name="train",
                decision_threshold=selected_thresh,
                dataset_id=self.config.dataset_id,
                is_synthetic=self.config.is_synthetic,
            )

            val_preds = (val_probs[:, 1] >= selected_thresh).astype(np.int32)
            val_report = AudioModelEvaluator.evaluate(
                y_true=val_batch.labels,
                y_pred=val_preds,
                y_prob=val_probs,
                split_name="validation",
                decision_threshold=selected_thresh,
                dataset_id=self.config.dataset_id,
                is_synthetic=self.config.is_synthetic,
            )

            # 6. Held-out test evaluation (strictly isolated)
            test_report: Optional[AudioEvaluationReport] = None
            if test_samples and evaluate_test_set:
                test_batch = self.loader.extract_feature_matrix(
                    test_samples, split_name="test", batch_size=self.config.batch_size
                )
                test_probs = classifier.predict_proba(test_batch.features)
                test_preds = (test_probs[:, 1] >= selected_thresh).astype(np.int32)
                test_report = AudioModelEvaluator.evaluate(
                    y_true=test_batch.labels,
                    y_pred=test_preds,
                    y_prob=test_probs,
                    split_name="test_held_out",
                    decision_threshold=selected_thresh,
                    dataset_id=self.config.dataset_id,
                    is_synthetic=self.config.is_synthetic,
                )

            elapsed_s = time.perf_counter() - start_perf
            end_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

            # 7. Stage model artifact atomically and promote
            target_model_dir.parent.mkdir(parents=True, exist_ok=True)
            staging_dir = Path(tempfile.mkdtemp(prefix="audio_model_stage_", dir=str(target_model_dir.parent)))

            provenance = {
                "dataset_id": self.config.dataset_id,
                "manifest_path": self.config.manifest_path or "",
                "manifest_sha256": manifest_sha256,
                "split_counts": split_counts,
            }
            eval_summary = {
                "train": train_report.to_dict(),
                "validation": val_report.to_dict(),
                "test": test_report.to_dict() if test_report else None,
            }
            extra_meta = {
                "experiment_id": run_id,
                "training_duration_seconds": round(elapsed_s, 4),
                "environment": {
                    "python_version": platform.python_version(),
                    "os": platform.platform(),
                },
            }

            classifier.save(
                staging_dir,
                is_synthetic=self.config.is_synthetic,
                metadata=extra_meta,
                evaluation_metrics=eval_summary,
                dataset_provenance=provenance,
                is_production_approved=False,
            )

            if target_model_dir.exists():
                shutil.rmtree(target_model_dir)
            shutil.move(str(staging_dir), str(target_model_dir))
            staging_dir = None

            with open(target_model_dir / "metadata.json", "r", encoding="utf-8") as f:
                saved_meta = json.load(f)
            artifact_checksum = saved_meta["checksum_sha256"]

            # 8. Persist Experiment Tracking Record
            exp_record = {
                "experiment_id": run_id,
                "status": "SUCCEEDED",
                "model_version": self.config.model_version,
                "dataset_id": self.config.dataset_id,
                "dataset_manifest": self.config.manifest_path or "",
                "dataset_hash": manifest_sha256,
                "training_config": asdict(self.config),
                "feature_config": self.config.feature_config.to_dict(),
                "random_seed": self.config.random_seed,
                "start_time_utc": start_utc,
                "end_time_utc": end_utc,
                "training_duration_seconds": round(elapsed_s, 4),
                "threshold": selected_thresh,
                "artifact_location": str(target_model_dir),
                "artifact_checksum": artifact_checksum,
                "is_synthetic": self.config.is_synthetic,
                "evaluation_metrics": eval_summary,
            }
            with open(experiment_run_dir / "experiment_record.json", "w", encoding="utf-8") as f:
                json.dump(exp_record, f, indent=2)

            return AudioTrainingRunResult(
                run_id=run_id,
                model_dir=str(target_model_dir),
                experiment_dir=str(experiment_run_dir),
                train_report=train_report,
                validation_report=val_report,
                test_report=test_report,
                selected_threshold=selected_thresh,
                training_duration_seconds=elapsed_s,
                is_synthetic=self.config.is_synthetic,
                artifact_checksum=artifact_checksum,
                config=self.config,
            )

        except Exception as exc:
            # Clean up temporary staging artifacts on failure
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

            elapsed_s = time.perf_counter() - start_perf
            end_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            fail_record = {
                "experiment_id": run_id,
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "start_time_utc": start_utc,
                "end_time_utc": end_utc,
                "training_duration_seconds": round(elapsed_s, 4),
                "is_synthetic": self.config.is_synthetic,
            }
            with open(experiment_run_dir / "experiment_record.json", "w", encoding="utf-8") as f:
                json.dump(fail_record, f, indent=2)
            raise
