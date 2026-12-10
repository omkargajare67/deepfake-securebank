"""Registered audio dataset evaluation orchestrator for DeepFake SecureBank.

Provides:
- Safe resolution of registered manifests by dataset_id inside trusted manifests_dir.
- Partition-isolated evaluation using AudioDatasetLoader + AudioInferenceService + AudioModelEvaluator.
- Explicit synthetic/experimental flagging without exposing raw audio or sample paths.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai.audio.data.exceptions import AudioSecurityValidationError, AudioValidationError
from ai.audio.evaluation.evaluator import AudioEvaluationReport, AudioModelEvaluator
from ai.audio.training.dataset import AUDIO_LABEL_TO_INT, AudioDatasetLoader

logger = logging.getLogger("securebank.audio.dataset_evaluator")

_SAFE_DATASET_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")


@dataclass
class AudioDatasetEvaluationSummary:
    """Aggregate summary of a registered audio dataset evaluation run."""

    dataset_id: str
    split_name: str
    report: AudioEvaluationReport
    model_name: str
    model_version: str
    model_checksum: str
    is_synthetic_model: bool
    is_synthetic_dataset: bool
    is_calibrated: bool
    is_production_approved: bool
    num_samples_evaluated: int
    num_failures: int
    average_latency_ms: float
    total_duration_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["report"] = self.report.to_dict()
        return d


def resolve_registered_manifest(manifests_dir: Path | str, dataset_id: str) -> Path:
    """Resolve a registered manifest path strictly within manifests_dir by safe dataset_id."""
    cleaned = str(dataset_id).strip()
    if not cleaned or not _SAFE_DATASET_ID_RE.match(cleaned):
        raise AudioSecurityValidationError(
            f"Invalid dataset_id '{dataset_id}'. Only alphanumeric, '_', and '-' characters are permitted."
        )

    base = Path(manifests_dir).resolve()
    candidates = [
        (base / f"{cleaned}_manifest.json").resolve(),
        (base / f"{cleaned}.json").resolve(),
    ]
    for cand in candidates:
        try:
            cand.relative_to(base)
        except ValueError as exc:
            raise AudioSecurityValidationError("Manifest path escape detected.") from exc
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"No registered manifest found for dataset '{cleaned}' in manifests directory."
    )


class AudioDatasetEvaluator:
    """Evaluates audio deepfake classifiers on registered dataset manifests."""

    def __init__(self, inference_service: Any = None) -> None:
        if inference_service is None:
            from ai.audio.inference.service import AudioInferenceService
            self.inference_service = AudioInferenceService()
        else:
            self.inference_service = inference_service

    def evaluate_registered_dataset(
        self,
        manifests_dir: Path | str,
        dataset_root: Path | str,
        dataset_id: str,
        split_name: str = "test",
        allow_experimental: bool = False,
        target_model_name: Optional[str] = None,
        target_model_version: Optional[str] = None,
    ) -> AudioDatasetEvaluationSummary:
        """Evaluate active audio model against a registered dataset manifest split."""
        start_bench = time.perf_counter()

        manifest_path = resolve_registered_manifest(manifests_dir, dataset_id)
        loader = AudioDatasetLoader(dataset_root=dataset_root)
        partitions = loader.load_manifest_partitions(manifest_path, require_provenance=False)

        split_key = split_name.strip().lower()
        if split_key == "test":
            samples = partitions.test_samples
        elif split_key == "val":
            samples = partitions.val_samples
        elif split_key == "train":
            samples = partitions.train_samples
        else:
            raise AudioValidationError(
                f"Invalid evaluation split '{split_name}'. Must be 'test', 'val', or 'train'."
            )

        if not samples:
            raise AudioValidationError(
                f"Registered dataset '{dataset_id}' split '{split_key}' contains zero samples."
            )

        # Ensure model is loaded & approved before iterating
        _, model_info = self.inference_service.model_manager.load_active_model(
            allow_experimental=allow_experimental,
            target_name=target_model_name,
            target_version=target_model_version,
        )

        y_true: List[int] = []
        y_pred: List[int] = []
        y_prob: List[float] = []
        latencies_ms: List[float] = []
        num_failures = 0

        for sample in samples:
            audio_path = loader.resolve_safe_audio_path(sample.relative_path)
            target = AUDIO_LABEL_TO_INT[sample.label]
            try:
                out = self.inference_service.run_inference_on_file(
                    audio_path=audio_path,
                    storage_root=loader.dataset_root,
                    allow_experimental=allow_experimental,
                    target_model_name=target_model_name,
                    target_model_version=target_model_version,
                )
                y_true.append(target)
                y_pred.append(1 if out.predicted_class == "spoof" else 0)
                y_prob.append(out.spoof_probability)
                latencies_ms.append(out.execution_time_ms)
            except Exception as exc:
                num_failures += 1
                logger.warning("Evaluation sample '%s' failed: %s", sample.sample_id, exc)

        if not y_true:
            raise AudioValidationError(
                f"All {len(samples)} samples in '{dataset_id}' ({split_key}) failed evaluation."
            )

        is_syn = bool(model_info.is_synthetic or partitions.is_synthetic)
        report = AudioModelEvaluator.evaluate(
            y_true=np.asarray(y_true, dtype=np.int32),
            y_pred=np.asarray(y_pred, dtype=np.int32),
            y_prob=np.asarray(y_prob, dtype=np.float32),
            split_name=split_key,
            decision_threshold=model_info.decision_threshold,
            dataset_id=partitions.dataset_id,
            is_synthetic=is_syn,
        )

        total_dur = time.perf_counter() - start_bench
        avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

        return AudioDatasetEvaluationSummary(
            dataset_id=partitions.dataset_id,
            split_name=split_key,
            report=report,
            model_name=model_info.model_name,
            model_version=model_info.model_version,
            model_checksum=model_info.checksum_sha256,
            is_synthetic_model=model_info.is_synthetic,
            is_synthetic_dataset=partitions.is_synthetic,
            is_calibrated=model_info.is_calibrated,
            is_production_approved=model_info.is_production_approved,
            num_samples_evaluated=len(y_true),
            num_failures=num_failures,
            average_latency_ms=round(avg_lat, 2),
            total_duration_seconds=round(total_dur, 3),
        )
