"""Dataset evaluation orchestrator executing video-level forensic benchmarking.

Provides:
- Video-level evaluation over partition-isolated manifests.
- Latency and throughput profiling across CPU executions.
- Safe metrics calculation via VideoModelEvaluator.
- Explicit labeling of synthetic fixtures vs real-data evaluation results.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai.common.dataset_integrity import SampleMetadata
from ai.video.evaluation.evaluator import VideoEvaluationReport, VideoModelEvaluator
from ai.video.training.dataset import VideoDatasetLoader

logger = logging.getLogger("securebank.video.dataset_evaluator")


@dataclass
class DatasetEvaluationSummary:
    """Complete summary of a dataset evaluation benchmark run."""
    report: VideoEvaluationReport
    average_latency_ms: float
    total_duration_seconds: float
    is_synthetic_benchmark: bool
    model_name: str
    model_version: str
    num_samples_evaluated: int
    num_failures: int = 0
    failure_details: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["report"] = self.report.to_dict()
        return d


class DatasetEvaluator:
    """Evaluates video deepfake classifiers across partition-isolated dataset manifests."""

    def __init__(self, inference_service: Any = None) -> None:
        if inference_service is None:
            from ai.video.inference.service import VideoInferenceService
            self.inference_service = VideoInferenceService()
        else:
            self.inference_service = inference_service

    def evaluate_manifest(
        self,
        manifest_path: Path | str,
        split_name: Optional[str] = "test",
        allow_experimental: bool = False,
        decision_threshold: float = 0.50,
    ) -> DatasetEvaluationSummary:
        """Evaluates video deepfake detector over all samples in a dataset manifest split."""
        start_bench = time.perf_counter()
        m_path = Path(manifest_path).resolve()

        if not m_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {m_path}")

        loader = VideoDatasetLoader(project_root=m_path.parent)
        all_samples = loader.load_manifest(m_path)

        if split_name:
            samples = [s for s in all_samples if s.split == split_name]
        else:
            samples = all_samples

        if not samples:
            raise ValueError(f"Manifest split '{split_name}' contains zero samples to evaluate.")

        y_true: List[int] = []
        y_pred: List[int] = []
        y_prob: List[float] = []
        latencies: List[float] = []
        failures: List[str] = []

        model_name = "unknown"
        model_version = "unknown"
        is_synthetic_eval = False

        for sample in samples:
            # Map ground-truth label
            label_norm = sample.label.strip().lower()
            if label_norm in ("genuine", "real", "0"):
                gt = 0
            elif label_norm in ("manipulated", "fake", "1"):
                gt = 1
            else:
                logger.warning("Skipping sample '%s' with unrecognized label '%s'", sample.sample_id, sample.label)
                continue

            rel_path = getattr(sample, "relative_path", "")
            v_path = Path(rel_path)
            if not v_path.is_file():
                # Attempt relative to manifest parent
                alt_path = m_path.parent / rel_path
                if alt_path.is_file():
                    v_path = alt_path
                else:
                    failures.append(f"Sample {sample.sample_id}: file not found at '{rel_path}'")
                    continue

            try:
                out = self.inference_service.run_inference_on_file(
                    video_path=v_path,
                    allow_experimental=allow_experimental,
                )
                model_name = out.model_name
                model_version = out.model_version
                if out.is_synthetic_model:
                    is_synthetic_eval = True

                y_true.append(gt)
                pred_binary = 1 if out.manipulation_probability >= decision_threshold else 0
                y_pred.append(pred_binary)
                y_prob.append(out.manipulation_probability)
                latencies.append(out.execution_time_ms)
            except Exception as exc:
                logger.error("Inference failure on sample '%s': %s", sample.sample_id, exc)
                failures.append(f"Sample {sample.sample_id}: {exc}")

        if not y_true:
            raise RuntimeError(
                f"Evaluation failed: zero samples could be evaluated successfully in split '{split_name}'."
            )

        report = VideoModelEvaluator.evaluate(
            y_true=np.array(y_true, dtype=np.int32),
            y_pred=np.array(y_pred, dtype=np.int32),
            y_prob=np.array(y_prob, dtype=np.float32),
            split_name=split_name,
            decision_threshold=decision_threshold,
        )

        total_duration = time.perf_counter() - start_bench
        avg_latency = float(np.mean(latencies)) if latencies else 0.0

        if is_synthetic_eval:
            report.notes.append(
                "EVALUATION EXECUTED ON SYNTHETIC FIXTURE MODEL: Results reflect software pipeline verification only, "
                "not real-world detection accuracy."
            )

        return DatasetEvaluationSummary(
            report=report,
            average_latency_ms=round(avg_latency, 2),
            total_duration_seconds=round(total_duration, 2),
            is_synthetic_benchmark=is_synthetic_eval,
            model_name=model_name,
            model_version=model_version,
            num_samples_evaluated=len(y_true),
            num_failures=len(failures),
            failure_details=failures if failures else None,
        )
