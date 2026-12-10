"""Audio deepfake model evaluation package."""

from ai.audio.evaluation.evaluator import (
    AudioEvaluationReport,
    AudioModelEvaluator,
    compute_eer,
)

__all__ = [
    "AudioEvaluationReport",
    "AudioModelEvaluator",
    "compute_eer",
]
