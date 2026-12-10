"""Evaluation utilities for facial liveness detection on synthetic or benchmark sets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from ai.liveness.schemas import LivenessAssessment, LivenessStatus


@dataclass
class LivenessEvaluationSummary:
    """Summary of liveness predictions over a set of videos."""

    total_videos: int
    live_count: int
    spoof_count: int
    inconclusive_count: int
    inconclusive_rate: float
    decisive_accuracy: float
    is_synthetic: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LivenessEvaluator:
    """Computes summary metrics for facial liveness assessments."""

    @staticmethod
    def evaluate(
        ground_truth: List[LivenessStatus],
        assessments: List[LivenessAssessment],
        is_synthetic: bool = True,
    ) -> LivenessEvaluationSummary:
        if len(ground_truth) != len(assessments):
            raise ValueError("ground_truth and assessments must have identical length.")
        total = len(assessments)
        if total == 0:
            raise ValueError("Cannot evaluate empty assessment list.")

        live_cnt = sum(1 for a in assessments if a.liveness_status == LivenessStatus.LIVE)
        spoof_cnt = sum(1 for a in assessments if a.liveness_status == LivenessStatus.SPOOF)
        inc_cnt = sum(1 for a in assessments if a.liveness_status == LivenessStatus.INCONCLUSIVE)

        decisive_correct = 0
        decisive_total = 0
        for gt, pred in zip(ground_truth, assessments):
            if pred.liveness_status != LivenessStatus.INCONCLUSIVE:
                decisive_total += 1
                if pred.liveness_status == gt:
                    decisive_correct += 1

        decisive_acc = (decisive_correct / decisive_total) if decisive_total > 0 else 0.0
        inc_rate = inc_cnt / float(total)

        return LivenessEvaluationSummary(
            total_videos=total,
            live_count=live_cnt,
            spoof_count=spoof_cnt,
            inconclusive_count=inc_cnt,
            inconclusive_rate=round(inc_rate, 4),
            decisive_accuracy=round(decisive_acc, 4),
            is_synthetic=is_synthetic,
        )
