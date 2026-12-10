"""Behavioural signal analysis orchestrator."""

from __future__ import annotations

import time
from typing import List, Optional

from ai.behaviour.extractor import BehaviourFeatureExtractor
from ai.behaviour.schemas import (
    BehaviourAssessment,
    BehaviourConfig,
    BehaviourEvent,
)
from ai.behaviour.scorer import BehaviourScorer


class BehaviourSignalService:
    """Orchestrates deterministic behavioural feature extraction and explainable scoring."""

    def __init__(self, config: Optional[BehaviourConfig] = None) -> None:
        self.config = config or BehaviourConfig()
        self.config.validate()
        self.extractor = BehaviourFeatureExtractor(self.config)
        self.scorer = BehaviourScorer(self.config)

    def analyze_events(
        self,
        events: List[BehaviourEvent],
        is_synthetic_input: bool = False,
    ) -> BehaviourAssessment:
        """Analyze sanitized session events and return a structured BehaviourAssessment."""
        start = time.perf_counter()

        features, quality_status = self.extractor.extract(events)
        signal_status, score, contributions, notes = self.scorer.score(features, quality_status)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return BehaviourAssessment(
            signal_status=signal_status,
            behaviour_score=score,
            features_used=[
                "session_duration_seconds",
                "mean_interval_seconds",
                "min_interval_seconds",
                "max_burst_events",
                "failure_ratio",
                "media_upload_count",
                "failed_media_count",
            ],
            feature_explanations=[c.to_dict() for c in contributions],
            data_quality_status=quality_status,
            events_analyzed=features.events_analyzed,
            method_version=BehaviourScorer.METHOD_VERSION,
            is_synthetic=is_synthetic_input,
            is_experimental=True,
            is_calibrated=False,
            is_production_approved=False,
            features_summary=features.to_dict(),
            notes=notes,
            execution_time_ms=elapsed_ms,
        )
