"""Transparent, rule-based experimental behavioural signal scorer."""

from __future__ import annotations

from typing import List, Optional, Tuple

from ai.behaviour.schemas import (
    BehaviourConfig,
    BehaviourDataQualityStatus,
    BehaviourFeatures,
    BehaviourSignalStatus,
    FeatureContribution,
)


class BehaviourScorer:
    """Computes an explainable, uncalibrated experimental behavioural anomaly score."""

    METHOD_VERSION = "experimental_rules_v1"

    def __init__(self, config: Optional[BehaviourConfig] = None) -> None:
        self.config = config or BehaviourConfig()

    def score(
        self,
        features: BehaviourFeatures,
        quality_status: BehaviourDataQualityStatus,
    ) -> Tuple[BehaviourSignalStatus, Optional[float], List[FeatureContribution], List[str]]:
        """Score aggregate session features into NORMAL, ANOMALOUS, or INCONCLUSIVE."""
        notes: List[str] = []
        contributions: List[FeatureContribution] = []

        if quality_status != BehaviourDataQualityStatus.OK:
            notes.append(
                f"Insufficient or malformed session event data ({quality_status.value}); "
                "returning INCONCLUSIVE without fabricating a score."
            )
            return BehaviourSignalStatus.INCONCLUSIVE, None, contributions, notes

        notes.append(
            "Experimental rule-based baseline; behavioural anomalies do not prove fraud or impersonation."
        )

        # 1. Request burst contribution
        if features.max_burst_events >= self.config.burst_count_threshold:
            burst_contrib = min(0.45, 0.25 + 0.05 * (features.max_burst_events - self.config.burst_count_threshold))
            burst_exp = (
                f"Detected {features.max_burst_events} events within {self.config.burst_window_seconds}s "
                f"(threshold={self.config.burst_count_threshold}); elevated rapid-burst activity."
            )
        else:
            burst_contrib = 0.0
            burst_exp = (
                f"Peak burst of {features.max_burst_events} events within {self.config.burst_window_seconds}s "
                "is within normal bounds."
            )
        contributions.append(
            FeatureContribution("max_burst_events", features.max_burst_events, round(burst_contrib, 4), burst_exp)
        )

        # 2. Failure ratio contribution
        if features.failure_ratio > 0.25:
            fail_contrib = min(0.45, features.failure_ratio * 0.6)
            fail_exp = (
                f"Elevated failure ratio ({features.failure_ratio:.2f}; {features.failed_event_count}/"
                f"{features.events_analyzed} failed events) may indicate repeated failed attempts or retries."
            )
        else:
            fail_contrib = 0.0
            fail_exp = f"Failure ratio ({features.failure_ratio:.2f}) is within normal bounds."
        contributions.append(
            FeatureContribution("failure_ratio", features.failure_ratio, round(fail_contrib, 4), fail_exp)
        )

        # 3. Ultra-short automated session duration contribution
        if features.session_duration_seconds < self.config.short_session_seconds and features.events_analyzed >= 3:
            dur_contrib = 0.20
            dur_exp = (
                f"Session completed {features.events_analyzed} events in {features.session_duration_seconds:.3f}s "
                f"(< {self.config.short_session_seconds}s), consistent with automated pacing."
            )
        else:
            dur_contrib = 0.0
            dur_exp = f"Session duration ({features.session_duration_seconds:.2f}s) is within normal pacing."
        contributions.append(
            FeatureContribution(
                "session_duration_seconds", features.session_duration_seconds, round(dur_contrib, 4), dur_exp
            )
        )

        # 4. Media failure / retry contribution
        if features.failed_media_count > 0:
            media_contrib = min(0.20, 0.10 * features.failed_media_count)
            media_exp = f"{features.failed_media_count} failed media upload/processing event(s) observed."
        else:
            media_contrib = 0.0
            media_exp = "No failed media ingestion events observed."
        contributions.append(
            FeatureContribution("failed_media_count", features.failed_media_count, round(media_contrib, 4), media_exp)
        )

        # 5. Excessive focus/interruption & repeated challenge/retry cautions (bounded; never standalone fraud proof)
        if features.focus_change_count > 0:
            if features.focus_change_count >= 10:
                focus_contrib = 0.12
                focus_exp = (
                    f"Frequent focus/visibility switches ({features.focus_change_count}) observed; "
                    "treated as a mild caution only (tab switching alone is not fraud)."
                )
            else:
                focus_contrib = 0.0
                focus_exp = f"Focus/visibility switches ({features.focus_change_count}) are within normal bounds."
            contributions.append(
                FeatureContribution("focus_change_count", features.focus_change_count, round(focus_contrib, 4), focus_exp)
            )

        if features.challenge_request_count > 0:
            if features.challenge_request_count >= 4:
                ch_contrib = 0.15
                ch_exp = f"Repeated liveness challenge requests ({features.challenge_request_count}) observed."
            else:
                ch_contrib = 0.0
                ch_exp = f"Liveness challenge request count ({features.challenge_request_count}) is within normal bounds."
            contributions.append(
                FeatureContribution("challenge_request_count", features.challenge_request_count, round(ch_contrib, 4), ch_exp)
            )

        total_score = round(min(1.0, max(0.0, sum(c.contribution for c in contributions))), 4)

        if total_score >= self.config.anomalous_threshold:
            status = BehaviourSignalStatus.ANOMALOUS
        elif total_score <= self.config.normal_threshold:
            status = BehaviourSignalStatus.NORMAL
        else:
            status = BehaviourSignalStatus.INCONCLUSIVE

        return status, total_score, contributions, notes
