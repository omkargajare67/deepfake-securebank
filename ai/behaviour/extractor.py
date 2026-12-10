"""Deterministic, privacy-preserving behavioural feature extraction from session events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Tuple

import numpy as np

from ai.behaviour.schemas import (
    BehaviourConfig,
    BehaviourDataQualityStatus,
    BehaviourEvent,
    BehaviourFeatures,
)

# Strictly allowlisted event categories and outcomes
_ALLOWED_CATEGORIES = {
    "session_lifecycle",
    "media_upload",
    "analysis",
    "security_audit",
    "navigation",
    "focus_visibility",
    "liveness_challenge",
}
_FAILED_OUTCOMES = {"failure", "failed", "error"}


class BehaviourFeatureExtractor:
    """Extracts bounded, deterministic aggregate features from session activity events."""

    def __init__(self, config: BehaviourConfig | None = None) -> None:
        self.config = config or BehaviourConfig()
        self.config.validate()

    @staticmethod
    def _normalize_timestamp(ts: object) -> datetime | None:
        if not isinstance(ts, datetime):
            return None
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)

    def extract(
        self, events: List[BehaviourEvent]
    ) -> Tuple[BehaviourFeatures, BehaviourDataQualityStatus]:
        """Extract deterministic aggregate features from bounded session events."""
        valid_records: List[Tuple[datetime, str, str, str, float]] = []
        seen_keys = set()
        malformed_count = 0

        # Bound event processing to config.max_events
        for ev in events[: self.config.max_events]:
            if not isinstance(ev, BehaviourEvent):
                malformed_count += 1
                continue
            norm_ts = self._normalize_timestamp(ev.timestamp)
            if norm_ts is None:
                malformed_count += 1
                continue
            cat = str(ev.event_category or "").strip().lower()
            if cat not in _ALLOWED_CATEGORIES:
                cat = "session_lifecycle"
            out = str(ev.outcome or "").strip().lower()
            action = str(getattr(ev, "event_action", "") or "").strip().lower()[:64]
            dur_ms = getattr(ev, "duration_ms", None)
            dur_val = float(dur_ms) if isinstance(dur_ms, (int, float)) and 0.0 <= float(dur_ms) <= 86_400_000.0 else 0.0

            # Deduplicate identical timestamp+category+action+outcome tuples
            dedup_key = (norm_ts.isoformat(), cat, action, out)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            valid_records.append((norm_ts, cat, out, action, dur_val))

        # Sort deterministically by timestamp, category, outcome (handles out-of-order events)
        valid_records.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
        n_valid = len(valid_records)

        if n_valid == 0 and malformed_count > 0:
            return (
                BehaviourFeatures(
                    events_analyzed=0,
                    malformed_events_ignored=malformed_count,
                    session_duration_seconds=0.0,
                    mean_interval_seconds=0.0,
                    min_interval_seconds=0.0,
                    std_interval_seconds=0.0,
                    max_burst_events=0,
                    failed_event_count=0,
                    failure_ratio=0.0,
                    media_upload_count=0,
                    failed_media_count=0,
                ),
                BehaviourDataQualityStatus.MALFORMED_EVENTS,
            )

        if n_valid < self.config.min_events_required:
            failed_cnt = sum(1 for _, _, out, _, _ in valid_records if out in _FAILED_OUTCOMES)
            media_cnt = sum(1 for _, cat, _, _, _ in valid_records if cat == "media_upload")
            failed_media = sum(
                1 for _, cat, out, _, _ in valid_records if cat == "media_upload" and out in _FAILED_OUTCOMES
            )
            return (
                BehaviourFeatures(
                    events_analyzed=n_valid,
                    malformed_events_ignored=malformed_count,
                    session_duration_seconds=0.0,
                    mean_interval_seconds=0.0,
                    min_interval_seconds=0.0,
                    std_interval_seconds=0.0,
                    max_burst_events=n_valid,
                    failed_event_count=failed_cnt,
                    failure_ratio=round(failed_cnt / max(1, n_valid), 4),
                    media_upload_count=media_cnt,
                    failed_media_count=failed_media,
                    evidence_coverage=round(min(1.0, n_valid / 6.0), 4),
                ),
                BehaviourDataQualityStatus.INSUFFICIENT_DATA,
            )

        timestamps_sec = np.array([r[0].timestamp() for r in valid_records], dtype=np.float64)
        duration_s = float(max(0.0, timestamps_sec[-1] - timestamps_sec[0]))

        intervals = np.diff(timestamps_sec)
        intervals = np.maximum(intervals, 0.0)
        mean_int = float(np.mean(intervals))
        median_int = float(np.median(intervals))
        min_int = float(np.min(intervals))
        std_int = float(np.std(intervals))
        rapid_action_count = int(np.sum(intervals < 0.5))

        repeated_action_count = 0
        for i in range(1, n_valid):
            if (
                valid_records[i][1] == valid_records[i - 1][1]
                and valid_records[i][3] == valid_records[i - 1][3]
                and (timestamps_sec[i] - timestamps_sec[i - 1]) < 2.0
            ):
                repeated_action_count += 1

        # Sliding-window burst detection
        max_burst = 1
        left = 0
        win = self.config.burst_window_seconds
        for right in range(n_valid):
            while timestamps_sec[right] - timestamps_sec[left] > win:
                left += 1
            max_burst = max(max_burst, right - left + 1)

        failed_cnt = sum(1 for _, _, out, _, _ in valid_records if out in _FAILED_OUTCOMES)
        failure_ratio = failed_cnt / float(n_valid)
        media_cnt = sum(1 for _, cat, _, _, _ in valid_records if cat == "media_upload")
        failed_media = sum(
            1 for _, cat, out, _, _ in valid_records if cat == "media_upload" and out in _FAILED_OUTCOMES
        )
        upload_retry_count = max(0, media_cnt - 2) + sum(
            1 for _, cat, _, act, _ in valid_records if cat == "media_upload" and act == "upload_retry"
        )
        analysis_cnt = sum(1 for _, cat, _, _, _ in valid_records if cat == "analysis")
        verification_retry_count = max(0, analysis_cnt - 5) + sum(
            1 for _, cat, out, _, _ in valid_records if cat == "analysis" and out in _FAILED_OUTCOMES
        )
        focus_change_count = sum(1 for _, cat, _, _, _ in valid_records if cat == "focus_visibility")
        total_inactive_seconds = round(
            sum(dur for _, cat, _, act, dur in valid_records if cat == "focus_visibility" or act == "inactive_period") / 1000.0,
            3,
        )
        session_interruption_count = sum(
            1 for _, _, out, act, _ in valid_records if out == "interrupted" or act in ("tab_hidden", "window_blur")
        )
        challenge_request_count = sum(
            1 for _, cat, _, act, _ in valid_records if cat == "liveness_challenge" and act in ("issued", "")
        )
        evidence_coverage = round(min(1.0, n_valid / 6.0), 4)

        features = BehaviourFeatures(
            events_analyzed=n_valid,
            malformed_events_ignored=malformed_count,
            session_duration_seconds=round(duration_s, 4),
            mean_interval_seconds=round(mean_int, 4),
            min_interval_seconds=round(min_int, 4),
            std_interval_seconds=round(std_int, 4),
            max_burst_events=int(max_burst),
            failed_event_count=int(failed_cnt),
            failure_ratio=round(failure_ratio, 4),
            media_upload_count=int(media_cnt),
            failed_media_count=int(failed_media),
            median_interval_seconds=round(median_int, 4),
            rapid_action_count=rapid_action_count,
            repeated_action_count=repeated_action_count,
            upload_retry_count=upload_retry_count,
            verification_retry_count=verification_retry_count,
            focus_change_count=focus_change_count,
            total_inactive_seconds=total_inactive_seconds,
            session_interruption_count=session_interruption_count,
            challenge_request_count=challenge_request_count,
            evidence_coverage=evidence_coverage,
        )
        return features, BehaviourDataQualityStatus.OK
