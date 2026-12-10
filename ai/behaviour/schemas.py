"""Typed configuration, enums, and privacy-minimized data structures for behavioural signal analysis."""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


class BehaviourSignalStatus(str, enum.Enum):
    """Categorical behavioural signal assessment."""

    NORMAL = "NORMAL"
    ANOMALOUS = "ANOMALOUS"
    INCONCLUSIVE = "INCONCLUSIVE"


class BehaviourDataQualityStatus(str, enum.Enum):
    """Quality and sufficiency status of session event data."""

    OK = "ok"
    INSUFFICIENT_DATA = "insufficient_data"
    MALFORMED_EVENTS = "malformed_events"


@dataclass
class BehaviourConfig:
    """Bounded configuration for deterministic behavioural feature extraction and scoring."""

    min_events_required: int = 2
    max_events: int = 500
    burst_window_seconds: float = 2.0
    burst_count_threshold: int = 5
    short_session_seconds: float = 1.0
    anomalous_threshold: float = 0.60
    normal_threshold: float = 0.35

    def validate(self) -> None:
        if self.min_events_required < 1:
            raise ValueError("min_events_required must be >= 1.")
        if self.max_events < self.min_events_required:
            raise ValueError("max_events must be >= min_events_required.")
        if self.burst_window_seconds <= 0:
            raise ValueError("burst_window_seconds must be > 0.")
        if not (0.0 < self.normal_threshold < self.anomalous_threshold < 1.0):
            raise ValueError("Thresholds must satisfy 0 < normal_threshold < anomalous_threshold < 1.")


@dataclass
class BehaviourEvent:
    """Sanitized, non-PII session activity event for aggregate behavioural analysis.

    Never stores keystrokes, passwords, OTPs, form contents, or raw media payloads.
    """

    event_category: str  # e.g., "session_lifecycle", "media_upload", "analysis", "security_audit", "navigation", "focus_visibility", "liveness_challenge"
    outcome: str         # e.g., "success", "failure", "pending", "completed", "interrupted"
    timestamp: Optional[datetime]
    event_action: str = ""
    duration_ms: Optional[float] = None


@dataclass
class BehaviourFeatures:
    """Deterministic aggregate session-level behavioural features."""

    events_analyzed: int
    malformed_events_ignored: int
    session_duration_seconds: float
    mean_interval_seconds: float
    min_interval_seconds: float
    std_interval_seconds: float
    max_burst_events: int
    failed_event_count: int
    failure_ratio: float
    media_upload_count: int
    failed_media_count: int
    median_interval_seconds: float = 0.0
    rapid_action_count: int = 0
    repeated_action_count: int = 0
    upload_retry_count: int = 0
    verification_retry_count: int = 0
    focus_change_count: int = 0
    total_inactive_seconds: float = 0.0
    session_interruption_count: int = 0
    challenge_request_count: int = 0
    evidence_coverage: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FeatureContribution:
    """Explainable contribution of a single behavioural signal."""

    feature_name: str
    value: Any
    contribution: float
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BehaviourAssessment:
    """Structured output of the behavioural signal analysis subsystem."""

    signal_status: BehaviourSignalStatus
    behaviour_score: Optional[float]  # Uncalibrated heuristic score [0, 1] (None if INCONCLUSIVE)
    features_used: List[str]
    feature_explanations: List[Dict[str, Any]]
    data_quality_status: BehaviourDataQualityStatus
    events_analyzed: int
    method_version: str
    is_synthetic: bool
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    features_summary: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    risk_level: str = "INCONCLUSIVE"
    risk_indicators: List[Dict[str, Any]] = field(default_factory=list)
    evidence_coverage: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["signal_status"] = self.signal_status.value
        d["data_quality_status"] = self.data_quality_status.value
        return d
