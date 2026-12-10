"""Pydantic schemas for behavioural signal analysis API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse

BEHAVIOUR_DISCLAIMER = (
    "Experimental behavioural signal only; heuristic score is not a fraud probability. "
    "Behavioural anomalies do not prove fraud or impersonation and cannot authenticate a user."
)


class BehaviourEventInput(BaseModel):
    """Sanitized, non-PII client interaction event (no keystrokes, form values, or client scores)."""

    event_category: Literal["navigation", "focus_visibility", "media_upload", "analysis"]
    event_action: Literal[
        "step_navigate",
        "tab_hidden",
        "tab_visible",
        "window_blur",
        "window_focus",
        "inactive_period",
        "upload_retry",
        "analysis_retry",
    ]
    outcome: Literal["success", "failure", "interrupted"] = "success"
    timestamp: datetime
    duration_ms: Optional[float] = Field(default=None, ge=0.0, le=86_400_000.0)

    model_config = ConfigDict(extra="ignore")


class BehaviourEventsBatchRequest(BaseModel):
    """Bounded batch of sanitized session interaction events."""

    events: List[BehaviourEventInput] = Field(..., min_length=1, max_length=50)

    model_config = ConfigDict(extra="ignore")


class BehaviourEventsAckData(BaseModel):
    """Acknowledgement for persisted sanitized behavioural telemetry."""

    session_id: uuid.UUID
    accepted_count: int = Field(ge=0)
    ignored_count: int = Field(ge=0)


class BehaviourEventsAckResponse(APIResponse[BehaviourEventsAckData]):
    """Standard API response envelope for behavioural telemetry ingestion."""
    pass


class BehaviourAnalysisRequest(BaseModel):
    """Optional server-side analysis parameters (client scores/events are never accepted)."""

    max_events: int = Field(default=500, ge=2, le=500, description="Bounded event limit")
    min_events_required: int = Field(default=2, ge=1, le=20, description="Minimum events required")

    model_config = ConfigDict(extra="ignore")


class BehaviourPredictionData(BaseModel):
    """Structured privacy-minimized behavioural assessment result."""

    behaviour_analysis_id: uuid.UUID
    session_id: uuid.UUID
    signal_status: str = Field(description="'NORMAL', 'ANOMALOUS', or 'INCONCLUSIVE'")
    behaviour_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Uncalibrated heuristic score (None if INCONCLUSIVE; not a fraud probability)",
    )
    features_used: List[str] = Field(default_factory=list)
    feature_explanations: List[Dict[str, Any]] = Field(default_factory=list)
    data_quality_status: str = Field(description="'ok', 'insufficient_data', or 'malformed_events'")
    events_analyzed: int = Field(default=0, ge=0)
    method_version: str
    is_synthetic: bool = False
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    analysis_status: str
    execution_time_ms: Optional[float] = None
    created_at: datetime
    risk_level: str = Field(default="INCONCLUSIVE")
    risk_indicators: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    disclaimer: str = Field(default=BEHAVIOUR_DISCLAIMER)
    details: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)


class BehaviourAnalysisResponse(APIResponse[BehaviourPredictionData]):
    """Standard API response envelope for behavioural signal analysis."""
    pass


class BehaviourAnalysisListItem(BaseModel):
    """Summary item for listing behavioural analyses in a session."""

    behaviour_analysis_id: uuid.UUID
    session_id: uuid.UUID
    signal_status: Optional[str] = None
    behaviour_score: Optional[float] = None
    data_quality_status: Optional[str] = None
    events_analyzed: int = 0
    is_experimental: bool = True
    analysis_status: str
    created_at: datetime


class BehaviourAnalysisListResponse(APIResponse[List[BehaviourAnalysisListItem]]):
    """Standard API response envelope for listing behavioural analyses."""
    pass


class BehaviourCapabilitiesData(BaseModel):
    """Safe operational capability indicator for behavioural signal analysis."""

    available: bool = True
    is_production_approved: bool = False
    is_calibrated: bool = False
    method_version: str
    status_message: str


class BehaviourCapabilitiesResponse(APIResponse[BehaviourCapabilitiesData]):
    """API response envelope for behavioural analysis capabilities."""
    pass
