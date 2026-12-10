"""Pydantic schemas for the Authentication Decision Engine API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse

DECISION_DISCLAIMER = (
    "Policy evaluation result only. Current AI modality and fusion outputs are experimental, "
    "uncalibrated, and not production-approved; automated approval and rejection are disabled."
)


class DecisionEvaluationRequest(BaseModel):
    """Optional policy evaluation parameters (client scores/decisions are never accepted)."""

    step_up_available: bool = Field(
        default=False,
        description="Whether an independent step-up verification channel is available for this session.",
    )
    max_evidence_age_seconds: int = Field(
        default=900,
        ge=30,
        le=86400,
        description="Maximum allowed age in seconds for analysis evidence freshness.",
    )

    model_config = ConfigDict(extra="ignore")


class AuthenticationDecisionData(BaseModel):
    """Structured authentication decision assessment."""

    decision_id: uuid.UUID
    session_id: uuid.UUID
    decision_status: str = Field(
        description="'APPROVED', 'REJECTED', 'ABSTAIN', 'REVIEW_REQUIRED', or 'STEP_UP_REQUIRED'"
    )
    persisted_outcome: str = Field(description="DB DecisionOutcome: 'approve', 'reject', or 'manual_review'")
    safe_next_action: str
    evidence_quality: str
    modality_availability: Dict[str, str]
    evidence_summary: Dict[str, Any]
    inclusion_exclusion_reasons: List[Dict[str, Any]]
    decision_reasons: List[str]
    reason_codes: List[str]
    risk_score_100: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Calibrated risk score [0, 100] (None unless calibrated and production-approved)",
    )
    ai_fake_probability: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="AI-estimated probability [0, 1] that the KYC submission is fake or AI-generated",
    )
    ai_real_probability: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="AI-estimated probability [0, 1] that the KYC submission is a real person",
    )
    ai_suggested_verdict: Optional[str] = Field(
        default=None,
        description="Threshold-based AI verdict: 'REAL_PERSON', 'UNCERTAIN_BORDERLINE', or 'FAKE_AI_GENERATED'",
    )
    probability_thresholds: Dict[str, float] = Field(
        default_factory=lambda: {
            "real_max_fake_probability": 0.25,
            "fake_min_fake_probability": 0.75,
        },
        description="Configured fake-probability thresholds for REAL_PERSON vs FAKE_AI_GENERATED classification",
    )
    policy_version: str
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    created_at: datetime
    disclaimer: str = Field(default=DECISION_DISCLAIMER)

    model_config = ConfigDict(from_attributes=True)


class AuthenticationDecisionResponse(APIResponse[AuthenticationDecisionData]):
    """Standard API response envelope for authentication decision assessment."""
    pass


class AuthenticationDecisionListItem(BaseModel):
    """Summary item for listing authentication decisions in a session."""

    decision_id: uuid.UUID
    session_id: uuid.UUID
    decision_status: str
    persisted_outcome: str
    safe_next_action: str
    evidence_quality: str
    policy_version: Optional[str] = None
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    created_at: datetime


class AuthenticationDecisionListResponse(APIResponse[List[AuthenticationDecisionListItem]]):
    """Standard API response envelope for listing authentication decisions."""
    pass


class DecisionCapabilitiesData(BaseModel):
    """Safe operational capability indicator for the authentication decision engine."""

    available: bool = True
    automated_approval_enabled: bool = False
    automated_rejection_enabled: bool = False
    policy_version: str
    is_production_approved: bool = False
    status_message: str


class DecisionCapabilitiesResponse(APIResponse[DecisionCapabilitiesData]):
    """API response envelope for decision engine capabilities."""
    pass
