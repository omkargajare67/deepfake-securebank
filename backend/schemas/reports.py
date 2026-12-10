"""Pydantic schemas for Step 17: Reports, Audit Logs, and History APIs."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse

REPORT_DISCLAIMER = (
    "Structured assessment report generated from persisted verification records only. "
    "Current AI modality and fusion outputs are experimental, uncalibrated, and not "
    "production-approved; this report does not independently guarantee identity or "
    "absence of fraud."
)


class SessionCreateRequest(BaseModel):
    """Request payload to create a new verification session."""

    verification_type: str = Field(
        default="multimodal_auth",
        description="Verification workflow type (e.g., 'video_kyc', 'multimodal_auth')",
    )
    session_reference: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional client reference; generated server-side if omitted.",
    )

    model_config = ConfigDict(extra="ignore")


class SessionSummaryItem(BaseModel):
    """Sanitized verification session summary item."""

    session_id: uuid.UUID
    session_reference: str
    verification_type: str
    session_status: str
    created_at: datetime
    updated_at: datetime


class SessionSummaryResponse(APIResponse[SessionSummaryItem]):
    """Standard API response envelope for a single verification session."""

    pass


class SessionListData(BaseModel):
    """Paginated verification session list payload."""

    items: List[SessionSummaryItem]
    total: int = Field(ge=0)
    skip: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)


class SessionListResponse(APIResponse[SessionListData]):
    """Standard API response envelope for listing verification sessions."""

    pass


class DecisionHistoryItem(BaseModel):
    """Cross-session decision history item."""

    decision_id: uuid.UUID
    session_id: uuid.UUID
    session_reference: Optional[str] = None
    decision_status: str = Field(
        description="'APPROVED', 'REJECTED', 'ABSTAIN', 'REVIEW_REQUIRED', or 'STEP_UP_REQUIRED'"
    )
    persisted_outcome: str = Field(
        description="DB DecisionOutcome: 'approve', 'reject', or 'manual_review'"
    )
    safe_next_action: str
    evidence_quality: str
    reason_codes: List[str] = Field(default_factory=list)
    policy_version: Optional[str] = None
    risk_score_100: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DecisionHistoryData(BaseModel):
    """Paginated decision history payload."""

    items: List[DecisionHistoryItem]
    total: int = Field(ge=0)
    skip: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)


class DecisionHistoryResponse(APIResponse[DecisionHistoryData]):
    """Standard API response envelope for decision history."""

    pass


class AuditLogItem(BaseModel):
    """Sanitized, append-only audit log entry."""

    audit_id: uuid.UUID
    actor_user_id: Optional[uuid.UUID] = None
    event_type: str
    resource_type: Optional[str] = None
    resource_reference: Optional[str] = None
    outcome: str
    timestamp: datetime
    correlation_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(from_attributes=True)


class AuditLogListData(BaseModel):
    """Paginated audit log payload."""

    items: List[AuditLogItem]
    total: int = Field(ge=0)
    skip: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)


class AuditLogListResponse(APIResponse[AuditLogListData]):
    """Standard API response envelope for audit logs."""

    pass


class SessionAnalysisSummary(BaseModel):
    """Sanitized summary of a persisted AnalysisResult (no raw media or paths)."""

    analysis_id: uuid.UUID
    analysis_type: str
    status: str
    predicted_class: Optional[str] = None
    fake_probability: Optional[float] = None
    confidence: Optional[float] = None
    risk_score: Optional[float] = None
    is_experimental: bool = True
    is_calibrated: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    model_loaded: Optional[bool] = None
    preprocessing_succeeded: Optional[bool] = None
    inference_completed: Optional[bool] = None
    face_detected: Optional[bool] = None
    quality_status: Optional[str] = None
    challenge_type: Optional[str] = None
    challenge_completed: Optional[bool] = None
    presentation_attack_suspected: Optional[bool] = None
    risk_level: Optional[str] = None
    evidence_coverage: Optional[float] = None
    events_analyzed: Optional[int] = None
    created_at: datetime


class SessionDecisionSummary(BaseModel):
    """Sanitized summary of a persisted AuthenticationDecision."""

    decision_id: uuid.UUID
    decision_status: str
    persisted_outcome: str
    safe_next_action: str
    evidence_quality: str
    reason_codes: List[str] = Field(default_factory=list)
    decision_reasons: List[str] = Field(default_factory=list)
    policy_version: Optional[str] = None
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    created_at: datetime


class SessionHistoryData(BaseModel):
    """Comprehensive verification session history without raw media, secrets, or paths."""

    session_id: uuid.UUID
    session_reference: str
    user_id: Optional[uuid.UUID] = None
    verification_type: str
    session_status: str
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None
    media_asset_count: int = Field(ge=0)
    media_types_present: List[str] = Field(default_factory=list)
    evidence_availability: Dict[str, str] = Field(default_factory=dict)
    analyses: List[SessionAnalysisSummary] = Field(default_factory=list)
    decisions: List[SessionDecisionSummary] = Field(default_factory=list)
    audit_events: List[AuditLogItem] = Field(default_factory=list)


class SessionHistoryResponse(APIResponse[SessionHistoryData]):
    """Standard API response envelope for verification session history."""

    pass


class ModalityEvidenceSummary(BaseModel):
    """Modality-level evidence summary for the structured assessment report."""

    modality: str
    availability: str
    analysis_count: int = Field(ge=0)
    latest_status: Optional[str] = None
    latest_predicted_class: Optional[str] = None
    is_experimental: bool = True
    is_calibrated: bool = False
    notes: List[str] = Field(default_factory=list)


class AuthenticationReportData(BaseModel):
    """Structured JSON authentication assessment report built from persisted records only."""

    report_id: uuid.UUID
    generated_at: datetime
    session_id: uuid.UUID
    session_reference: str
    verification_type: str
    session_status: str
    report_status: str = Field(
        description="'APPROVED', 'REJECTED', 'ABSTAIN', 'REVIEW_REQUIRED', 'STEP_UP_REQUIRED', or 'NO_DECISION_AVAILABLE'"
    )
    latest_decision_id: Optional[uuid.UUID] = None
    decision_status: Optional[str] = None
    persisted_outcome: Optional[str] = None
    safe_next_action: Optional[str] = None
    evidence_quality: Optional[str] = None
    policy_version: Optional[str] = None
    risk_score_100: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    reason_codes: List[str] = Field(default_factory=list)
    explanations: List[str] = Field(default_factory=list)
    evidence_by_modality: Dict[str, ModalityEvidenceSummary] = Field(default_factory=dict)
    media_asset_count: int = Field(ge=0)
    analysis_count: int = Field(ge=0)
    decision_count: int = Field(ge=0)
    audit_event_count: int = Field(ge=0)
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    limitations: List[str] = Field(default_factory=list)
    disclaimer: str = Field(default=REPORT_DISCLAIMER)


class AuthenticationReportResponse(APIResponse[AuthenticationReportData]):
    """Standard API response envelope for structured authentication assessment reports."""

    pass
