"""API routes for Step 17: Reports, Audit Logs, and History."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.reports import (
    AuditLogListResponse,
    AuthenticationReportResponse,
    DecisionHistoryResponse,
    SessionCreateRequest,
    SessionHistoryResponse,
    SessionListResponse,
    SessionSummaryResponse,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_reports
from backend.services.reports import ReportsAndHistoryService

router = APIRouter(tags=["Reports, Audit Logs & History"])


@router.post(
    "/sessions",
    response_model=SessionSummaryResponse,
    status_code=201,
    summary="Create a new verification session",
    dependencies=[Depends(rate_limit_reports)],
)
async def create_verification_session(
    payload: Optional[SessionCreateRequest] = None,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    correlation_id: str = Depends(get_correlation_id),
) -> SessionSummaryResponse:
    """Create a new VerificationSession owned by the authenticated user."""
    data = ReportsAndHistoryService.create_session(
        db=db,
        current_user=current_user,
        payload=payload,
        correlation_id=correlation_id,
    )
    return SessionSummaryResponse(
        data=data,
        message="Verification session created.",
        request_id=correlation_id,
    )


@router.get(
    "/sessions",
    response_model=SessionListResponse,
    summary="List verification sessions",
    dependencies=[Depends(rate_limit_reports)],
)
async def list_verification_sessions(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    correlation_id: str = Depends(get_correlation_id),
) -> SessionListResponse:
    """List bounded, RBAC-scoped verification sessions."""
    data = ReportsAndHistoryService.list_sessions(
        db=db,
        current_user=current_user,
        skip=skip,
        limit=limit,
    )
    return SessionListResponse(
        data=data,
        message="Verification sessions retrieved.",
        request_id=correlation_id,
    )


@router.get(
    "/decisions",
    response_model=DecisionHistoryResponse,
    summary="List paginated authentication decision history",
    dependencies=[Depends(rate_limit_reports)],
)
async def list_decision_history(
    session_id: Optional[uuid.UUID] = Query(default=None),
    decision_status: Optional[str] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    correlation_id: str = Depends(get_correlation_id),
) -> DecisionHistoryResponse:
    """Return bounded, deterministic, RBAC-scoped authentication decision history."""
    data = ReportsAndHistoryService.list_decision_history(
        db=db,
        current_user=current_user,
        session_id=session_id,
        decision_status=decision_status,
        start_date=start_date,
        end_date=end_date,
        skip=skip,
        limit=limit,
        correlation_id=correlation_id,
    )
    return DecisionHistoryResponse(
        data=data,
        message="Authentication decision history retrieved.",
        request_id=correlation_id,
    )


@router.get(
    "/sessions/{session_id}/history",
    response_model=SessionHistoryResponse,
    summary="Get verification session history",
    dependencies=[Depends(rate_limit_reports)],
)
async def get_session_history(
    session_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    correlation_id: str = Depends(get_correlation_id),
) -> SessionHistoryResponse:
    """Return lifecycle, analyses, decisions, evidence availability, and permitted audit events for a session."""
    data = ReportsAndHistoryService.get_session_history(
        db=db,
        session_id=session_id,
        current_user=current_user,
        correlation_id=correlation_id,
    )
    return SessionHistoryResponse(
        data=data,
        message="Verification session history retrieved.",
        request_id=correlation_id,
    )


@router.get(
    "/audit-logs",
    response_model=AuditLogListResponse,
    summary="List sanitized, RBAC-scoped audit logs",
    dependencies=[Depends(rate_limit_reports)],
)
async def list_audit_logs(
    resource_reference: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    correlation_id: str = Depends(get_correlation_id),
) -> AuditLogListResponse:
    """Return append-only, redacted audit log entries scoped to user permissions."""
    data = ReportsAndHistoryService.list_audit_logs(
        db=db,
        current_user=current_user,
        resource_reference=resource_reference,
        event_type=event_type,
        start_date=start_date,
        end_date=end_date,
        skip=skip,
        limit=limit,
        correlation_id=correlation_id,
    )
    return AuditLogListResponse(
        data=data,
        message="Audit logs retrieved.",
        request_id=correlation_id,
    )


@router.get(
    "/sessions/{session_id}/report",
    response_model=AuthenticationReportResponse,
    summary="Generate structured JSON authentication assessment report",
    dependencies=[Depends(rate_limit_reports)],
)
async def generate_session_report(
    session_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    correlation_id: str = Depends(get_correlation_id),
) -> AuthenticationReportResponse:
    """Build a structured JSON assessment report strictly from persisted records."""
    data = ReportsAndHistoryService.generate_session_report(
        db=db,
        session_id=session_id,
        current_user=current_user,
        correlation_id=correlation_id,
    )
    return AuthenticationReportResponse(
        data=data,
        message="Structured authentication assessment report generated.",
        request_id=correlation_id,
    )
