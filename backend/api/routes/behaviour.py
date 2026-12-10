"""Behavioural signal analysis API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.behaviour import (
    BehaviourAnalysisListItem,
    BehaviourAnalysisListResponse,
    BehaviourAnalysisRequest,
    BehaviourAnalysisResponse,
    BehaviourCapabilitiesResponse,
    BehaviourEventsAckData,
    BehaviourEventsAckResponse,
    BehaviourEventsBatchRequest,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_inference
from backend.services.behaviour import (
    BehaviourBackendService,
    serialize_behaviour_analysis_to_data,
)

router = APIRouter(tags=["Behavioural Signal Analysis"])


@router.get(
    "/media/capabilities/behaviour",
    response_model=BehaviourCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="Behavioural signal analysis capabilities",
    description="Exposes safe operational indicators for behavioural signal analysis.",
)
def get_behaviour_capabilities() -> BehaviourCapabilitiesResponse:
    """Return safe behavioural signal capability status."""
    svc = BehaviourBackendService()
    return BehaviourCapabilitiesResponse(
        success=True,
        data=svc.get_capabilities(),
        message="Behavioural analysis capabilities retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/sessions/{session_id}/behaviour/events",
    response_model=BehaviourEventsAckResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rate_limit_inference)],
    summary="Record sanitized session behavioural interaction events",
    description="Accepts bounded, non-PII navigation/focus/retry metadata for server-side behavioural analysis.",
)
def record_behaviour_events(
    session_id: uuid.UUID,
    payload: BehaviourEventsBatchRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> BehaviourEventsAckResponse:
    """Persist a bounded batch of sanitized behavioural events for an authorized session."""
    svc = BehaviourBackendService()
    ack = svc.record_session_events(
        db=db,
        session_id=session_id,
        current_user=current_user,
        payload=payload,
    )
    return BehaviourEventsAckResponse(
        success=True,
        data=BehaviourEventsAckData(**ack),
        message="Behavioural interaction events recorded.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/sessions/{session_id}/analyze/behaviour",
    response_model=BehaviourAnalysisResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_inference)],
    summary="Analyze verification session behavioural signals",
    description=(
        "Computes privacy-minimized aggregate behavioural signals from server-side session "
        "activity metadata. Experimental signal only; does not authenticate a user."
    ),
)
def analyze_session_behaviour(
    session_id: uuid.UUID,
    payload: Optional[BehaviourAnalysisRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> BehaviourAnalysisResponse:
    """Run behavioural signal analysis on an authorized verification session."""
    svc = BehaviourBackendService()
    analysis = svc.analyze_session(
        db=db,
        session_id=session_id,
        current_user=current_user,
        request_params=payload,
    )
    return BehaviourAnalysisResponse(
        success=True,
        data=serialize_behaviour_analysis_to_data(analysis),
        message="Behavioural signal analysis completed.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/behaviour-analyses/{analysis_id}",
    response_model=BehaviourAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve single behavioural analysis result",
    description="Fetch stored behavioural analysis record enforcing IDOR and RBAC protections.",
)
def get_behaviour_analysis(
    analysis_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> BehaviourAnalysisResponse:
    """Retrieve a single behavioural analysis record."""
    svc = BehaviourBackendService()
    analysis = svc.get_analysis_result(
        db=db,
        analysis_id=analysis_id,
        current_user=current_user,
    )
    return BehaviourAnalysisResponse(
        success=True,
        data=serialize_behaviour_analysis_to_data(analysis),
        message="Behavioural analysis result retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/sessions/{session_id}/behaviour-analyses",
    response_model=BehaviourAnalysisListResponse,
    status_code=status.HTTP_200_OK,
    summary="List behavioural analyses for verification session",
    description="Return all behavioural analysis records for an authorized session with bounded pagination.",
)
def list_session_behaviour_analyses(
    session_id: uuid.UUID,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> BehaviourAnalysisListResponse:
    """List behavioural analyses for a verification session."""
    svc = BehaviourBackendService()
    analyses = svc.list_session_analyses(
        db=db,
        session_id=session_id,
        current_user=current_user,
        skip=skip,
        limit=limit,
    )
    items = []
    for a in analyses:
        details = a.details_json or {}
        items.append(
            BehaviourAnalysisListItem(
                behaviour_analysis_id=a.id,
                session_id=a.session_id,
                signal_status=details.get("signal_status", a.predicted_class),
                behaviour_score=details.get("behaviour_score"),
                data_quality_status=details.get("data_quality_status"),
                events_analyzed=int(details.get("events_analyzed", 0)),
                is_experimental=bool(details.get("is_experimental", True)),
                analysis_status=a.status.value,
                created_at=a.created_at,
            )
        )
    return BehaviourAnalysisListResponse(
        success=True,
        data=items,
        message=f"Retrieved {len(items)} behavioural analyses.",
        request_id=get_correlation_id(),
    )
