"""Authentication Decision Engine API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.decision import (
    AuthenticationDecisionListItem,
    AuthenticationDecisionListResponse,
    AuthenticationDecisionResponse,
    DecisionCapabilitiesResponse,
    DecisionEvaluationRequest,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_decision
from backend.services.decision import (
    DecisionBackendService,
    serialize_decision_to_data,
)

router = APIRouter(tags=["Authentication Decision Engine"])


@router.get(
    "/media/capabilities/decision",
    response_model=DecisionCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="Authentication decision engine capabilities",
    description="Exposes safe operational indicators and policy constraints for the decision engine.",
)
def get_decision_capabilities() -> DecisionCapabilitiesResponse:
    """Return safe decision engine capability status."""
    svc = DecisionBackendService()
    return DecisionCapabilitiesResponse(
        success=True,
        data=svc.get_capabilities(),
        message="Authentication decision engine capabilities retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/sessions/{session_id}/decision",
    response_model=AuthenticationDecisionResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_decision)],
    summary="Evaluate authentication policy for a verification session",
    description=(
        "Evaluates trusted server-side modality and fusion evidence against strict "
        "calibration, freshness, and production-approval policy rules."
    ),
)
def evaluate_session_decision(
    session_id: uuid.UUID,
    payload: Optional[DecisionEvaluationRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AuthenticationDecisionResponse:
    """Run authentication policy evaluation on an authorized session."""
    svc = DecisionBackendService()
    decision, snapshot = svc.evaluate_session(
        db=db,
        session_id=session_id,
        current_user=current_user,
        request_params=payload,
    )
    return AuthenticationDecisionResponse(
        success=True,
        data=serialize_decision_to_data(decision, snapshot),
        message="Authentication policy evaluation completed.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/decisions/{decision_id}",
    response_model=AuthenticationDecisionResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve single authentication decision",
    description="Fetch stored authentication decision record enforcing IDOR and RBAC protections.",
)
def get_authentication_decision(
    decision_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AuthenticationDecisionResponse:
    """Retrieve a single authentication decision record."""
    svc = DecisionBackendService()
    decision, snapshot = svc.get_decision(
        db=db,
        decision_id=decision_id,
        current_user=current_user,
    )
    return AuthenticationDecisionResponse(
        success=True,
        data=serialize_decision_to_data(decision, snapshot),
        message="Authentication decision retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/sessions/{session_id}/decisions",
    response_model=AuthenticationDecisionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List authentication decisions for verification session",
    description="Return all authentication decisions for an authorized session with bounded pagination.",
)
def list_session_decisions(
    session_id: uuid.UUID,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AuthenticationDecisionListResponse:
    """List authentication decisions for a verification session."""
    svc = DecisionBackendService()
    rows = svc.list_session_decisions(
        db=db,
        session_id=session_id,
        current_user=current_user,
        skip=skip,
        limit=limit,
    )
    items = []
    for dec, snap in rows:
        data = serialize_decision_to_data(dec, snap)
        items.append(
            AuthenticationDecisionListItem(
                decision_id=data.decision_id,
                session_id=data.session_id,
                decision_status=data.decision_status,
                persisted_outcome=data.persisted_outcome,
                safe_next_action=data.safe_next_action,
                evidence_quality=data.evidence_quality,
                policy_version=data.policy_version,
                is_experimental=data.is_experimental,
                is_calibrated=data.is_calibrated,
                is_production_approved=data.is_production_approved,
                created_at=data.created_at,
            )
        )
    return AuthenticationDecisionListResponse(
        success=True,
        data=items,
        message=f"Retrieved {len(items)} authentication decisions.",
        request_id=get_correlation_id(),
    )
