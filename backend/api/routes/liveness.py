"""Facial liveness detection API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.liveness import (
    LivenessAnalysisListItem,
    LivenessAnalysisListResponse,
    LivenessAnalysisRequest,
    LivenessAnalysisResponse,
    LivenessCapabilitiesResponse,
    LivenessChallengeData,
    LivenessChallengeResponse,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_inference
from backend.services.liveness import (
    LivenessBackendService,
    serialize_liveness_analysis_to_data,
)

router = APIRouter(tags=["Facial Liveness Detection"])


@router.get(
    "/media/capabilities/liveness",
    response_model=LivenessCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="Facial liveness subsystem capabilities",
    description="Exposes safe operational indicators for facial liveness analysis without leaking filesystem paths.",
)
def get_liveness_capabilities() -> LivenessCapabilitiesResponse:
    """Return safe facial liveness capability status."""
    svc = LivenessBackendService()
    return LivenessCapabilitiesResponse(
        success=True,
        data=svc.get_capabilities(),
        message="Facial liveness capabilities retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/sessions/{session_id}/liveness-challenge",
    response_model=LivenessChallengeResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_inference)],
    summary="Generate randomized active liveness challenge",
    description="Issues a single-use, expiring, session-bound active liveness challenge instruction.",
)
def create_liveness_challenge(
    session_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> LivenessChallengeResponse:
    """Create a randomized active liveness challenge for an authorized session."""
    svc = LivenessBackendService()
    data = svc.create_challenge(db=db, session_id=session_id, current_user=current_user)
    return LivenessChallengeResponse(
        success=True,
        data=LivenessChallengeData(**data),
        message="Active liveness challenge generated.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/media/{asset_id}/analyze/liveness",
    response_model=LivenessAnalysisResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_inference)],
    summary="Analyze stored video asset for facial liveness",
    description=(
        "Evaluates an authorized video asset for presentation-attack / liveness cues "
        "(LIVE, SPOOF, or INCONCLUSIVE). Experimental signal only; does not authenticate a user."
    ),
)
def analyze_video_liveness(
    asset_id: uuid.UUID,
    payload: Optional[LivenessAnalysisRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> LivenessAnalysisResponse:
    """Run facial liveness analysis on a stored video asset."""
    svc = LivenessBackendService()
    analysis = svc.analyze_media_asset(
        db=db,
        asset_id=asset_id,
        current_user=current_user,
        request_params=payload,
    )
    return LivenessAnalysisResponse(
        success=True,
        data=serialize_liveness_analysis_to_data(analysis),
        message="Facial liveness analysis completed.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/liveness-analyses/{analysis_id}",
    response_model=LivenessAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve single facial liveness analysis result",
    description="Fetch stored liveness analysis record enforcing IDOR and RBAC protections.",
)
def get_liveness_analysis(
    analysis_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> LivenessAnalysisResponse:
    """Retrieve a single liveness analysis record."""
    svc = LivenessBackendService()
    analysis = svc.get_analysis_result(
        db=db,
        analysis_id=analysis_id,
        current_user=current_user,
    )
    return LivenessAnalysisResponse(
        success=True,
        data=serialize_liveness_analysis_to_data(analysis),
        message="Liveness analysis result retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/sessions/{session_id}/liveness-analyses",
    response_model=LivenessAnalysisListResponse,
    status_code=status.HTTP_200_OK,
    summary="List facial liveness analyses for verification session",
    description="Return all liveness analysis records for an authorized session with bounded pagination.",
)
def list_session_liveness_analyses(
    session_id: uuid.UUID,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> LivenessAnalysisListResponse:
    """List liveness analyses for a verification session."""
    svc = LivenessBackendService()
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
            LivenessAnalysisListItem(
                liveness_analysis_id=a.id,
                session_id=a.session_id,
                media_asset_id=a.media_asset_id,
                liveness_status=details.get("liveness_status", a.predicted_class),
                liveness_score=details.get("liveness_score"),
                face_detected=bool(details.get("face_detected", False)),
                quality_status=details.get("quality_status"),
                is_experimental=bool(details.get("is_experimental", True)),
                analysis_status=a.status.value,
                created_at=a.created_at,
            )
        )
    return LivenessAnalysisListResponse(
        success=True,
        data=items,
        message=f"Retrieved {len(items)} liveness analyses.",
        request_id=get_correlation_id(),
    )
