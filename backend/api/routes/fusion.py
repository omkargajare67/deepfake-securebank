"""Multimodal fusion and risk engine API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.fusion import (
    FusionAnalysisListItem,
    FusionAnalysisListResponse,
    FusionAnalysisRequest,
    FusionAnalysisResponse,
    FusionCapabilitiesResponse,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_inference
from backend.services.fusion import (
    FusionBackendService,
    serialize_fusion_analysis_to_data,
)

router = APIRouter(tags=["Multimodal Fusion & Risk Engine"])


@router.get(
    "/media/capabilities/fusion",
    response_model=FusionCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="Multimodal fusion capabilities",
    description="Exposes safe operational indicators and limitations for the multimodal fusion engine.",
)
def get_fusion_capabilities() -> FusionCapabilitiesResponse:
    """Return safe multimodal fusion capability status."""
    svc = FusionBackendService()
    return FusionCapabilitiesResponse(
        success=True,
        data=svc.get_capabilities(),
        message="Multimodal fusion capabilities retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/sessions/{session_id}/analyze/fusion",
    response_model=FusionAnalysisResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_inference)],
    summary="Compute multimodal fusion assessment for verification session",
    description=(
        "Combines existing persisted Video, Audio, Facial Liveness, and Behavioural analyses "
        "for an authorized session into an explainable experimental risk assessment."
    ),
)
def analyze_session_fusion(
    session_id: uuid.UUID,
    payload: Optional[FusionAnalysisRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> FusionAnalysisResponse:
    """Run multimodal fusion over persisted session modality results."""
    svc = FusionBackendService()
    analysis = svc.analyze_session(
        db=db,
        session_id=session_id,
        current_user=current_user,
        request_params=payload,
    )
    return FusionAnalysisResponse(
        success=True,
        data=serialize_fusion_analysis_to_data(analysis),
        message="Multimodal fusion assessment completed.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/fusion-analyses/{analysis_id}",
    response_model=FusionAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve single multimodal fusion assessment",
    description="Fetch stored multimodal fusion assessment enforcing IDOR and RBAC protections.",
)
def get_fusion_analysis(
    analysis_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> FusionAnalysisResponse:
    """Retrieve a single multimodal fusion analysis record."""
    svc = FusionBackendService()
    analysis = svc.get_analysis_result(
        db=db,
        analysis_id=analysis_id,
        current_user=current_user,
    )
    return FusionAnalysisResponse(
        success=True,
        data=serialize_fusion_analysis_to_data(analysis),
        message="Multimodal fusion assessment retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/sessions/{session_id}/fusion-analyses",
    response_model=FusionAnalysisListResponse,
    status_code=status.HTTP_200_OK,
    summary="List multimodal fusion assessments for verification session",
    description="Return all multimodal fusion assessments for an authorized session with bounded pagination.",
)
def list_session_fusion_analyses(
    session_id: uuid.UUID,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> FusionAnalysisListResponse:
    """List multimodal fusion assessments for a verification session."""
    svc = FusionBackendService()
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
            FusionAnalysisListItem(
                fusion_analysis_id=a.id,
                session_id=a.session_id,
                fusion_status=details.get("fusion_status"),
                signal_band=details.get("signal_band", a.predicted_class),
                aggregate_risk_indicator=details.get("aggregate_risk_indicator"),
                data_quality_status=details.get("data_quality_status"),
                valid_modalities_count=int(details.get("valid_modalities_count", 0)),
                is_experimental=bool(details.get("is_experimental", True)),
                is_calibrated=bool(details.get("is_calibrated", False)),
                analysis_status=a.status.value,
                created_at=a.created_at,
            )
        )
    return FusionAnalysisListResponse(
        success=True,
        data=items,
        message=f"Retrieved {len(items)} multimodal fusion assessments.",
        request_id=get_correlation_id(),
    )
