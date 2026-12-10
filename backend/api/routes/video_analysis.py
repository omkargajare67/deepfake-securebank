"""Video deepfake inference and evaluation API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.video_inference import (
    VideoAnalysisListItem,
    VideoAnalysisListResponse,
    VideoAnalysisRequest,
    VideoAnalysisResponse,
    VideoModelStatusResponse,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_inference
from backend.services.video_inference import (
    VideoInferenceBackendService,
    serialize_analysis_to_prediction_data,
)

logger = logging.getLogger("securebank.api.video_analysis")

router = APIRouter(tags=["Video Deepfake Inference & Evaluation"])


@router.get(
    "/media/capabilities/video-model",
    response_model=VideoModelStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Video deepfake detection model capabilities",
    description="Exposes safe operational indicators regarding model availability, version, and production approval status without leaking server paths.",
)
def get_video_model_capabilities() -> VideoModelStatusResponse:
    """Returns safe operational indicators regarding video model availability and approval status."""
    service = VideoInferenceBackendService()
    status_data = service.get_model_status()
    return VideoModelStatusResponse(
        success=True,
        data=status_data,
        message="Video model capabilities retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/media/{asset_id}/analyze/video",
    response_model=VideoAnalysisResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_inference)],
    summary="Analyze stored video asset for deepfake manipulation",
    description=(
        "Executes biometric video deepfake detection using verified multi-domain forensic features. "
        "Enforces session ownership, media validation status, and strictly isolates experimental test models."
    ),
)
def analyze_video_asset(
    asset_id: uuid.UUID,
    payload: Optional[VideoAnalysisRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> VideoAnalysisResponse:
    """Evaluates biometric video asset and returns calibrated prediction scores."""
    service = VideoInferenceBackendService()
    analysis = service.analyze_media_asset(
        db=db,
        asset_id=asset_id,
        current_user=current_user,
        request_params=payload,
    )
    pred_data = serialize_analysis_to_prediction_data(analysis)
    return VideoAnalysisResponse(
        success=True,
        data=pred_data,
        message="Video deepfake analysis completed successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/video-analyses/{analysis_id}",
    response_model=VideoAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve single video analysis result",
    description="Fetches stored forensic video analysis record, enforcing IDOR and RBAC protections.",
)
def get_video_analysis(
    analysis_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> VideoAnalysisResponse:
    """Fetches single video analysis record enforcing session ownership and permissions."""
    service = VideoInferenceBackendService()
    analysis = service.get_analysis_result(
        db=db,
        analysis_id=analysis_id,
        current_user=current_user,
    )
    pred_data = serialize_analysis_to_prediction_data(analysis)
    return VideoAnalysisResponse(
        success=True,
        data=pred_data,
        message="Video analysis result retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/sessions/{session_id}/video-analyses",
    response_model=VideoAnalysisListResponse,
    status_code=status.HTTP_200_OK,
    summary="List video analyses for verification session",
    description="Returns all video forensic analysis records associated with an authorized session with bounded pagination.",
)
def list_session_video_analyses(
    session_id: uuid.UUID,
    skip: int = Query(0, ge=0, description="Offset for pagination"),
    limit: int = Query(50, ge=1, le=100, description="Max records to return (1-100)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> VideoAnalysisListResponse:
    """Lists video analysis records for an authorized verification session."""
    service = VideoInferenceBackendService()
    analyses = service.list_session_analyses(
        db=db,
        session_id=session_id,
        current_user=current_user,
        skip=skip,
        limit=limit,
    )

    items = []
    for a in analyses:
        details = a.details_json or {}
        label = details.get("prediction_label", "FAKE" if a.predicted_class == "manipulated" else "REAL")
        items.append(
            VideoAnalysisListItem(
                analysis_id=a.id,
                session_id=a.session_id,
                media_asset_id=a.media_asset_id,
                prediction_label=label,
                predicted_class=a.predicted_class,
                manipulation_probability=a.fake_probability,
                risk_score=a.risk_score,
                status=a.status.value,
                created_at=a.created_at,
            )
        )

    return VideoAnalysisListResponse(
        success=True,
        data=items,
        message=f"Retrieved {len(items)} video analyses.",
        request_id=get_correlation_id(),
    )

