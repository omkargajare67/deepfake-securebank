"""Audio deepfake inference and evaluation API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.models.user import User
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.audio_inference import (
    AudioAnalysisListItem,
    AudioAnalysisListResponse,
    AudioAnalysisRequest,
    AudioAnalysisResponse,
    AudioEvaluationRequest,
    AudioEvaluationResponse,
    AudioModelStatusResponse,
)
from backend.security.dependencies import get_current_active_user
from backend.security.rate_limit import rate_limit_evaluation, rate_limit_inference
from backend.services.audio_inference import (
    AudioInferenceBackendService,
    serialize_audio_analysis_to_data,
)

logger = logging.getLogger("securebank.api.audio_analysis")

router = APIRouter(tags=["Audio Deepfake Inference & Evaluation"])


@router.get(
    "/media/capabilities/audio-model",
    response_model=AudioModelStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Audio deepfake detection model capabilities",
    description="Exposes safe operational indicators regarding audio model availability, version, calibration, and approval status without leaking filesystem paths.",
)
def get_audio_model_capabilities() -> AudioModelStatusResponse:
    """Return safe operational indicators regarding audio model availability."""
    service = AudioInferenceBackendService()
    status_data = service.get_model_status()
    return AudioModelStatusResponse(
        success=True,
        data=status_data,
        message="Audio model capabilities retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/media/{asset_id}/analyze/audio",
    response_model=AudioAnalysisResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_inference)],
    summary="Analyze stored audio asset for synthetic speech / deepfake manipulation",
    description=(
        "Executes biometric audio deepfake detection using Step 11 LFCC/Log-Mel features "
        "and integrity-verified model artifacts. Enforces ownership, media validation, "
        "and explicit synthetic/experimental model isolation."
    ),
)
def analyze_audio_asset(
    asset_id: uuid.UUID,
    payload: Optional[AudioAnalysisRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AudioAnalysisResponse:
    """Evaluate biometric audio asset and persist immutable AnalysisResult."""
    service = AudioInferenceBackendService()
    analysis = service.analyze_media_asset(
        db=db,
        asset_id=asset_id,
        current_user=current_user,
        request_params=payload,
    )
    pred_data = serialize_audio_analysis_to_data(analysis)
    return AudioAnalysisResponse(
        success=True,
        data=pred_data,
        message="Audio deepfake analysis completed successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/audio-analyses/{analysis_id}",
    response_model=AudioAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve single audio analysis result",
    description="Fetch stored forensic audio analysis record, enforcing IDOR and RBAC protections.",
)
def get_audio_analysis(
    analysis_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AudioAnalysisResponse:
    """Fetch single audio analysis record enforcing session ownership and permissions."""
    service = AudioInferenceBackendService()
    analysis = service.get_analysis_result(
        db=db,
        analysis_id=analysis_id,
        current_user=current_user,
    )
    pred_data = serialize_audio_analysis_to_data(analysis)
    return AudioAnalysisResponse(
        success=True,
        data=pred_data,
        message="Audio analysis result retrieved successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/sessions/{session_id}/audio-analyses",
    response_model=AudioAnalysisListResponse,
    status_code=status.HTTP_200_OK,
    summary="List audio analyses for verification session",
    description="Return all audio forensic analysis records associated with an authorized session with bounded pagination.",
)
def list_session_audio_analyses(
    session_id: uuid.UUID,
    skip: int = Query(0, ge=0, description="Offset for pagination"),
    limit: int = Query(50, ge=1, le=100, description="Max records to return (1-100)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AudioAnalysisListResponse:
    """List audio analysis records for an authorized verification session."""
    service = AudioInferenceBackendService()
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
        items.append(
            AudioAnalysisListItem(
                analysis_id=a.id,
                session_id=a.session_id,
                media_asset_id=a.media_asset_id,
                modality="audio",
                prediction=details.get("prediction_label"),
                predicted_class=a.predicted_class,
                spoof_probability=a.fake_probability,
                is_synthetic=bool(details.get("is_synthetic", False)),
                is_calibrated=bool(details.get("is_calibrated", False)),
                analysis_status=a.status.value,
                created_at=a.created_at,
            )
        )

    return AudioAnalysisListResponse(
        success=True,
        data=items,
        message=f"Retrieved {len(items)} audio analyses.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/audio-evaluations",
    response_model=AudioEvaluationResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_evaluation)],
    summary="Evaluate audio model on a registered dataset manifest",
    description=(
        "Privileged endpoint (admin, officer, auditor) evaluating the active audio model "
        "against a pre-registered dataset manifest without exposing raw audio or arbitrary filesystem paths."
    ),
)
def evaluate_registered_audio_dataset(
    payload: AudioEvaluationRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AudioEvaluationResponse:
    """Evaluate active audio model against a registered dataset manifest."""
    service = AudioInferenceBackendService()
    eval_data = service.evaluate_registered_dataset(
        db=db,
        current_user=current_user,
        request_params=payload,
    )
    return AudioEvaluationResponse(
        success=True,
        data=eval_data,
        message="Audio dataset evaluation completed successfully.",
        request_id=get_correlation_id(),
    )
