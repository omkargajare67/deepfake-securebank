"""Media upload and preprocessing pipeline API endpoints for DeepFake SecureBank."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.exceptions import EntityNotFoundError, PermissionDeniedError
from backend.database.models.media_asset import MediaAsset, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from backend.schemas.common import APIResponse
from backend.schemas.media import (
    MediaAssetDetailResponse,
    MediaAssetListResponse,
    MediaAssetResponse,
    MediaCapabilitiesData,
    MediaCapabilitiesResponse,
)
from backend.security.audit import record_auth_audit_event
from backend.security.dependencies import get_current_active_user
from backend.services.media_probe import get_media_pipeline_capabilities
from backend.services.media_upload import MediaUploadService

logger = logging.getLogger("securebank.api.media")

router = APIRouter(prefix="/media", tags=["Media Upload & Preprocessing"])


@router.get(
    "/capabilities",
    response_model=MediaCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="Media pipeline operational capabilities",
    description="Exposes safe operational indicators regarding probing tools and upload limits without leaking paths.",
)
@router.get(
    "/readiness",
    response_model=MediaCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def get_capabilities() -> MediaCapabilitiesResponse:
    """Returns safe diagnostic information regarding media probing readiness and configured limits."""
    caps = get_media_pipeline_capabilities()
    return MediaCapabilitiesResponse(
        success=True,
        data=caps,
        message="Media pipeline capabilities retrieved.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/upload/video",
    response_model=MediaAssetDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and validate biometric video asset",
    description=(
        "Streams a video upload in bounded chunks, calculates incremental SHA-256, "
        "validates container signature and structural stream metadata via sandboxed FFprobe, "
        "and atomically persists the asset for the authorized verification session."
    ),
)
async def upload_video(
    session_id: uuid.UUID = Form(..., description="Target verification session ID"),
    file: UploadFile = File(..., description="Video file stream"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> MediaAssetDetailResponse:
    """Handles authenticated video upload and preprocessing validation."""
    service = MediaUploadService()
    asset = await service.ingest_media_upload(
        db=db,
        upload_file=file,
        session_id=session_id,
        media_type=MediaType.VIDEO,
        current_user=current_user,
    )
    return MediaAssetDetailResponse(
        success=True,
        data=MediaAssetResponse.model_validate(asset),
        message="Video asset uploaded, validated, and staged successfully.",
        request_id=get_correlation_id(),
    )


@router.post(
    "/upload/audio",
    response_model=MediaAssetDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and validate biometric audio asset",
    description=(
        "Streams an audio upload in bounded chunks, calculates incremental SHA-256, "
        "validates container signature and structural stream metadata via sandboxed FFprobe, "
        "and atomically persists the asset for the authorized verification session."
    ),
)
async def upload_audio(
    session_id: uuid.UUID = Form(..., description="Target verification session ID"),
    file: UploadFile = File(..., description="Audio file stream"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> MediaAssetDetailResponse:
    """Handles authenticated audio upload and preprocessing validation."""
    service = MediaUploadService()
    asset = await service.ingest_media_upload(
        db=db,
        upload_file=file,
        session_id=session_id,
        media_type=MediaType.AUDIO,
        current_user=current_user,
    )
    return MediaAssetDetailResponse(
        success=True,
        data=MediaAssetResponse.model_validate(asset),
        message="Audio asset uploaded, validated, and staged successfully.",
        request_id=get_correlation_id(),
    )


@router.get(
    "/{asset_id}",
    response_model=MediaAssetDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get media asset details",
    description="Returns metadata, processing status, and validation results for an authorized media asset.",
)
def get_media_asset(
    asset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> MediaAssetDetailResponse:
    """Retrieves validated media asset record enforcing ownership and RBAC."""
    asset = db.execute(select(MediaAsset).where(MediaAsset.id == asset_id)).scalar_one_or_none()
    if not asset:
        raise EntityNotFoundError(f"Media asset '{asset_id}' not found.")

    session = asset.session
    is_owner = session.user_id == current_user.id if session else False
    is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

    if not is_owner and not is_privileged:
        cid = get_correlation_id()
        logger.warning(
            "Unauthorized media asset access attempt [asset:%s, user:%s, req:%s]",
            asset_id,
            current_user.id,
            cid,
        )
        record_auth_audit_event(
            db=db,
            event_type="unauthorized_media_access_attempt",
            outcome="failure",
            actor_user_id=current_user.id,
            details={"asset_id": str(asset_id), "action": "get"},
        )
        raise PermissionDeniedError("Access forbidden: you do not have permission to view this media asset.")

    return MediaAssetDetailResponse(
        success=True,
        data=MediaAssetResponse.model_validate(asset),
        request_id=get_correlation_id(),
    )


@router.get(
    "/session/{session_id}",
    response_model=MediaAssetListResponse,
    status_code=status.HTTP_200_OK,
    summary="List media assets for verification session",
    description="Returns all media assets associated with an authorized verification session.",
)
def list_session_media_assets(
    session_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> MediaAssetListResponse:
    """Lists media assets for a session enforcing ownership and RBAC."""
    session = db.execute(
        select(VerificationSession).where(VerificationSession.id == session_id)
    ).scalar_one_or_none()

    if not session:
        raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

    is_owner = session.user_id == current_user.id
    is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

    if not is_owner and not is_privileged:
        cid = get_correlation_id()
        logger.warning(
            "Unauthorized media list attempt for session %s by user %s [req:%s]",
            session_id,
            current_user.id,
            cid,
        )
        record_auth_audit_event(
            db=db,
            event_type="unauthorized_media_access_attempt",
            outcome="failure",
            actor_user_id=current_user.id,
            details={"session_id": str(session_id), "action": "list"},
        )
        raise PermissionDeniedError("Access forbidden: you do not have permission to list assets for this session.")

    assets = db.execute(
        select(MediaAsset).where(MediaAsset.session_id == session_id).order_by(MediaAsset.created_at.desc())
    ).scalars().all()

    return MediaAssetListResponse(
        success=True,
        data=[MediaAssetResponse.model_validate(a) for a in assets],
        message=f"Retrieved {len(assets)} media assets.",
        request_id=get_correlation_id(),
    )


@router.delete(
    "/{asset_id}",
    response_model=APIResponse[Dict[str, Any]],
    status_code=status.HTTP_200_OK,
    summary="Delete a media asset",
    description="Safely removes a media asset from storage and the database.",
)
def delete_media_asset(
    asset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> APIResponse[Dict[str, Any]]:
    """Deletes media asset enforcing ownership or administrative permissions."""
    service = MediaUploadService()
    success, message = service.delete_media_asset(db=db, asset_id=asset_id, current_user=current_user)
    return APIResponse(
        success=success,
        data={"asset_id": str(asset_id), "deleted": success},
        message=message,
        request_id=get_correlation_id(),
    )
