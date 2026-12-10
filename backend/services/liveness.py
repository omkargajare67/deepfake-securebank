"""Backend service layer for facial liveness detection, authorization, and DB persistence."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.liveness.challenge import generate_random_challenge
from ai.liveness.schemas import LivenessConfig
from ai.liveness.scorer import LivenessModelLoader, LivenessScorer
from ai.liveness.service import FacialLivenessService, LivenessAnalysisError
from backend.core.config import get_settings
from backend.core.exceptions import (
    AppException,
    EntityNotFoundError,
    MediaValidationError,
    ModelNotAvailableError,
    ModelValidationError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
)
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.schemas.liveness import (
    LIVENESS_DISCLAIMER,
    LivenessAnalysisRequest,
    LivenessCapabilitiesData,
    LivenessPredictionData,
)
from backend.security.audit import record_auth_audit_event
from backend.services.storage import LocalStorageBackend

logger = logging.getLogger("securebank.services.liveness")


def serialize_liveness_analysis_to_data(analysis: AnalysisResult) -> LivenessPredictionData:
    """Convert persisted AnalysisResult (AnalysisType.LIVENESS) into LivenessPredictionData."""
    details = analysis.details_json or {}
    is_failed = analysis.status == AnalysisStatus.FAILED

    return LivenessPredictionData(
        liveness_analysis_id=analysis.id,
        session_id=analysis.session_id,
        media_asset_id=analysis.media_asset_id,
        modality="video",
        liveness_status=details.get("liveness_status", analysis.predicted_class),
        liveness_score=details.get("liveness_score"),
        face_detected=bool(details.get("face_detected", False)),
        quality_status=details.get("quality_status"),
        frames_analyzed=int(details.get("frames_analyzed", 0)),
        method_version=details.get("method_version"),
        is_synthetic=bool(details.get("is_synthetic", False)),
        is_experimental=bool(details.get("is_experimental", True)),
        is_calibrated=bool(details.get("is_calibrated", False)),
        is_production_approved=bool(details.get("is_production_approved", False)),
        analysis_status=analysis.status.value,
        execution_time_ms=details.get("execution_time_ms"),
        created_at=analysis.created_at,
        challenge_id=details.get("challenge_id"),
        challenge_type=details.get("challenge_type"),
        challenge_completed=details.get("challenge_completed"),
        presentation_attack_suspected=bool(details.get("presentation_attack_suspected", False)),
        presentation_attack_indicators=list(details.get("presentation_attack_indicators") or []),
        model_loaded=bool(details.get("model_loaded", False)),
        preprocessing_succeeded=bool(details.get("preprocessing_succeeded", not is_failed)),
        inference_completed=bool(details.get("inference_completed", not is_failed)),
        disclaimer=LIVENESS_DISCLAIMER,
        error_code=details.get("error_code") if is_failed else None,
        error_detail=details.get("error_message") if is_failed else None,
        details=details,
    )


class LivenessBackendService:
    """Orchestrates authorization, bounded video liveness analysis, and DB persistence."""

    def __init__(
        self,
        storage_backend: Optional[LocalStorageBackend] = None,
        model_loader: Optional[LivenessModelLoader] = None,
    ) -> None:
        settings = get_settings()
        self.storage_backend = storage_backend or LocalStorageBackend(settings.media_storage_root)
        self.model_loader = model_loader or LivenessModelLoader(settings.liveness_model_dir)

    def get_capabilities(self) -> LivenessCapabilitiesData:
        """Return safe liveness capability status without leaking filesystem paths."""
        trained_available = False
        try:
            loaded = self.model_loader.load_if_available()
            trained_available = loaded is not None
        except ModelValidationError:
            trained_available = False

        return LivenessCapabilitiesData(
            available=True,
            trained_model_available=trained_available,
            experimental_baseline_available=True,
            is_production_approved=False,
            is_calibrated=False,
            method_version=LivenessScorer.EXPERIMENTAL_METHOD_VERSION,
            status_message=(
                "Experimental facial liveness baseline available; no production-approved "
                "liveness model is currently deployed."
            ),
        )

    def analyze_media_asset(
        self,
        db: Session,
        asset_id: uuid.UUID,
        current_user: User,
        request_params: Optional[LivenessAnalysisRequest] = None,
    ) -> AnalysisResult:
        """Evaluate an authorized video asset for facial liveness and persist AnalysisResult."""
        settings = get_settings()

        asset = db.execute(select(MediaAsset).where(MediaAsset.id == asset_id)).scalar_one_or_none()
        if not asset:
            raise EntityNotFoundError(f"Media asset '{asset_id}' not found.")

        session = asset.session
        is_owner = session.user_id == current_user.id if session else False
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_media_analysis_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(asset.session_id) if asset.session_id else str(asset_id),
                details={"asset_id": str(asset_id), "modality": "liveness"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to analyze this video asset.")

        if asset.media_type != MediaType.VIDEO:
            raise UnsupportedMediaTypeError("Facial liveness analysis requires a video media asset.")

        if asset.processing_status not in (MediaProcessingStatus.READY, MediaProcessingStatus.PROCESSED):
            raise MediaValidationError(
                f"Media asset is in '{asset.processing_status.value}' state and is not ready for liveness analysis."
            )

        if not self.storage_backend.exists(asset.storage_key):
            raise EntityNotFoundError("Stored video file is missing from media storage.")

        video_path = self.storage_backend.get_absolute_path(asset.storage_key)
        params = request_params or LivenessAnalysisRequest()
        challenge_type: Optional[str] = None
        challenge_id_str: Optional[str] = None
        if params.challenge_id is not None:
            challenge_id_str = str(params.challenge_id)
            challenge_type = self._validate_and_consume_challenge(
                db=db,
                challenge_id=challenge_id_str,
                session_id=str(asset.session_id),
                current_user=current_user,
            )

        cfg = LivenessConfig(
            num_frames=params.num_frames,
            max_video_duration_seconds=settings.max_video_duration_seconds,
            require_trained_model=params.require_trained_model,
        )
        liveness_svc = FacialLivenessService(config=cfg, model_loader=self.model_loader)

        try:
            assessment = liveness_svc.analyze_video_file(
                video_path=video_path,
                storage_root=self.storage_backend.base_dir,
                allow_experimental=params.allow_experimental,
                challenge_type=challenge_type,
                challenge_id=challenge_id_str,
            )
        except (ModelNotAvailableError, ModelValidationError):
            raise
        except Exception as exc:
            logger.error("Facial liveness analysis failed [asset:%s]: %s", asset_id, exc)
            try:
                failed_record = AnalysisResult(
                    session_id=asset.session_id,
                    media_asset_id=asset.id,
                    analysis_type=AnalysisType.LIVENESS,
                    predicted_class=None,
                    fake_probability=None,
                    confidence=None,
                    risk_score=None,
                    status=AnalysisStatus.FAILED,
                    details_json={
                        "error_code": "LIVENESS_ANALYSIS_ERROR",
                        "error_type": type(exc).__name__,
                        "error_message": "Video decoding or facial liveness evaluation failed.",
                    },
                )
                db.add(failed_record)
                db.commit()
                db.refresh(failed_record)
            except Exception:
                db.rollback()
                raise
            if isinstance(exc, LivenessAnalysisError):
                raise LivenessAnalysisError("Video decoding or facial liveness evaluation failed.") from exc
            raise LivenessAnalysisError("Facial liveness analysis failed due to invalid or corrupt video.") from exc

        details_payload = {
            "liveness_status": assessment.liveness_status.value,
            "liveness_score": assessment.liveness_score,
            "face_detected": assessment.face_detected,
            "quality_status": assessment.quality_status.value,
            "frames_analyzed": assessment.frames_analyzed,
            "method_version": assessment.method_version,
            "is_synthetic": assessment.is_synthetic,
            "is_experimental": assessment.is_experimental,
            "is_calibrated": assessment.is_calibrated,
            "is_production_approved": assessment.is_production_approved,
            "signals_summary": assessment.signals_summary,
            "notes": assessment.notes,
            "execution_time_ms": assessment.execution_time_ms,
            "challenge_id": assessment.challenge_id,
            "challenge_type": assessment.challenge_type,
            "challenge_completed": assessment.challenge_completed,
            "presentation_attack_suspected": assessment.presentation_attack_suspected,
            "presentation_attack_indicators": assessment.presentation_attack_indicators,
            "model_loaded": assessment.model_loaded,
            "preprocessing_succeeded": assessment.preprocessing_succeeded,
            "inference_completed": assessment.inference_completed,
        }

        analysis = AnalysisResult(
            session_id=asset.session_id,
            media_asset_id=asset.id,
            analysis_type=AnalysisType.LIVENESS,
            predicted_class=assessment.liveness_status.value,
            fake_probability=None,  # Score is not a calibrated probability
            confidence=None,
            risk_score=None,
            status=AnalysisStatus.COMPLETED,
            details_json=details_payload,
        )

        try:
            db.add(analysis)
            db.commit()
            db.refresh(analysis)
            record_auth_audit_event(
                db=db,
                event_type="LIVENESS_ANALYSIS_COMPLETED",
                outcome="success",
                actor_user_id=current_user.id,
                resource_reference=str(analysis.id),
                details={
                    "session_id": str(asset.session_id),
                    "liveness_status": assessment.liveness_status.value,
                    "face_detected": assessment.face_detected,
                    "quality_status": assessment.quality_status.value,
                    "challenge_id": assessment.challenge_id,
                    "challenge_type": assessment.challenge_type,
                    "challenge_completed": assessment.challenge_completed,
                    "presentation_attack_suspected": assessment.presentation_attack_suspected,
                    "is_experimental": assessment.is_experimental,
                },
            )
        except Exception:
            db.rollback()
            raise

        return analysis

    def create_challenge(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        ttl_seconds: int = 300,
    ) -> dict:
        """Issue a randomized, session-bound, expiring active liveness challenge."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()
        if not session:
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)
        if not is_owner and not is_privileged:
            raise PermissionDeniedError("Access forbidden: you do not have permission to create a liveness challenge for this session.")

        spec = generate_random_challenge()
        challenge_id = uuid.uuid4()
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)

        record_auth_audit_event(
            db=db,
            event_type="LIVENESS_CHALLENGE_ISSUED",
            outcome="success",
            actor_user_id=current_user.id,
            resource_reference=str(challenge_id),
            details={
                "challenge_id": str(challenge_id),
                "session_id": str(session.id),
                "challenge_type": spec.challenge_type.value,
                "instruction": spec.instruction,
                "expires_at_utc": expires_at.isoformat(),
                "ttl_seconds": ttl_seconds,
            },
        )
        return {
            "challenge_id": challenge_id,
            "session_id": session.id,
            "challenge_type": spec.challenge_type.value,
            "instruction": spec.instruction,
            "expires_at": expires_at,
            "ttl_seconds": ttl_seconds,
            "is_experimental": True,
        }

    def _validate_and_consume_challenge(
        self,
        db: Session,
        challenge_id: str,
        session_id: str,
        current_user: User,
    ) -> str:
        """Validate session binding, expiration, and single-use consumption for a liveness challenge."""
        issued = db.execute(
            select(AuditLog).where(
                AuditLog.event_type == "LIVENESS_CHALLENGE_ISSUED",
                AuditLog.resource_reference == challenge_id,
            )
        ).scalar_one_or_none()
        if not issued or not isinstance(issued.details_json, dict):
            raise AppException(
                message="Liveness challenge not found or invalid.",
                code="CHALLENGE_NOT_FOUND",
                status_code=404,
            )

        if issued.details_json.get("session_id") != session_id:
            raise AppException(
                message="Liveness challenge does not belong to this verification session.",
                code="CHALLENGE_SESSION_MISMATCH",
                status_code=422,
            )

        consumed = db.execute(
            select(AuditLog).where(
                AuditLog.event_type == "LIVENESS_CHALLENGE_CONSUMED",
                AuditLog.resource_reference == challenge_id,
            )
        ).scalar_one_or_none()
        if consumed is not None:
            raise AppException(
                message="Liveness challenge has already been used and cannot be replayed.",
                code="CHALLENGE_ALREADY_USED",
                status_code=409,
            )

        expires_raw = issued.details_json.get("expires_at_utc")
        if expires_raw:
            exp_dt = datetime.fromisoformat(expires_raw)
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > exp_dt:
                raise AppException(
                    message="Liveness challenge has expired. Generate a new challenge.",
                    code="CHALLENGE_EXPIRED",
                    status_code=422,
                )

        record_auth_audit_event(
            db=db,
            event_type="LIVENESS_CHALLENGE_CONSUMED",
            outcome="success",
            actor_user_id=current_user.id,
            resource_reference=challenge_id,
            details={"challenge_id": challenge_id, "session_id": session_id},
        )
        return str(issued.details_json.get("challenge_type", ""))

    def get_analysis_result(
        self,
        db: Session,
        analysis_id: uuid.UUID,
        current_user: User,
    ) -> AnalysisResult:
        """Retrieve a persisted liveness analysis record enforcing IDOR & RBAC."""
        analysis = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.id == analysis_id,
                AnalysisResult.analysis_type == AnalysisType.LIVENESS,
            )
        ).scalar_one_or_none()

        if not analysis:
            raise EntityNotFoundError(f"Liveness analysis '{analysis_id}' not found.")

        session = analysis.session
        is_owner = session.user_id == current_user.id if session else False
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_analysis_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(analysis.session_id) if analysis.session_id else str(analysis_id),
                details={"analysis_id": str(analysis_id), "modality": "liveness"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view this liveness analysis.")

        return analysis

    def list_session_analyses(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        skip: int = 0,
        limit: int = 50,
    ) -> List[AnalysisResult]:
        """List liveness analyses for an authorized verification session."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()

        if not session:
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            raise PermissionDeniedError("Access forbidden: you do not have permission to view analyses for this session.")

        clamped_limit = min(max(limit, 1), 100)
        clamped_skip = max(skip, 0)

        analyses = db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.session_id == session_id,
                AnalysisResult.analysis_type == AnalysisType.LIVENESS,
            )
            .order_by(AnalysisResult.created_at.desc())
            .offset(clamped_skip)
            .limit(clamped_limit)
        ).scalars().all()
        return list(analyses)
