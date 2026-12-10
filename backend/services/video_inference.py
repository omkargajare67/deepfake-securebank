"""Database integration and lifecycle orchestration for video deepfake inference."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.video.inference.model_loader import (
    ModelManager,
    get_default_model_manager,
)
from ai.video.inference.service import (
    VideoInferenceOutput,
    VideoInferenceService,
)
from backend.core.config import get_settings
from backend.core.exceptions import (
    EntityNotFoundError,
    ExperimentalModelRejectedError,
    MediaValidationError,
    ModelNotAvailableError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
    VideoInferenceError,
)
from backend.database.models.analysis_result import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
)
from backend.database.models.media_asset import (
    MediaAsset,
    MediaProcessingStatus,
    MediaType,
)
from backend.database.models.model_version import ModelModality, ModelVersion
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.schemas.video_inference import (
    VideoAnalysisListItem,
    VideoAnalysisRequest,
    VideoModelStatusData,
    VideoPredictionData,
)
from backend.security.audit import record_auth_audit_event
from backend.services.storage import LocalStorageBackend

logger = logging.getLogger("securebank.services.video_inference")


def serialize_analysis_to_prediction_data(analysis: AnalysisResult) -> VideoPredictionData:
    """Converts a persisted AnalysisResult entity into VideoPredictionData schema."""
    details = analysis.details_json or {}
    prediction_label = details.get(
        "prediction_label",
        "FAKE" if (analysis.predicted_class == "manipulated") else "REAL",
    )
    manipulation_prob = analysis.fake_probability if analysis.fake_probability is not None else 0.0
    authenticity_prob = details.get("authenticity_probability", round(1.0 - manipulation_prob, 5))
    confidence = analysis.confidence if analysis.confidence is not None else 0.0
    risk_score = analysis.risk_score if analysis.risk_score is not None else round(manipulation_prob * 100.0, 2)
    model_name = details.get("model_name", "video_deepfake_detector")
    model_ver = details.get("model_version", "1.0.0")
    is_synth = bool(details.get("is_synthetic_model", False))
    exec_ms = float(details.get("execution_time_ms", 0.0))
    frames = int(details.get("num_frames_analyzed", 8))
    threshold = float(details.get("decision_threshold", 0.50))

    return VideoPredictionData(
        analysis_id=analysis.id,
        session_id=analysis.session_id,
        media_asset_id=analysis.media_asset_id,
        prediction_label=prediction_label,
        predicted_class=analysis.predicted_class or "unknown",
        manipulation_probability=manipulation_prob,
        authenticity_probability=authenticity_prob,
        confidence=confidence,
        risk_score=risk_score,
        model_name=model_name,
        model_version=model_ver,
        is_synthetic_model=is_synth,
        execution_time_ms=exec_ms,
        num_frames_analyzed=frames,
        analysis_status=analysis.status.value,
        decision_threshold=threshold,
        created_at=analysis.created_at,
        details=details,
    )


class VideoInferenceBackendService:
    """Orchestrates asset validation, model execution, and DB persistence for video analysis."""

    def __init__(
        self,
        inference_service: Optional[VideoInferenceService] = None,
        model_manager: Optional[ModelManager] = None,
        storage_backend: Optional[LocalStorageBackend] = None,
    ) -> None:
        self.model_manager = model_manager or get_default_model_manager()
        self.inference_service = inference_service or VideoInferenceService(model_manager=self.model_manager)
        self.storage_backend = storage_backend or LocalStorageBackend(get_settings().media_storage_root)

    def analyze_media_asset(
        self,
        db: Session,
        asset_id: uuid.UUID,
        current_user: User,
        request_params: Optional[VideoAnalysisRequest] = None,
    ) -> AnalysisResult:
        """Evaluates biometric video asset and records AnalysisResult in database."""
        settings = get_settings()

        # 1. Fetch MediaAsset
        asset = db.execute(select(MediaAsset).where(MediaAsset.id == asset_id)).scalar_one_or_none()
        if not asset:
            raise EntityNotFoundError(f"Media asset '{asset_id}' not found.")

        # 2. Authorization / IDOR Protection
        session = asset.session
        is_owner = session.user_id == current_user.id if session else False
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            logger.warning(
                "Unauthorized video analysis attempt [asset:%s, user:%s, role:%s]",
                asset_id,
                current_user.id,
                current_user.role.value,
            )
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_media_analysis_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                details={"asset_id": str(asset_id), "modality": "video"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to analyze this media asset.")

        # 3. Modality and state validation
        if asset.media_type != MediaType.VIDEO:
            raise UnsupportedMediaTypeError("Target media asset is not a video format.")

        if asset.processing_status not in (MediaProcessingStatus.READY, MediaProcessingStatus.PROCESSED):
            raise MediaValidationError(
                f"Media asset is in '{asset.processing_status.value}' state and is not ready for analysis."
            )

        # 4. Storage resolution and containment check
        storage = self.storage_backend
        if not storage.exists(asset.storage_key):
            raise EntityNotFoundError("Stored media file is missing from media storage.")

        video_path = storage.get_absolute_path(asset.storage_key)

        # 5. Experimental mode policy
        allow_req = request_params.allow_experimental if request_params else False
        allow_exp = allow_req and (
            settings.allow_experimental_inference or settings.app_env in ("development", "test")
        )

        target_name = request_params.target_model_name if request_params else None
        target_version = request_params.target_model_version if request_params else None

        # 6. Execute inference
        try:
            output = self.inference_service.run_inference_on_file(
                video_path=video_path,
                storage_root=storage.base_dir,
                allow_experimental=allow_exp,
                target_model_name=target_name,
                target_model_version=target_version,
            )
        except ModelNotAvailableError as exc:
            try:
                failed_record = AnalysisResult(
                    session_id=asset.session_id,
                    media_asset_id=asset.id,
                    analysis_type=AnalysisType.VIDEO,
                    predicted_class=None,
                    fake_probability=None,
                    confidence=None,
                    risk_score=None,
                    status=AnalysisStatus.FAILED,
                    details_json={
                        "error_code": getattr(exc, "code", "MODEL_NOT_AVAILABLE"),
                        "error_type": type(exc).__name__,
                        "error_message": exc.message,
                        "model_loaded": False,
                        "preprocessing_succeeded": False,
                        "inference_completed": False,
                    },
                )
                db.add(failed_record)
                db.commit()
            except Exception:
                db.rollback()
            raise
        except ExperimentalModelRejectedError:
            raise
        except Exception as exc:
            # Handle and persist failed analysis
            logger.error("Video inference processing error [asset:%s]: %s", asset_id, exc)
            failed_record = AnalysisResult(
                session_id=asset.session_id,
                media_asset_id=asset.id,
                analysis_type=AnalysisType.VIDEO,
                predicted_class=None,
                fake_probability=None,
                confidence=None,
                risk_score=None,
                status=AnalysisStatus.FAILED,
                details_json={
                    "error_type": type(exc).__name__,
                    "error_message": "Video decoding or forensic feature extraction failed.",
                },
            )
            db.add(failed_record)
            db.commit()
            db.refresh(failed_record)
            if isinstance(exc, VideoInferenceError):
                raise
            raise VideoInferenceError(f"Video forensic analysis failed: {exc}") from exc

        # 7. Check if ModelVersion registry has a matching entity
        mv_record = db.execute(
            select(ModelVersion).where(
                ModelVersion.model_name == output.model_name,
                ModelVersion.version == output.model_version,
            )
        ).scalar_one_or_none()

        # 8. Persist AnalysisResult
        details_payload = {
            "prediction_label": output.prediction_label,
            "authenticity_probability": output.authenticity_probability,
            "manipulation_probability": output.manipulation_probability,
            "confidence": output.confidence,
            "risk_score": output.risk_score,
            "model_name": output.model_name,
            "model_version": output.model_version,
            "is_synthetic_model": output.is_synthetic_model,
            "num_frames_analyzed": output.num_frames_analyzed,
            "execution_time_ms": output.execution_time_ms,
            "decision_threshold": output.decision_threshold,
            "model_loaded": True,
            "preprocessing_succeeded": True,
            "inference_completed": True,
            "features_summary": output.features_summary,
        }

        analysis = AnalysisResult(
            session_id=asset.session_id,
            media_asset_id=asset.id,
            model_version_id=mv_record.id if mv_record else None,
            analysis_type=AnalysisType.VIDEO,
            predicted_class=output.predicted_class,
            fake_probability=output.manipulation_probability,
            confidence=output.confidence,
            risk_score=output.risk_score,
            status=AnalysisStatus.COMPLETED,
            details_json=details_payload,
        )

        db.add(analysis)
        db.commit()
        db.refresh(analysis)

        logger.info(
            "Video analysis completed [id:%s, asset:%s, label:%s, fake_p:%.4f, risk:%.2f]",
            analysis.id,
            asset_id,
            output.prediction_label,
            output.manipulation_probability,
            output.risk_score,
        )

        return analysis

    def get_analysis_result(
        self,
        db: Session,
        analysis_id: uuid.UUID,
        current_user: User,
    ) -> AnalysisResult:
        """Retrieves single analysis result enforcing IDOR defenses."""
        analysis = db.execute(
            select(AnalysisResult).where(AnalysisResult.id == analysis_id)
        ).scalar_one_or_none()

        if not analysis:
            raise EntityNotFoundError(f"Video analysis '{analysis_id}' not found.")

        session = analysis.session
        is_owner = session.user_id == current_user.id if session else False
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            logger.warning(
                "Unauthorized analysis retrieval attempt [analysis:%s, user:%s]",
                analysis_id,
                current_user.id,
            )
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_analysis_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                details={"analysis_id": str(analysis_id)},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view this analysis.")

        return analysis

    def list_session_analyses(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        skip: int = 0,
        limit: int = 50,
    ) -> List[AnalysisResult]:
        """Lists video analyses for a verification session with bounded pagination."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()

        if not session:
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            logger.warning(
                "Unauthorized session analysis list attempt [session:%s, user:%s]",
                session_id,
                current_user.id,
            )
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_analysis_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                details={"session_id": str(session_id)},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view analyses for this session.")

        clamped_limit = min(max(limit, 1), 100)
        clamped_skip = max(skip, 0)

        analyses = db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.session_id == session_id,
                AnalysisResult.analysis_type == AnalysisType.VIDEO,
            )
            .order_by(AnalysisResult.created_at.desc())
            .offset(clamped_skip)
            .limit(clamped_limit)
        ).scalars().all()

        return list(analyses)

    def get_model_status(
        self,
        target_name: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> VideoModelStatusData:
        """Returns safe model status without leaking filesystem paths."""
        status_dict = self.model_manager.get_model_status(
            target_name=target_name,
            target_version=target_version,
        )
        return VideoModelStatusData(**status_dict)
