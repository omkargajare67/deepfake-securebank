"""Database integration, RBAC, and lifecycle orchestration for audio deepfake inference & evaluation."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.audio.data.exceptions import AudioDatasetError, AudioSecurityValidationError, AudioValidationError
from ai.audio.evaluation.dataset_evaluator import AudioDatasetEvaluator
from ai.audio.inference.model_loader import AudioModelManager, get_default_audio_model_manager
from ai.audio.inference.service import AudioInferenceService
from backend.core.config import get_settings
from backend.core.exceptions import (
    AudioInferenceError,
    EntityNotFoundError,
    ExperimentalModelRejectedError,
    MediaValidationError,
    ModelNotAvailableError,
    ModelValidationError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
)
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.model_version import ModelVersion
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.schemas.audio_inference import (
    AUDIO_PREDICTION_DISCLAIMER,
    AudioAnalysisRequest,
    AudioEvaluationData,
    AudioEvaluationRequest,
    AudioModelStatusData,
    AudioPredictionData,
)
from backend.security.audit import record_auth_audit_event
from backend.services.storage import LocalStorageBackend

logger = logging.getLogger("securebank.services.audio_inference")


def serialize_audio_analysis_to_data(analysis: AnalysisResult) -> AudioPredictionData:
    """Convert persisted AnalysisResult entity into AudioPredictionData schema."""
    details = analysis.details_json or {}
    is_failed = analysis.status == AnalysisStatus.FAILED

    spoof_prob = analysis.fake_probability
    genuine_prob = details.get("genuine_probability")
    if genuine_prob is None and spoof_prob is not None:
        genuine_prob = round(1.0 - spoof_prob, 5)

    return AudioPredictionData(
        analysis_id=analysis.id,
        session_id=analysis.session_id,
        media_asset_id=analysis.media_asset_id,
        modality="audio",
        prediction=details.get("prediction_label"),
        predicted_class=analysis.predicted_class,
        spoof_probability=spoof_prob,
        genuine_probability=genuine_prob,
        decision_threshold=details.get("decision_threshold"),
        model_name=details.get("model_name"),
        model_version=details.get("model_version"),
        model_checksum=details.get("model_checksum"),
        is_synthetic=bool(details.get("is_synthetic", False)),
        is_experimental=bool(details.get("is_experimental", True)),
        is_calibrated=bool(details.get("is_calibrated", False)),
        is_production_approved=bool(details.get("is_production_approved", False)),
        analysis_status=analysis.status.value,
        execution_time_ms=details.get("execution_time_ms"),
        created_at=analysis.created_at,
        disclaimer=AUDIO_PREDICTION_DISCLAIMER,
        error_code=details.get("error_code") if is_failed else None,
        error_detail=details.get("error_message") if is_failed else None,
        details=details,
    )


class AudioInferenceBackendService:
    """Orchestrates asset authorization, audio inference execution, and DB persistence."""

    def __init__(
        self,
        inference_service: Optional[AudioInferenceService] = None,
        model_manager: Optional[AudioModelManager] = None,
        storage_backend: Optional[LocalStorageBackend] = None,
    ) -> None:
        self.model_manager = model_manager or get_default_audio_model_manager()
        self.inference_service = inference_service or AudioInferenceService(model_manager=self.model_manager)
        self.storage_backend = storage_backend or LocalStorageBackend(get_settings().media_storage_root)

    def analyze_media_asset(
        self,
        db: Session,
        asset_id: uuid.UUID,
        current_user: User,
        request_params: Optional[AudioAnalysisRequest] = None,
    ) -> AnalysisResult:
        """Evaluate an authorized audio media asset and persist an immutable AnalysisResult."""
        settings = get_settings()

        # 1. Fetch MediaAsset
        asset = db.execute(select(MediaAsset).where(MediaAsset.id == asset_id)).scalar_one_or_none()
        if not asset:
            raise EntityNotFoundError(f"Media asset '{asset_id}' not found.")

        # 2. Ownership & RBAC authorization
        session = asset.session
        is_owner = session.user_id == current_user.id if session else False
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            logger.warning(
                "Unauthorized audio analysis attempt [asset:%s, user:%s, role:%s]",
                asset_id,
                current_user.id,
                current_user.role.value,
            )
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_media_analysis_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(asset.session_id) if asset.session_id else str(asset_id),
                details={"asset_id": str(asset_id), "modality": "audio"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to analyze this audio asset.")

        # 3. Modality and processing state checks
        if asset.media_type != MediaType.AUDIO:
            raise UnsupportedMediaTypeError("Target media asset is not an audio format.")

        if asset.processing_status not in (MediaProcessingStatus.READY, MediaProcessingStatus.PROCESSED):
            raise MediaValidationError(
                f"Media asset is in '{asset.processing_status.value}' state and is not ready for audio analysis."
            )

        # 4. Safe storage key resolution
        if not self.storage_backend.exists(asset.storage_key):
            raise EntityNotFoundError("Stored audio file is missing from media storage.")
        audio_path = self.storage_backend.get_absolute_path(asset.storage_key)

        # 5. Experimental model policy
        allow_req = request_params.allow_experimental if request_params else False
        allow_exp = allow_req and (
            settings.allow_experimental_inference or settings.app_env in ("development", "test")
        )
        target_name = request_params.target_model_name if request_params else None
        target_version = request_params.target_model_version if request_params else None

        # 6. Execute inference
        try:
            output = self.inference_service.run_inference_on_file(
                audio_path=audio_path,
                storage_root=self.storage_backend.base_dir,
                allow_experimental=allow_exp,
                target_model_name=target_name,
                target_model_version=target_version,
            )
        except ModelNotAvailableError as exc:
            try:
                failed_record = AnalysisResult(
                    session_id=asset.session_id,
                    media_asset_id=asset.id,
                    analysis_type=AnalysisType.AUDIO,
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
        except (ExperimentalModelRejectedError, ModelValidationError):
            raise
        except Exception as exc:
            logger.error("Audio inference processing error [asset:%s]: %s", asset_id, exc)
            try:
                failed_record = AnalysisResult(
                    session_id=asset.session_id,
                    media_asset_id=asset.id,
                    analysis_type=AnalysisType.AUDIO,
                    predicted_class=None,
                    fake_probability=None,
                    confidence=None,
                    risk_score=None,
                    status=AnalysisStatus.FAILED,
                    details_json={
                        "error_code": "AUDIO_INFERENCE_ERROR",
                        "error_type": type(exc).__name__,
                        "error_message": "Audio decoding, validation, or feature extraction failed.",
                    },
                )
                db.add(failed_record)
                db.commit()
                db.refresh(failed_record)
            except Exception:
                db.rollback()
                raise
            if isinstance(exc, AudioInferenceError):
                raise
            raise AudioInferenceError("Audio forensic analysis failed due to invalid or corrupt audio.") from exc

        # 7. Link ModelVersion if registered in DB
        mv_record = db.execute(
            select(ModelVersion).where(
                ModelVersion.model_name == output.model_name,
                ModelVersion.version == output.model_version,
            )
        ).scalar_one_or_none()

        # 8. Persist new immutable AnalysisResult
        # Note: confidence is kept None when is_calibrated=False so uncalibrated scores are not misrepresented
        details_payload = {
            "prediction_label": output.prediction_label,
            "genuine_probability": output.genuine_probability,
            "spoof_probability": output.spoof_probability,
            "decision_threshold": output.decision_threshold,
            "model_name": output.model_name,
            "model_version": output.model_version,
            "model_checksum": output.model_checksum,
            "is_synthetic": output.is_synthetic,
            "is_experimental": output.is_experimental,
            "is_calibrated": output.is_calibrated,
            "model_loaded": True,
            "preprocessing_succeeded": True,
            "inference_completed": True,
            "is_production_approved": output.is_production_approved,
            "feature_config": output.feature_config,
            "duration_seconds": output.duration_seconds,
            "sample_rate": output.sample_rate,
            "is_silent": output.is_silent,
            "execution_time_ms": output.execution_time_ms,
            "inference_timestamp_utc": output.inference_timestamp_utc,
        }

        analysis = AnalysisResult(
            session_id=asset.session_id,
            media_asset_id=asset.id,
            model_version_id=mv_record.id if mv_record else None,
            analysis_type=AnalysisType.AUDIO,
            predicted_class=output.predicted_class,
            fake_probability=output.spoof_probability,
            confidence=None,
            risk_score=None,
            status=AnalysisStatus.COMPLETED,
            details_json=details_payload,
        )

        try:
            db.add(analysis)
            db.commit()
            db.refresh(analysis)
        except Exception:
            db.rollback()
            raise

        logger.info(
            "Audio analysis completed [id:%s, asset:%s, pred:%s, spoof_p:%.4f, synthetic:%s]",
            analysis.id,
            asset_id,
            output.prediction_label,
            output.spoof_probability,
            output.is_synthetic,
        )
        return analysis

    def get_analysis_result(
        self,
        db: Session,
        analysis_id: uuid.UUID,
        current_user: User,
    ) -> AnalysisResult:
        """Retrieve single audio analysis result enforcing IDOR & RBAC protections."""
        analysis = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.id == analysis_id,
                AnalysisResult.analysis_type == AnalysisType.AUDIO,
            )
        ).scalar_one_or_none()

        if not analysis:
            raise EntityNotFoundError(f"Audio analysis '{analysis_id}' not found.")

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
                details={"analysis_id": str(analysis_id), "modality": "audio"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view this audio analysis.")

        return analysis

    def list_session_analyses(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        skip: int = 0,
        limit: int = 50,
    ) -> List[AnalysisResult]:
        """List audio analyses for an authorized verification session with bounded pagination."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()

        if not session:
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_analysis_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(session_id),
                details={"session_id": str(session_id), "modality": "audio"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view analyses for this session.")

        clamped_limit = min(max(limit, 1), 100)
        clamped_skip = max(skip, 0)

        analyses = db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.session_id == session_id,
                AnalysisResult.analysis_type == AnalysisType.AUDIO,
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
    ) -> AudioModelStatusData:
        """Return safe audio model capability status without leaking filesystem paths."""
        status_dict = self.model_manager.get_model_status(
            target_name=target_name,
            target_version=target_version,
        )
        return AudioModelStatusData(**status_dict)

    def evaluate_registered_dataset(
        self,
        db: Session,
        current_user: User,
        request_params: AudioEvaluationRequest,
        manifests_dir: Optional[Path | str] = None,
        dataset_root: Optional[Path | str] = None,
    ) -> AudioEvaluationData:
        """Run evaluation on a registered dataset manifest (privileged roles only)."""
        if current_user.role not in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR):
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_dataset_evaluation_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=request_params.dataset_id,
                details={"dataset_id": request_params.dataset_id, "modality": "audio"},
            )
            raise PermissionDeniedError(
                "Access forbidden: dataset evaluation requires admin, officer, or auditor role."
            )

        settings = get_settings()
        allow_exp = request_params.allow_experimental and (
            settings.allow_experimental_inference or settings.app_env in ("development", "test")
        )

        m_dir = Path(manifests_dir) if manifests_dir else Path(settings.dataset_manifests_dir)
        d_root = Path(dataset_root) if dataset_root else Path("datasets/raw/audio")

        evaluator = AudioDatasetEvaluator(inference_service=self.inference_service)
        try:
            summary = evaluator.evaluate_registered_dataset(
                manifests_dir=m_dir,
                dataset_root=d_root,
                dataset_id=request_params.dataset_id,
                split_name=request_params.split_name,
                allow_experimental=allow_exp,
                target_model_name=request_params.target_model_name,
                target_model_version=request_params.target_model_version,
            )
        except FileNotFoundError as exc:
            raise EntityNotFoundError(str(exc)) from exc
        except AudioSecurityValidationError as exc:
            raise PermissionDeniedError(str(exc)) from exc
        except (AudioValidationError, AudioDatasetError) as exc:
            raise AudioInferenceError(str(exc)) from exc

        return AudioEvaluationData(
            dataset_id=summary.dataset_id,
            split_name=summary.split_name,
            model_name=summary.model_name,
            model_version=summary.model_version,
            model_checksum=summary.model_checksum,
            is_synthetic_model=summary.is_synthetic_model,
            is_synthetic_dataset=summary.is_synthetic_dataset,
            is_calibrated=summary.is_calibrated,
            is_production_approved=summary.is_production_approved,
            num_samples_evaluated=summary.num_samples_evaluated,
            num_failures=summary.num_failures,
            average_latency_ms=summary.average_latency_ms,
            total_duration_seconds=summary.total_duration_seconds,
            metrics=summary.report.to_dict(),
        )
