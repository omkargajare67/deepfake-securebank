"""Backend service layer for multimodal fusion, RBAC, audit logging, and DB persistence."""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.schemas import FusionConfig, ModalityInput, ModalityName
from backend.core.exceptions import AppException, EntityNotFoundError, PermissionDeniedError
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.schemas.fusion import (
    FUSION_DISCLAIMER,
    FusionAnalysisRequest,
    FusionCapabilitiesData,
    FusionPredictionData,
)
from backend.security.audit import record_auth_audit_event

logger = logging.getLogger("securebank.services.fusion")


def serialize_fusion_analysis_to_data(analysis: AnalysisResult) -> FusionPredictionData:
    """Convert persisted AnalysisResult (AnalysisType.MULTIMODAL) into FusionPredictionData."""
    details = analysis.details_json or {}
    return FusionPredictionData(
        fusion_analysis_id=analysis.id,
        session_id=analysis.session_id,
        fusion_status=details.get("fusion_status", "inconclusive_insufficient_evidence"),
        signal_band=details.get("signal_band", analysis.predicted_class or "inconclusive"),
        aggregate_risk_indicator=details.get("aggregate_risk_indicator"),
        data_quality_status=details.get("data_quality_status", "insufficient"),
        coverage_ratio=float(details.get("coverage_ratio", 0.0)),
        valid_modalities_count=int(details.get("valid_modalities_count", 0)),
        total_modalities_count=int(details.get("total_modalities_count", 4)),
        modality_breakdown=details.get("modality_breakdown", []),
        reasons=details.get("reasons", []),
        method_version=details.get("method_version", MultimodalFusionEngine.METHOD_VERSION),
        is_synthetic=bool(details.get("is_synthetic", False)),
        is_experimental=bool(details.get("is_experimental", True)),
        is_calibrated=bool(details.get("is_calibrated", False)),
        is_production_approved=bool(details.get("is_production_approved", False)),
        is_multimodal_consensus=bool(details.get("is_multimodal_consensus", False)),
        analysis_status=analysis.status.value,
        execution_time_ms=details.get("execution_time_ms"),
        created_at=analysis.created_at,
        disclaimer=FUSION_DISCLAIMER,
    )


class FusionBackendService:
    """Orchestrates server-side modality retrieval, fusion execution, and DB persistence."""

    def get_capabilities(self) -> FusionCapabilitiesData:
        return FusionCapabilitiesData(
            available=True,
            is_production_approved=False,
            is_calibrated=False,
            method_version=MultimodalFusionEngine.METHOD_VERSION,
            supported_modalities=[m.value for m in ModalityName],
            status_message=(
                "Experimental weighted multimodal fusion baseline available; "
                "not calibrated or approved for production authentication decisions."
            ),
        )

    @staticmethod
    def _extract_modality_input(mod: ModalityName, record: Optional[AnalysisResult]) -> ModalityInput:
        """Map a persisted AnalysisResult into a typed ModalityInput without exposing raw media/PII."""
        if record is None:
            return ModalityInput(modality=mod, present=False)

        details = record.details_json or {}
        exec_status = record.status.value

        if mod == ModalityName.VIDEO:
            raw_score = record.fake_probability
            is_syn = bool(details.get("is_synthetic_model", details.get("is_synthetic", False)))
            is_exp = bool(details.get("is_experimental", True))
            is_cal = bool(details.get("is_calibrated", False))
            is_prod = bool(details.get("is_production_approved", False) and not is_syn)
        elif mod == ModalityName.AUDIO:
            raw_score = record.fake_probability
            is_syn = bool(details.get("is_synthetic", False))
            is_exp = bool(details.get("is_experimental", True))
            is_cal = bool(details.get("is_calibrated", False))
            is_prod = bool(details.get("is_production_approved", False) and not is_syn)
        elif mod == ModalityName.LIVENESS:
            raw_score = details.get("liveness_score")
            is_syn = bool(details.get("is_synthetic", False))
            is_exp = bool(details.get("is_experimental", True))
            is_cal = bool(details.get("is_calibrated", False))
            is_prod = bool(details.get("is_production_approved", False) and not is_syn)
        elif mod == ModalityName.BEHAVIOUR:
            raw_score = details.get("behaviour_score")
            is_syn = bool(details.get("is_synthetic", False))
            is_exp = bool(details.get("is_experimental", True))
            is_cal = bool(details.get("is_calibrated", False))
            is_prod = bool(details.get("is_production_approved", False) and not is_syn)
        else:
            return ModalityInput(modality=mod, present=False)

        return ModalityInput(
            modality=mod,
            present=True,
            analysis_id=str(record.id),
            execution_status=exec_status,
            predicted_class=record.predicted_class,
            raw_score=raw_score,
            is_synthetic=is_syn,
            is_experimental=is_exp,
            is_calibrated=is_cal,
            is_production_approved=is_prod,
        )

    def _load_latest_session_modalities(
        self, db: Session, session_id: uuid.UUID
    ) -> Dict[ModalityName, ModalityInput]:
        """Fetch the latest AnalysisResult per modality for the session from trusted DB storage."""
        type_map = {
            ModalityName.VIDEO: AnalysisType.VIDEO,
            ModalityName.AUDIO: AnalysisType.AUDIO,
            ModalityName.LIVENESS: AnalysisType.LIVENESS,
            ModalityName.BEHAVIOUR: AnalysisType.BEHAVIOUR,
        }
        inputs: Dict[ModalityName, ModalityInput] = {}
        for mod, a_type in type_map.items():
            latest = db.execute(
                select(AnalysisResult)
                .where(
                    AnalysisResult.session_id == session_id,
                    AnalysisResult.analysis_type == a_type,
                )
                .order_by(AnalysisResult.created_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            inputs[mod] = self._extract_modality_input(mod, latest)
        return inputs

    def analyze_session(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        request_params: Optional[FusionAnalysisRequest] = None,
    ) -> AnalysisResult:
        """Compute multimodal fusion assessment from trusted server-side modality results."""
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
                details={"session_id": str(session_id), "modality": "multimodal"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to run fusion on this session.")

        params = request_params or FusionAnalysisRequest()
        try:
            cfg = FusionConfig(
                weights=params.weights if params.weights is not None else FusionConfig().weights,
                min_valid_modalities=params.min_valid_modalities,
                min_active_weight=params.min_active_weight,
            )
            cfg.validate()
        except ValueError as exc:
            raise AppException(message=str(exc), code="INVALID_FUSION_CONFIG", status_code=422) from exc

        inputs = self._load_latest_session_modalities(db, session.id)
        engine = MultimodalFusionEngine(config=cfg)
        assessment = engine.fuse(inputs)

        details_payload = assessment.to_dict()
        # AUDIT-03-FUS-01: Never store an uncalibrated fusion indicator in AnalysisResult.risk_score.
        risk_100 = (
            round(assessment.aggregate_risk_indicator * 100.0, 2)
            if (assessment.is_calibrated and assessment.aggregate_risk_indicator is not None)
            else None
        )

        analysis = AnalysisResult(
            session_id=session.id,
            media_asset_id=None,
            analysis_type=AnalysisType.MULTIMODAL,
            predicted_class=assessment.signal_band.value,
            fake_probability=None,  # Uncalibrated indicator must not be stored as probability
            confidence=None,
            risk_score=risk_100,
            status=AnalysisStatus.COMPLETED,
            details_json=details_payload,
        )

        try:
            db.add(analysis)
            db.commit()
            db.refresh(analysis)
            record_auth_audit_event(
                db=db,
                event_type="MULTIMODAL_FUSION_COMPUTED",
                outcome="success",
                actor_user_id=current_user.id,
                resource_reference=str(session.id),
                details={
                    "session_id": str(session.id),
                    "fusion_analysis_id": str(analysis.id),
                    "fusion_status": assessment.fusion_status.value,
                    "valid_modalities": assessment.valid_modalities_count,
                },
            )
        except Exception:
            db.rollback()
            raise

        return analysis

    def get_analysis_result(
        self,
        db: Session,
        analysis_id: uuid.UUID,
        current_user: User,
    ) -> AnalysisResult:
        """Retrieve single multimodal fusion analysis enforcing IDOR & RBAC."""
        analysis = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.id == analysis_id,
                AnalysisResult.analysis_type == AnalysisType.MULTIMODAL,
            )
        ).scalar_one_or_none()

        if not analysis:
            raise EntityNotFoundError(f"Multimodal fusion analysis '{analysis_id}' not found.")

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
                details={"analysis_id": str(analysis_id), "modality": "multimodal"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view this fusion analysis.")

        return analysis

    def list_session_analyses(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        skip: int = 0,
        limit: int = 50,
    ) -> List[AnalysisResult]:
        """List multimodal fusion analyses for an authorized session with bounded pagination."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()

        if not session:
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            raise PermissionDeniedError("Access forbidden: you do not have permission to view fusion analyses for this session.")

        clamped_limit = min(max(limit, 1), 100)
        clamped_skip = max(skip, 0)

        analyses = db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.session_id == session_id,
                AnalysisResult.analysis_type == AnalysisType.MULTIMODAL,
            )
            .order_by(AnalysisResult.created_at.desc())
            .offset(clamped_skip)
            .limit(clamped_limit)
        ).scalars().all()
        return list(analyses)
