"""Backend service layer for the Authentication Decision Engine."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.decision.engine import AuthenticationDecisionEngine
from ai.decision.schemas import (
    DecisionPolicyConfig,
    DecisionStatus,
    EvidenceItem,
)
from backend.core.exceptions import EntityNotFoundError, PermissionDeniedError
from backend.database.models.analysis_result import AnalysisResult, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.authentication_decision import (
    AuthenticationDecision,
    DecisionOutcome,
)
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.schemas.decision import (
    DECISION_DISCLAIMER,
    AuthenticationDecisionData,
    DecisionCapabilitiesData,
    DecisionEvaluationRequest,
)
from backend.security.audit import record_auth_audit_event

logger = logging.getLogger("securebank.services.decision")


def _map_status_to_db_outcome(status: DecisionStatus) -> DecisionOutcome:
    if status == DecisionStatus.APPROVED:
        return DecisionOutcome.APPROVE
    if status == DecisionStatus.REJECTED:
        return DecisionOutcome.REJECT
    return DecisionOutcome.MANUAL_REVIEW


def serialize_decision_to_data(
    decision: AuthenticationDecision,
    snapshot: Optional[Dict[str, Any]] = None,
) -> AuthenticationDecisionData:
    """Convert AuthenticationDecision and its AuditLog snapshot into AuthenticationDecisionData."""
    snap = snapshot or {}
    fallback_status = (
        "APPROVED" if decision.decision == DecisionOutcome.APPROVE
        else ("REJECTED" if decision.decision == DecisionOutcome.REJECT else "ABSTAIN")
    )
    return AuthenticationDecisionData(
        decision_id=decision.id,
        session_id=decision.session_id,
        decision_status=snap.get("decision_status", fallback_status),
        persisted_outcome=decision.decision.value,
        safe_next_action=snap.get("safe_next_action", "manual_human_review"),
        evidence_quality=snap.get("evidence_quality", "none"),
        modality_availability=snap.get("modality_availability", {}),
        evidence_summary=snap.get("evidence_summary", {}),
        inclusion_exclusion_reasons=snap.get("inclusion_exclusion_reasons", []),
        decision_reasons=snap.get("decision_reasons", []),
        reason_codes=decision.reason_codes_json or snap.get("reason_codes", []),
        risk_score_100=decision.risk_score,
        ai_fake_probability=snap.get("ai_fake_probability"),
        ai_real_probability=snap.get("ai_real_probability"),
        ai_suggested_verdict=snap.get("ai_suggested_verdict"),
        probability_thresholds=snap.get(
            "probability_thresholds",
            {"real_max_fake_probability": 0.25, "fake_min_fake_probability": 0.75},
        ),
        policy_version=decision.policy_version or DecisionPolicyConfig().policy_version,
        is_experimental=bool(snap.get("is_experimental", True)),
        is_calibrated=bool(snap.get("is_calibrated", False)),
        is_production_approved=bool(snap.get("is_production_approved", False)),
        created_at=decision.created_at,
        disclaimer=DECISION_DISCLAIMER,
    )


class DecisionBackendService:
    """Orchestrates server-side evidence loading, policy evaluation, persistence, and RBAC."""

    def get_capabilities(self) -> DecisionCapabilitiesData:
        cfg = DecisionPolicyConfig()
        return DecisionCapabilitiesData(
            available=True,
            automated_approval_enabled=False,
            automated_rejection_enabled=False,
            policy_version=cfg.policy_version,
            is_production_approved=False,
            status_message=(
                "Policy abstention engine active. Automated approval/rejection is disabled "
                "until calibrated, production-approved models are deployed."
            ),
        )

    @staticmethod
    def _to_evidence_item(record: Optional[AnalysisResult]) -> Optional[EvidenceItem]:
        if record is None:
            return None
        details = record.details_json or {}
        a_type = record.analysis_type.value

        if a_type in ("video", "audio"):
            raw_score = record.fake_probability
            is_syn = bool(details.get("is_synthetic_model", details.get("is_synthetic", False)))
        elif a_type == "liveness":
            raw_score = details.get("liveness_score")
            is_syn = bool(details.get("is_synthetic", False))
        elif a_type == "behaviour":
            raw_score = details.get("behaviour_score")
            is_syn = bool(details.get("is_synthetic", False))
        elif a_type == "multimodal":
            raw_score = details.get("aggregate_risk_indicator")
            is_syn = bool(details.get("is_synthetic", False))
        else:
            raw_score = None
            is_syn = False

        return EvidenceItem(
            analysis_id=str(record.id),
            session_id=str(record.session_id),
            analysis_type=a_type,
            status=record.status.value,
            predicted_class=record.predicted_class,
            raw_score=raw_score,
            is_synthetic=is_syn,
            is_experimental=bool(details.get("is_experimental", True)),
            is_calibrated=bool(details.get("is_calibrated", False)),
            is_production_approved=bool(details.get("is_production_approved", False) and not is_syn),
            data_quality_status=details.get("data_quality_status"),
            coverage_ratio=details.get("coverage_ratio"),
            valid_modalities_count=details.get("valid_modalities_count"),
            created_at=record.created_at,
        )

    def _load_session_evidence(
        self, db: Session, session_id: uuid.UUID
    ) -> tuple[Dict[str, Optional[EvidenceItem]], Optional[EvidenceItem]]:
        modality_map = {
            "video": AnalysisType.VIDEO,
            "audio": AnalysisType.AUDIO,
            "liveness": AnalysisType.LIVENESS,
            "behaviour": AnalysisType.BEHAVIOUR,
        }
        modality_items: Dict[str, Optional[EvidenceItem]] = {}
        for name, a_type in modality_map.items():
            latest = db.execute(
                select(AnalysisResult)
                .where(
                    AnalysisResult.session_id == session_id,
                    AnalysisResult.analysis_type == a_type,
                )
                .order_by(AnalysisResult.created_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            modality_items[name] = self._to_evidence_item(latest)

        latest_fusion = db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.session_id == session_id,
                AnalysisResult.analysis_type == AnalysisType.MULTIMODAL,
            )
            .order_by(AnalysisResult.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        return modality_items, self._to_evidence_item(latest_fusion)

    def evaluate_session(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        request_params: Optional[DecisionEvaluationRequest] = None,
    ) -> tuple[AuthenticationDecision, Dict[str, Any]]:
        """Evaluate trusted server-side evidence and persist an immutable AuthenticationDecision."""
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
                event_type="unauthorized_decision_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(session_id),
                details={"session_id": str(session_id)},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to evaluate this session.")

        params = request_params or DecisionEvaluationRequest()
        policy = DecisionPolicyConfig(
            step_up_available=params.step_up_available,
            max_evidence_age_seconds=params.max_evidence_age_seconds,
        )
        engine = AuthenticationDecisionEngine(policy=policy)

        modality_items, fusion_item = self._load_session_evidence(db, session.id)
        if fusion_item is not None and fusion_item.created_at is not None:
            latest_mod_ts = max(
                (
                    m.created_at
                    for m in modality_items.values()
                    if m is not None and m.status == "completed" and m.created_at is not None
                ),
                default=None,
            )
            if latest_mod_ts is not None and latest_mod_ts > fusion_item.created_at:
                from backend.services.fusion import FusionBackendService

                FusionBackendService().analyze_session(
                    db=db,
                    session_id=session.id,
                    current_user=current_user,
                )
                modality_items, fusion_item = self._load_session_evidence(db, session.id)

        assessment = engine.evaluate(
            session_id=str(session.id),
            modality_items=modality_items,
            fusion_item=fusion_item,
        )

        db_outcome = _map_status_to_db_outcome(assessment.decision_status)
        decision = AuthenticationDecision(
            session_id=session.id,
            decision=db_outcome,
            risk_score=assessment.risk_score_100,
            reason_codes_json=assessment.reason_codes,
            policy_version=assessment.policy_version,
        )
        snapshot = assessment.to_dict()

        try:
            db.add(decision)
            db.commit()
            db.refresh(decision)
            record_auth_audit_event(
                db=db,
                event_type="AUTHENTICATION_DECISION_EVALUATED",
                outcome="success",
                actor_user_id=current_user.id,
                resource_reference=str(decision.id),
                details=snapshot,
            )
        except Exception:
            db.rollback()
            raise

        return decision, snapshot

    def _get_snapshot_for_decision(self, db: Session, decision_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        audit_row = db.execute(
            select(AuditLog)
            .where(
                AuditLog.resource_reference == str(decision_id),
                AuditLog.event_type == "AUTHENTICATION_DECISION_EVALUATED",
            )
            .order_by(AuditLog.timestamp.desc())
            .limit(1)
        ).scalar_one_or_none()
        return audit_row.details_json if audit_row else None

    def get_decision(
        self,
        db: Session,
        decision_id: uuid.UUID,
        current_user: User,
    ) -> tuple[AuthenticationDecision, Optional[Dict[str, Any]]]:
        """Retrieve a persisted authentication decision enforcing IDOR & RBAC."""
        decision = db.execute(
            select(AuthenticationDecision).where(AuthenticationDecision.id == decision_id)
        ).scalar_one_or_none()

        if not decision:
            raise EntityNotFoundError(f"Authentication decision '{decision_id}' not found.")

        session = decision.session
        is_owner = session.user_id == current_user.id if session else False
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)

        if not is_owner and not is_privileged:
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_decision_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(decision.session_id),
                details={"decision_id": str(decision_id)},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view this decision.")

        return decision, self._get_snapshot_for_decision(db, decision.id)

    def list_session_decisions(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        skip: int = 0,
        limit: int = 50,
    ) -> List[tuple[AuthenticationDecision, Optional[Dict[str, Any]]]]:
        """List authentication decisions for an authorized session with bounded pagination."""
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
                event_type="unauthorized_decision_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                resource_reference=str(session_id),
                details={"session_id": str(session_id)},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to view decisions for this session.")

        clamped_limit = min(max(limit, 1), 100)
        clamped_skip = max(skip, 0)

        rows = db.execute(
            select(AuthenticationDecision)
            .where(AuthenticationDecision.session_id == session_id)
            .order_by(AuthenticationDecision.created_at.desc())
            .offset(clamped_skip)
            .limit(clamped_limit)
        ).scalars().all()

        return [(d, self._get_snapshot_for_decision(db, d.id)) for d in rows]
