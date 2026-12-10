"""Service layer for Step 17: Reports, Audit Logs, and History."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.core.exceptions import (
    AppException,
    EntityNotFoundError,
    PermissionDeniedError,
)
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.authentication_decision import AuthenticationDecision
from backend.database.models.media_asset import MediaAsset
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import (
    VerificationSession,
    VerificationType,
)
from backend.schemas.reports import (
    REPORT_DISCLAIMER,
    AuditLogItem,
    AuditLogListData,
    AuthenticationReportData,
    DecisionHistoryData,
    DecisionHistoryItem,
    ModalityEvidenceSummary,
    SessionAnalysisSummary,
    SessionCreateRequest,
    SessionDecisionSummary,
    SessionHistoryData,
    SessionListData,
    SessionSummaryItem,
)
from backend.security.audit import record_auth_audit_event, sanitize_audit_details
from backend.services.decision import serialize_decision_to_data

_PRIVILEGED_ROLES: Set[UserRole] = {
    UserRole.ADMIN,
    UserRole.OFFICER,
    UserRole.AUDITOR,
}

_VALID_DECISION_STATUSES: Set[str] = {
    "APPROVED",
    "REJECTED",
    "ABSTAIN",
    "REVIEW_REQUIRED",
    "STEP_UP_REQUIRED",
}

_OUTCOME_TO_ALLOWED_STATUSES: Dict[str, Set[str]] = {
    "approve": {"APPROVED"},
    "reject": {"REJECTED"},
    "manual_review": {"ABSTAIN", "REVIEW_REQUIRED", "STEP_UP_REQUIRED"},
}


def _snapshot_conflicts_with_decision(
    decision: AuthenticationDecision,
    snapshot: Optional[Dict[str, Any]],
) -> bool:
    """Return True if a linked AuditLog snapshot conflicts with the authoritative DB decision."""
    if not snapshot or not isinstance(snapshot, dict):
        return False
    snap_status = snapshot.get("decision_status")
    if not snap_status:
        return False
    allowed = _OUTCOME_TO_ALLOWED_STATUSES.get(decision.decision.value, set())
    return str(snap_status).strip().upper() not in allowed

_SENSITIVE_KEY_SUBSTRINGS: Tuple[str, ...] = (
    "storage_key",
    "password",
    "token",
    "otp",
    "secret",
    "authorization",
    "raw_audio",
    "frames",
    "file_path",
    "local_path",
    "original_filename",
)

_MAX_DATE_RANGE_DAYS = 365


def _is_privileged(user: User) -> bool:
    return user.role in _PRIVILEGED_ROLES


def _normalize_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_date_range(
    start_date: Optional[datetime],
    end_date: Optional[datetime],
) -> Tuple[Optional[datetime], Optional[datetime]]:
    start_utc = _normalize_utc(start_date)
    end_utc = _normalize_utc(end_date)
    if start_utc is not None and end_utc is not None:
        if start_utc > end_utc:
            raise AppException(
                message="start_date must be less than or equal to end_date.",
                code="INVALID_DATE_RANGE",
                status_code=422,
            )
        if (end_utc - start_utc).days > _MAX_DATE_RANGE_DAYS:
            raise AppException(
                message=f"Date range cannot exceed {_MAX_DATE_RANGE_DAYS} days.",
                code="DATE_RANGE_TOO_BROAD",
                status_code=422,
            )
    return start_utc, end_utc


def _scrub_sensitive_value(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(sub in key_lower for sub in _SENSITIVE_KEY_SUBSTRINGS):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = _scrub_sensitive_value(v)
        return cleaned
    if isinstance(value, list):
        return [_scrub_sensitive_value(item) for item in value]
    return value


def _sanitize_details(details: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not details or not isinstance(details, dict):
        return {}
    base = sanitize_audit_details(details)
    return _scrub_sensitive_value(base)


def _load_decision_snapshots(
    db: Session,
    decision_ids: List[uuid.UUID],
) -> Dict[str, Dict[str, Any]]:
    if not decision_ids:
        return {}
    refs = [str(did) for did in decision_ids]
    rows = (
        db.query(AuditLog)
        .filter(
            AuditLog.event_type == "AUTHENTICATION_DECISION_EVALUATED",
            AuditLog.resource_reference.in_(refs),
        )
        .order_by(AuditLog.timestamp.desc(), AuditLog.id.desc())
        .all()
    )
    snapshots: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if row.resource_reference and row.resource_reference not in snapshots:
            if isinstance(row.details_json, dict):
                snapshots[row.resource_reference] = row.details_json
    return snapshots


class ReportsAndHistoryService:
    """Read-only reporting, history, and audit-log access service (Step 17) + session lifecycle."""

    @staticmethod
    def create_session(
        db: Session,
        current_user: User,
        payload: Optional[SessionCreateRequest] = None,
        correlation_id: Optional[str] = None,
    ) -> SessionSummaryItem:
        req = payload or SessionCreateRequest()
        raw_type = (req.verification_type or "multimodal_auth").strip().lower()
        try:
            vtype = VerificationType(raw_type)
        except ValueError as exc:
            raise AppException(
                message="Invalid verification_type. Allowed: video_kyc, multimodal_auth.",
                code="INVALID_VERIFICATION_TYPE",
                status_code=422,
            ) from exc

        ref = (req.session_reference or "").strip()
        if not ref:
            ref = f"KYC-{uuid.uuid4().hex[:12].upper()}"

        session = VerificationSession(
            user_id=current_user.id,
            session_reference=ref,
            verification_type=vtype,
        )
        db.add(session)
        db.commit()
        db.refresh(session)

        record_auth_audit_event(
            db,
            event_type="VERIFICATION_SESSION_CREATED",
            outcome="success",
            actor_user_id=current_user.id,
            resource_reference=str(session.id),
            details={"verification_type": vtype.value},
            correlation_id=correlation_id,
        )
        db.commit()

        return SessionSummaryItem(
            session_id=session.id,
            session_reference=session.session_reference,
            verification_type=session.verification_type.value,
            session_status=session.status.value,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )

    @staticmethod
    def list_sessions(
        db: Session,
        current_user: User,
        skip: int = 0,
        limit: int = 20,
    ) -> SessionListData:
        if limit < 1 or limit > 100 or skip < 0:
            raise AppException(
                message="Pagination parameters must satisfy skip >= 0 and 1 <= limit <= 100.",
                code="INVALID_PAGINATION",
                status_code=422,
            )
        query = db.query(VerificationSession)
        if not _is_privileged(current_user):
            query = query.filter(VerificationSession.user_id == current_user.id)
        total = query.count()
        rows = (
            query.order_by(
                VerificationSession.created_at.desc(),
                VerificationSession.id.desc(),
            )
            .offset(skip)
            .limit(limit)
            .all()
        )
        items = [
            SessionSummaryItem(
                session_id=row.id,
                session_reference=row.session_reference,
                verification_type=row.verification_type.value,
                session_status=row.status.value,
                created_at=row.created_at,
                updated_at=row.updated_at,
            )
            for row in rows
        ]
        return SessionListData(items=items, total=total, skip=skip, limit=limit)

    @staticmethod
    def _assert_session_access(
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        correlation_id: Optional[str] = None,
    ) -> VerificationSession:
        session = (
            db.query(VerificationSession)
            .filter(VerificationSession.id == session_id)
            .first()
        )
        if session is None:
            raise EntityNotFoundError(f"Verification session '{session_id}' was not found.")

        if not _is_privileged(current_user) and session.user_id != current_user.id:
            record_auth_audit_event(
                db,
                event_type="UNAUTHORIZED_RESOURCE_ACCESS",
                outcome="denied",
                actor_user_id=current_user.id,
                resource_reference=str(session_id),
                details={"resource_type": "verification_session"},
                correlation_id=correlation_id,
            )
            db.commit()
            raise PermissionDeniedError(
                "You do not have permission to access this verification session."
            )
        return session

    @staticmethod
    def list_decision_history(
        db: Session,
        current_user: User,
        session_id: Optional[uuid.UUID] = None,
        decision_status: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        skip: int = 0,
        limit: int = 50,
        correlation_id: Optional[str] = None,
    ) -> DecisionHistoryData:
        if limit < 1 or limit > 100 or skip < 0:
            raise AppException(
                message="Pagination parameters must satisfy skip >= 0 and 1 <= limit <= 100.",
                code="INVALID_PAGINATION",
                status_code=422,
            )

        start_utc, end_utc = _validate_date_range(start_date, end_date)

        normalized_status: Optional[str] = None
        if decision_status is not None:
            normalized_status = decision_status.strip().upper()
            if normalized_status not in _VALID_DECISION_STATUSES:
                raise AppException(
                    message=(
                        "Invalid decision_status filter. Allowed values: "
                        + ", ".join(sorted(_VALID_DECISION_STATUSES))
                    ),
                    code="INVALID_DECISION_STATUS",
                    status_code=422,
                )

        if session_id is not None:
            ReportsAndHistoryService._assert_session_access(
                db, session_id, current_user, correlation_id=correlation_id
            )

        query = (
            db.query(AuthenticationDecision, VerificationSession.session_reference)
            .join(
                VerificationSession,
                AuthenticationDecision.session_id == VerificationSession.id,
            )
        )

        if not _is_privileged(current_user):
            query = query.filter(VerificationSession.user_id == current_user.id)

        if session_id is not None:
            query = query.filter(AuthenticationDecision.session_id == session_id)
        if start_utc is not None:
            query = query.filter(AuthenticationDecision.created_at >= start_utc)
        if end_utc is not None:
            query = query.filter(AuthenticationDecision.created_at <= end_utc)

        if normalized_status is None:
            total = query.count()
            rows = (
                query.order_by(
                    AuthenticationDecision.created_at.desc(),
                    AuthenticationDecision.id.desc(),
                )
                .offset(skip)
                .limit(limit)
                .all()
            )
            snapshots = _load_decision_snapshots(db, [d.id for d, _ in rows])
            paged = [
                DecisionHistoryItem(
                    decision_id=data.decision_id,
                    session_id=data.session_id,
                    session_reference=session_ref,
                    decision_status=data.decision_status,
                    persisted_outcome=data.persisted_outcome,
                    safe_next_action=data.safe_next_action,
                    evidence_quality=data.evidence_quality,
                    reason_codes=data.reason_codes,
                    policy_version=data.policy_version,
                    risk_score_100=data.risk_score_100,
                    is_experimental=data.is_experimental,
                    is_calibrated=data.is_calibrated,
                    is_production_approved=data.is_production_approved,
                    created_at=data.created_at,
                )
                for decision, session_ref in rows
                for data in [serialize_decision_to_data(decision, snapshots.get(str(decision.id)))]
            ]
            return DecisionHistoryData(items=paged, total=total, skip=skip, limit=limit)

        rows = (
            query.order_by(
                AuthenticationDecision.created_at.desc(),
                AuthenticationDecision.id.desc(),
            )
            .limit(1000)
            .all()
        )

        decision_ids = [decision.id for decision, _ in rows]
        snapshots = _load_decision_snapshots(db, decision_ids)

        items_all: List[DecisionHistoryItem] = []
        for decision, session_ref in rows:
            snapshot = snapshots.get(str(decision.id))
            data = serialize_decision_to_data(decision, snapshot)
            if data.decision_status != normalized_status:
                continue
            items_all.append(
                DecisionHistoryItem(
                    decision_id=data.decision_id,
                    session_id=data.session_id,
                    session_reference=session_ref,
                    decision_status=data.decision_status,
                    persisted_outcome=data.persisted_outcome,
                    safe_next_action=data.safe_next_action,
                    evidence_quality=data.evidence_quality,
                    reason_codes=data.reason_codes,
                    policy_version=data.policy_version,
                    risk_score_100=data.risk_score_100,
                    is_experimental=data.is_experimental,
                    is_calibrated=data.is_calibrated,
                    is_production_approved=data.is_production_approved,
                    created_at=data.created_at,
                )
            )

        total = len(items_all)
        paged = items_all[skip : skip + limit]
        return DecisionHistoryData(items=paged, total=total, skip=skip, limit=limit)

    @staticmethod
    def get_session_history(
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        correlation_id: Optional[str] = None,
    ) -> SessionHistoryData:
        session = ReportsAndHistoryService._assert_session_access(
            db, session_id, current_user, correlation_id=correlation_id
        )

        media_assets = (
            db.query(MediaAsset)
            .filter(MediaAsset.session_id == session.id)
            .all()
        )
        media_types = sorted({m.media_type.value for m in media_assets})

        analyses_rows = (
            db.query(AnalysisResult)
            .filter(AnalysisResult.session_id == session.id)
            .order_by(AnalysisResult.created_at.desc(), AnalysisResult.id.desc())
            .all()
        )

        analyses: List[SessionAnalysisSummary] = []
        for row in analyses_rows:
            details = row.details_json if isinstance(row.details_json, dict) else {}
            is_experimental = bool(details.get("is_experimental", True))
            is_calibrated = bool(details.get("is_calibrated", False))
            analyses.append(
                SessionAnalysisSummary(
                    analysis_id=row.id,
                    analysis_type=row.analysis_type.value,
                    status=row.status.value,
                    predicted_class=row.predicted_class,
                    fake_probability=row.fake_probability,
                    confidence=row.confidence,
                    risk_score=row.risk_score,
                    is_experimental=is_experimental,
                    is_calibrated=is_calibrated,
                    error_code=details.get("error_code"),
                    error_message=details.get("error_message"),
                    model_loaded=details.get("model_loaded"),
                    preprocessing_succeeded=details.get("preprocessing_succeeded"),
                    inference_completed=details.get("inference_completed"),
                    face_detected=details.get("face_detected"),
                    quality_status=details.get("quality_status"),
                    challenge_type=details.get("challenge_type"),
                    challenge_completed=details.get("challenge_completed"),
                    presentation_attack_suspected=details.get("presentation_attack_suspected"),
                    risk_level=details.get("risk_level"),
                    evidence_coverage=details.get("evidence_coverage"),
                    events_analyzed=details.get("events_analyzed"),
                    created_at=row.created_at,
                )
            )

        evidence_availability: Dict[str, str] = {}
        for atype in AnalysisType:
            matching = [a for a in analyses_rows if a.analysis_type == atype]
            if not matching:
                evidence_availability[atype.value] = "missing"
            elif any(a.status == AnalysisStatus.COMPLETED for a in matching):
                evidence_availability[atype.value] = "available"
            else:
                evidence_availability[atype.value] = "failed_or_pending"

        decision_rows = (
            db.query(AuthenticationDecision)
            .filter(AuthenticationDecision.session_id == session.id)
            .order_by(
                AuthenticationDecision.created_at.desc(),
                AuthenticationDecision.id.desc(),
            )
            .all()
        )
        snapshots = _load_decision_snapshots(db, [d.id for d in decision_rows])
        decisions: List[SessionDecisionSummary] = []
        for d in decision_rows:
            data = serialize_decision_to_data(d, snapshots.get(str(d.id)))
            decisions.append(
                SessionDecisionSummary(
                    decision_id=data.decision_id,
                    decision_status=data.decision_status,
                    persisted_outcome=data.persisted_outcome,
                    safe_next_action=data.safe_next_action,
                    evidence_quality=data.evidence_quality,
                    reason_codes=data.reason_codes,
                    decision_reasons=data.decision_reasons,
                    policy_version=data.policy_version,
                    is_experimental=data.is_experimental,
                    is_calibrated=data.is_calibrated,
                    is_production_approved=data.is_production_approved,
                    created_at=data.created_at,
                )
            )

        related_refs = [str(session.id)] + [str(d.id) for d in decision_rows]
        audit_rows = (
            db.query(AuditLog)
            .filter(AuditLog.resource_reference.in_(related_refs))
            .order_by(AuditLog.timestamp.desc(), AuditLog.id.desc())
            .limit(100)
            .all()
        )
        audit_events = [
            AuditLogItem(
                audit_id=row.id,
                actor_user_id=row.actor_user_id,
                event_type=row.event_type,
                resource_type=row.resource_type,
                resource_reference=row.resource_reference,
                outcome=row.outcome,
                timestamp=row.timestamp,
                correlation_id=row.correlation_id,
                details=_sanitize_details(row.details_json),
            )
            for row in audit_rows
        ]

        return SessionHistoryData(
            session_id=session.id,
            session_reference=session.session_reference,
            user_id=session.user_id,
            verification_type=session.verification_type.value,
            session_status=session.status.value,
            created_at=session.created_at,
            updated_at=session.updated_at,
            completed_at=session.completed_at,
            media_asset_count=len(media_assets),
            media_types_present=media_types,
            evidence_availability=evidence_availability,
            analyses=analyses,
            decisions=decisions,
            audit_events=audit_events,
        )

    @staticmethod
    def list_audit_logs(
        db: Session,
        current_user: User,
        resource_reference: Optional[str] = None,
        event_type: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        skip: int = 0,
        limit: int = 50,
        correlation_id: Optional[str] = None,
    ) -> AuditLogListData:
        if limit < 1 or limit > 100 or skip < 0:
            raise AppException(
                message="Pagination parameters must satisfy skip >= 0 and 1 <= limit <= 100.",
                code="INVALID_PAGINATION",
                status_code=422,
            )

        start_utc, end_utc = _validate_date_range(start_date, end_date)

        query = db.query(AuditLog)

        if not _is_privileged(current_user):
            owned_session_ids = [
                row[0]
                for row in db.query(VerificationSession.id)
                .filter(VerificationSession.user_id == current_user.id)
                .all()
            ]
            owned_decision_ids: List[uuid.UUID] = []
            if owned_session_ids:
                owned_decision_ids = [
                    row[0]
                    for row in db.query(AuthenticationDecision.id)
                    .filter(AuthenticationDecision.session_id.in_(owned_session_ids))
                    .all()
                ]
            owned_refs = [str(sid) for sid in owned_session_ids] + [
                str(did) for did in owned_decision_ids
            ]
            if owned_refs:
                query = query.filter(
                    or_(
                        AuditLog.actor_user_id == current_user.id,
                        AuditLog.resource_reference.in_(owned_refs),
                    )
                )
            else:
                query = query.filter(AuditLog.actor_user_id == current_user.id)

        if resource_reference is not None:
            query = query.filter(AuditLog.resource_reference == resource_reference.strip())
        if event_type is not None:
            query = query.filter(AuditLog.event_type == event_type.strip())
        if start_utc is not None:
            query = query.filter(AuditLog.timestamp >= start_utc)
        if end_utc is not None:
            query = query.filter(AuditLog.timestamp <= end_utc)

        total = query.count()
        rows = (
            query.order_by(AuditLog.timestamp.desc(), AuditLog.id.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )

        items = [
            AuditLogItem(
                audit_id=row.id,
                actor_user_id=row.actor_user_id,
                event_type=row.event_type,
                resource_type=row.resource_type,
                resource_reference=row.resource_reference,
                outcome=row.outcome,
                timestamp=row.timestamp,
                correlation_id=row.correlation_id,
                details=_sanitize_details(row.details_json),
            )
            for row in rows
        ]

        # Non-recursive audit logging of audit-history access after read completes.
        record_auth_audit_event(
            db,
            event_type="AUDIT_HISTORY_ACCESSED",
            outcome="success",
            actor_user_id=current_user.id,
            resource_reference=resource_reference.strip() if resource_reference else "audit_logs",
            details={
                "filter_event_type": event_type,
                "returned_count": len(items),
                "total_matched": total,
            },
            correlation_id=correlation_id,
        )
        db.commit()

        return AuditLogListData(items=items, total=total, skip=skip, limit=limit)

    @staticmethod
    def generate_session_report(
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        correlation_id: Optional[str] = None,
    ) -> AuthenticationReportData:
        session = ReportsAndHistoryService._assert_session_access(
            db, session_id, current_user, correlation_id=correlation_id
        )

        media_count = (
            db.query(MediaAsset)
            .filter(MediaAsset.session_id == session.id)
            .count()
        )

        analyses_rows = (
            db.query(AnalysisResult)
            .filter(AnalysisResult.session_id == session.id)
            .order_by(AnalysisResult.created_at.desc(), AnalysisResult.id.desc())
            .all()
        )

        decision_rows = (
            db.query(AuthenticationDecision)
            .filter(AuthenticationDecision.session_id == session.id)
            .order_by(
                AuthenticationDecision.created_at.desc(),
                AuthenticationDecision.id.desc(),
            )
            .all()
        )

        related_refs = [str(session.id)] + [str(d.id) for d in decision_rows]
        audit_count = (
            db.query(AuditLog)
            .filter(AuditLog.resource_reference.in_(related_refs))
            .count()
        )

        evidence_by_modality: Dict[str, ModalityEvidenceSummary] = {}
        any_experimental = False
        all_calibrated = bool(analyses_rows)

        for atype in AnalysisType:
            matching = [a for a in analyses_rows if a.analysis_type == atype]
            if not matching:
                evidence_by_modality[atype.value] = ModalityEvidenceSummary(
                    modality=atype.value,
                    availability="missing",
                    analysis_count=0,
                    is_experimental=True,
                    is_calibrated=False,
                    notes=["No persisted analysis records for this modality."],
                )
                continue

            latest = matching[0]
            details = latest.details_json if isinstance(latest.details_json, dict) else {}
            is_exp = bool(details.get("is_experimental", True))
            is_cal = bool(details.get("is_calibrated", False))
            if is_exp:
                any_experimental = True
            if not is_cal:
                all_calibrated = False

            completed_exists = any(a.status == AnalysisStatus.COMPLETED for a in matching)
            availability = "available" if completed_exists else "failed_or_pending"
            notes: List[str] = []
            if is_exp:
                notes.append("Experimental modality output; not calibrated for standalone decisions.")
            if not completed_exists:
                notes.append(f"Latest status is '{latest.status.value}'; no completed evidence.")
            if atype == AnalysisType.LIVENESS:
                notes.append(
                    f"Face detected: {details.get('face_detected', False)} | "
                    f"Quality: {details.get('quality_status', 'unknown')}"
                )
                if details.get("challenge_type"):
                    notes.append(
                        f"Challenge ({details.get('challenge_type')}): "
                        f"{'completed' if details.get('challenge_completed') else 'incomplete'}"
                    )
                if details.get("presentation_attack_suspected"):
                    notes.append("Presentation attack suspected based on experimental PAD cues.")
            if atype == AnalysisType.BEHAVIOUR:
                notes.append(
                    f"Risk level: {details.get('risk_level', latest.predicted_class or 'INCONCLUSIVE')} | "
                    f"Events analyzed: {details.get('events_analyzed', 0)} | "
                    f"Coverage: {details.get('evidence_coverage', 0.0)}"
                )
                indicators = details.get("risk_indicators") or []
                if indicators:
                    names = ", ".join(str(ind.get("indicator")) for ind in indicators[:5])
                    notes.append(f"Active behavioural indicators: {names}")

            evidence_by_modality[atype.value] = ModalityEvidenceSummary(
                modality=atype.value,
                availability=availability,
                analysis_count=len(matching),
                latest_status=latest.status.value,
                latest_predicted_class=latest.predicted_class,
                is_experimental=is_exp,
                is_calibrated=is_cal,
                notes=notes,
            )

        report_id = uuid.uuid4()
        generated_at = datetime.now(timezone.utc)
        limitations: List[str] = [
            "Report generated strictly from persisted database and audit records without re-running inference.",
            "JSON format only; PDF export is not enabled in this environment.",
        ]

        if not decision_rows:
            report_status = "NO_DECISION_AVAILABLE"
            latest_decision_id = None
            decision_status = None
            persisted_outcome = None
            safe_next_action = "EVALUATE_DECISION_OR_COLLECT_EVIDENCE"
            evidence_quality = "unknown"
            policy_version = None
            risk_score_100 = None
            reason_codes: List[str] = ["NO_PERSISTED_DECISION"]
            explanations = [
                "No persisted authentication decision exists for this verification session."
            ]
            is_experimental = True
            is_calibrated = False
            is_production_approved = False
            limitations.append("No authentication decision has been persisted for this session yet.")
        else:
            latest_decision = decision_rows[0]
            snapshots = _load_decision_snapshots(db, [latest_decision.id])
            snapshot = snapshots.get(str(latest_decision.id))
            data = serialize_decision_to_data(latest_decision, snapshot)
            if _snapshot_conflicts_with_decision(latest_decision, snapshot):
                report_status = "INCONCLUSIVE_RECORD_CONFLICT"
                latest_decision_id = data.decision_id
                decision_status = "INCONCLUSIVE_RECORD_CONFLICT"
                persisted_outcome = latest_decision.decision.value
                safe_next_action = "ROUTE_TO_ANALYST_REVIEW"
                evidence_quality = "inconsistent"
                policy_version = data.policy_version
                risk_score_100 = None
                reason_codes = list(dict.fromkeys(data.reason_codes + ["DECISION_SNAPSHOT_CONFLICT"]))
                explanations = [
                    "Integrity warning: persisted AuthenticationDecision outcome conflicts with linked audit snapshot; "
                    "returning safe inconclusive report state."
                ]
                is_experimental = True
                is_calibrated = False
                is_production_approved = False
                limitations.append(
                    "Decision record and audit snapshot disagree; manual analyst verification is required."
                )
            else:
                report_status = data.decision_status
                latest_decision_id = data.decision_id
                decision_status = data.decision_status
                persisted_outcome = data.persisted_outcome
                safe_next_action = data.safe_next_action
                evidence_quality = data.evidence_quality
                policy_version = data.policy_version
                risk_score_100 = data.risk_score_100
                reason_codes = data.reason_codes
                explanations = data.decision_reasons
                is_experimental = data.is_experimental or any_experimental
                is_calibrated = data.is_calibrated and all_calibrated
                is_production_approved = data.is_production_approved

        if is_experimental or not is_calibrated or not is_production_approved:
            limitations.append(
                "Underlying AI evidence is experimental, uncalibrated, or not production-approved; "
                "this assessment does not independently guarantee identity or absence of fraud."
            )

        record_auth_audit_event(
            db,
            event_type="AUTHENTICATION_REPORT_GENERATED",
            outcome="success",
            actor_user_id=current_user.id,
            resource_reference=str(session.id),
            details={
                "report_id": str(report_id),
                "report_status": report_status,
                "latest_decision_id": str(latest_decision_id) if latest_decision_id else None,
                "analysis_count": len(analyses_rows),
                "decision_count": len(decision_rows),
            },
            correlation_id=correlation_id,
        )
        db.commit()

        return AuthenticationReportData(
            report_id=report_id,
            generated_at=generated_at,
            session_id=session.id,
            session_reference=session.session_reference,
            verification_type=session.verification_type.value,
            session_status=session.status.value,
            report_status=report_status,
            latest_decision_id=latest_decision_id,
            decision_status=decision_status,
            persisted_outcome=persisted_outcome,
            safe_next_action=safe_next_action,
            evidence_quality=evidence_quality,
            policy_version=policy_version,
            risk_score_100=risk_score_100,
            reason_codes=reason_codes,
            explanations=explanations,
            evidence_by_modality=evidence_by_modality,
            media_asset_count=media_count,
            analysis_count=len(analyses_rows),
            decision_count=len(decision_rows),
            audit_event_count=audit_count,
            is_experimental=is_experimental,
            is_calibrated=is_calibrated,
            is_production_approved=is_production_approved,
            limitations=limitations,
            disclaimer=REPORT_DISCLAIMER,
        )
