"""Backend service layer for privacy-conscious behavioural signal analysis."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai.behaviour.schemas import BehaviourConfig, BehaviourEvent
from ai.behaviour.scorer import BehaviourScorer
from ai.behaviour.service import BehaviourSignalService
from backend.core.exceptions import AppException, EntityNotFoundError, PermissionDeniedError
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.media_asset import MediaAsset
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.schemas.behaviour import (
    BEHAVIOUR_DISCLAIMER,
    BehaviourAnalysisRequest,
    BehaviourCapabilitiesData,
    BehaviourEventsBatchRequest,
    BehaviourPredictionData,
)
from backend.security.audit import record_auth_audit_event

logger = logging.getLogger("securebank.services.behaviour")


def serialize_behaviour_analysis_to_data(analysis: AnalysisResult) -> BehaviourPredictionData:
    """Convert persisted AnalysisResult (AnalysisType.BEHAVIOUR) into BehaviourPredictionData."""
    details = analysis.details_json or {}
    return BehaviourPredictionData(
        behaviour_analysis_id=analysis.id,
        session_id=analysis.session_id,
        signal_status=details.get("signal_status", analysis.predicted_class or "INCONCLUSIVE"),
        behaviour_score=details.get("behaviour_score"),
        features_used=details.get("features_used", []),
        feature_explanations=details.get("feature_explanations", []),
        data_quality_status=details.get("data_quality_status", "insufficient_data"),
        events_analyzed=int(details.get("events_analyzed", 0)),
        method_version=details.get("method_version", BehaviourScorer.METHOD_VERSION),
        is_synthetic=bool(details.get("is_synthetic", False)),
        is_experimental=bool(details.get("is_experimental", True)),
        is_calibrated=bool(details.get("is_calibrated", False)),
        is_production_approved=bool(details.get("is_production_approved", False)),
        analysis_status=analysis.status.value,
        execution_time_ms=details.get("execution_time_ms"),
        created_at=analysis.created_at,
        risk_level=details.get("risk_level", "INCONCLUSIVE"),
        risk_indicators=list(details.get("risk_indicators") or []),
        evidence_coverage=float(details.get("evidence_coverage", 0.0)),
        disclaimer=BEHAVIOUR_DISCLAIMER,
        details=details.get("features_summary"),
    )


class BehaviourBackendService:
    """Orchestrates authorized session event collection, behavioural scoring, and DB persistence."""

    def get_capabilities(self) -> BehaviourCapabilitiesData:
        return BehaviourCapabilitiesData(
            available=True,
            is_production_approved=False,
            is_calibrated=False,
            method_version=BehaviourScorer.METHOD_VERSION,
            status_message=(
                "Experimental rule-based behavioural signal baseline available; "
                "no production-approved behavioural model is deployed."
            ),
        )

    def _collect_sanitized_session_events(
        self,
        db: Session,
        session: VerificationSession,
        max_events: int,
    ) -> List[BehaviourEvent]:
        """Collect strictly non-PII, bounded lifecycle/media/audit timestamps for a session."""
        events: List[BehaviourEvent] = []

        # 1. Session creation and completion timestamps
        events.append(
            BehaviourEvent(
                event_category="session_lifecycle",
                outcome="success" if session.status.value != "failed" else "failure",
                timestamp=session.created_at,
            )
        )
        if session.completed_at is not None:
            events.append(
                BehaviourEvent(
                    event_category="session_lifecycle",
                    outcome="completed" if session.status.value == "completed" else session.status.value,
                    timestamp=session.completed_at,
                )
            )

        # 2. Media asset ingestion timestamps & processing outcomes (no filenames or raw bytes)
        assets = db.execute(
            select(MediaAsset)
            .where(MediaAsset.session_id == session.id)
            .order_by(MediaAsset.created_at.asc())
            .limit(max_events)
        ).scalars().all()
        for asset in assets:
            events.append(
                BehaviourEvent(
                    event_category="media_upload",
                    outcome="failure" if asset.processing_status.value == "failed" else "success",
                    timestamp=asset.created_at,
                )
            )

        # 3. Prior analysis execution timestamps & outcomes (excluding behaviour itself to avoid self-feedback)
        analyses = db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.session_id == session.id,
                AnalysisResult.analysis_type != AnalysisType.BEHAVIOUR,
            )
            .order_by(AnalysisResult.created_at.asc())
            .limit(max_events)
        ).scalars().all()
        for ar in analyses:
            events.append(
                BehaviourEvent(
                    event_category="analysis",
                    outcome="failure" if ar.status == AnalysisStatus.FAILED else "success",
                    timestamp=ar.created_at,
                )
            )

        # 4. Session-scoped AuditLog events (including telemetry batches & challenge lifecycle)
        audit_rows = db.execute(
            select(AuditLog)
            .where(AuditLog.resource_reference == str(session.id))
            .order_by(AuditLog.timestamp.asc())
            .limit(max_events)
        ).scalars().all()
        for al in audit_rows:
            if al.event_type == "BEHAVIOUR_TELEMETRY_BATCH" and isinstance(al.details_json, dict):
                for item in al.details_json.get("events", []):
                    try:
                        ts_val = datetime.fromisoformat(item["timestamp"])
                    except Exception:
                        continue
                    events.append(
                        BehaviourEvent(
                            event_category=str(item.get("event_category", "navigation")),
                            event_action=str(item.get("event_action", "")),
                            outcome=str(item.get("outcome", "success")),
                            timestamp=ts_val,
                            duration_ms=item.get("duration_ms"),
                        )
                    )
            else:
                events.append(
                    BehaviourEvent(
                        event_category="security_audit",
                        outcome=al.outcome,
                        timestamp=al.timestamp,
                    )
                )

        # 5. Liveness challenge events bound to this session (without modifying liveness logic)
        challenge_rows = db.execute(
            select(AuditLog)
            .where(
                AuditLog.event_type.in_(["LIVENESS_CHALLENGE_ISSUED", "LIVENESS_CHALLENGE_CONSUMED"]),
            )
            .order_by(AuditLog.timestamp.asc())
            .limit(max_events)
        ).scalars().all()
        for ch_row in challenge_rows:
            if isinstance(ch_row.details_json, dict) and ch_row.details_json.get("session_id") == str(session.id):
                events.append(
                    BehaviourEvent(
                        event_category="liveness_challenge",
                        event_action="issued" if ch_row.event_type == "LIVENESS_CHALLENGE_ISSUED" else "consumed",
                        outcome=ch_row.outcome,
                        timestamp=ch_row.timestamp,
                    )
                )

        return events[:max_events]

    def record_session_events(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        payload: BehaviourEventsBatchRequest,
    ) -> dict:
        """Validate and persist a bounded batch of sanitized interaction events."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()
        if not session:
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER, UserRole.AUDITOR)
        if not is_owner and not is_privileged:
            raise PermissionDeniedError("Access forbidden: you do not have permission to record events for this session.")

        now_utc = datetime.now(timezone.utc)
        max_future = now_utc + timedelta(seconds=60)
        accepted = []
        ignored = 0
        seen = set()

        for ev in payload.events:
            ts = ev.timestamp.replace(tzinfo=timezone.utc) if ev.timestamp.tzinfo is None else ev.timestamp.astimezone(timezone.utc)
            if ts > max_future:
                raise AppException(
                    message="Event timestamp cannot be in the future.",
                    code="INVALID_EVENT_TIMESTAMP",
                    status_code=422,
                )
            key = (ev.event_category, ev.event_action, ev.outcome, ts.isoformat())
            if key in seen:
                ignored += 1
                continue
            seen.add(key)
            accepted.append(
                {
                    "event_category": ev.event_category,
                    "event_action": ev.event_action,
                    "outcome": ev.outcome,
                    "timestamp": ts.isoformat(),
                    "duration_ms": ev.duration_ms,
                }
            )

        record_auth_audit_event(
            db=db,
            event_type="BEHAVIOUR_TELEMETRY_BATCH",
            outcome="success",
            actor_user_id=current_user.id,
            resource_reference=str(session.id),
            details={"session_id": str(session.id), "events": accepted},
        )
        return {
            "session_id": session.id,
            "accepted_count": len(accepted),
            "ignored_count": ignored,
        }

    def analyze_session(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
        request_params: Optional[BehaviourAnalysisRequest] = None,
    ) -> AnalysisResult:
        """Compute behavioural signal assessment from authorized server-side session data."""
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
                details={"session_id": str(session_id), "modality": "behaviour"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to analyze this session.")

        params = request_params or BehaviourAnalysisRequest()
        cfg = BehaviourConfig(
            max_events=params.max_events,
            min_events_required=params.min_events_required,
        )
        events = self._collect_sanitized_session_events(db, session, max_events=cfg.max_events)

        svc = BehaviourSignalService(config=cfg)
        assessment = svc.analyze_events(events)

        details_payload = {
            "signal_status": assessment.signal_status.value,
            "behaviour_score": assessment.behaviour_score,
            "features_used": assessment.features_used,
            "feature_explanations": assessment.feature_explanations,
            "data_quality_status": assessment.data_quality_status.value,
            "events_analyzed": assessment.events_analyzed,
            "method_version": assessment.method_version,
            "is_synthetic": assessment.is_synthetic,
            "is_experimental": assessment.is_experimental,
            "is_calibrated": assessment.is_calibrated,
            "is_production_approved": assessment.is_production_approved,
            "features_summary": assessment.features_summary,
            "notes": assessment.notes,
            "execution_time_ms": assessment.execution_time_ms,
            "risk_level": assessment.risk_level,
            "risk_indicators": assessment.risk_indicators,
            "evidence_coverage": assessment.evidence_coverage,
        }

        analysis = AnalysisResult(
            session_id=session.id,
            media_asset_id=None,
            analysis_type=AnalysisType.BEHAVIOUR,
            predicted_class=assessment.signal_status.value,
            fake_probability=None,  # Heuristic score is not a fraud probability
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

        return analysis

    def get_analysis_result(
        self,
        db: Session,
        analysis_id: uuid.UUID,
        current_user: User,
    ) -> AnalysisResult:
        """Retrieve single behavioural analysis enforcing ownership and RBAC."""
        analysis = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.id == analysis_id,
                AnalysisResult.analysis_type == AnalysisType.BEHAVIOUR,
            )
        ).scalar_one_or_none()

        if not analysis:
            raise EntityNotFoundError(f"Behavioural analysis '{analysis_id}' not found.")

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
                details={"analysis_id": str(analysis_id), "modality": "behaviour"},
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
        """List behavioural analyses for an authorized verification session."""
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
                AnalysisResult.analysis_type == AnalysisType.BEHAVIOUR,
            )
            .order_by(AnalysisResult.created_at.desc())
            .offset(clamped_skip)
            .limit(clamped_limit)
        ).scalars().all()
        return list(analyses)
