"""Comprehensive automated test suite for Step 17: Reports, Audit Logs, and History.

Uses synthetic fixtures only. Verifies RBAC/IDOR enforcement, bounded pagination,
deterministic ordering, secret/path redaction, date-range validation, and
non-mutating structured report generation from persisted records.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.authentication_decision import (
    AuthenticationDecision,
    DecisionOutcome,
)
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import (
    SessionStatus,
    VerificationSession,
    VerificationType,
)
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password


@pytest.fixture
def isolated_reports_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[Dict[str, object], None, None]:
    db_path = tmp_path / "test_step17.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()

    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    db = TestingSessionLocal()
    try:
        analyst_a = User(
            email="rep_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        analyst_b = User(
            email="rep_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        auditor = User(
            email="rep_auditor@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.AUDITOR,
            is_active=True,
        )
        db.add_all([analyst_a, analyst_b, auditor])
        db.commit()
        db.refresh(analyst_a)
        db.refresh(analyst_b)
        db.refresh(auditor)

        now_utc = datetime.now(timezone.utc)
        sess_a = VerificationSession(
            user_id=analyst_a.id,
            session_reference="KYC-REP-A1",
            verification_type=VerificationType.MULTIMODAL_AUTH,
            status=SessionStatus.COMPLETED,
            created_at=now_utc - timedelta(hours=2),
            updated_at=now_utc - timedelta(hours=1),
            completed_at=now_utc - timedelta(hours=1),
        )
        sess_a_no_dec = VerificationSession(
            user_id=analyst_a.id,
            session_reference="KYC-REP-A2",
            verification_type=VerificationType.VIDEO_KYC,
            created_at=now_utc - timedelta(minutes=30),
        )
        sess_b = VerificationSession(
            user_id=analyst_b.id,
            session_reference="KYC-REP-B1",
            verification_type=VerificationType.VIDEO_KYC,
            status=SessionStatus.COMPLETED,
            created_at=now_utc - timedelta(hours=3),
        )
        db.add_all([sess_a, sess_a_no_dec, sess_b])
        db.commit()
        db.refresh(sess_a)
        db.refresh(sess_a_no_dec)
        db.refresh(sess_b)

        media_a = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.VIDEO,
            storage_key="secret/path/to/video_a.mp4",
            original_filename="private_customer_video.mp4",
            mime_type="video/mp4",
            file_size_bytes=1024,
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add(media_a)

        analysis_video = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.VIDEO,
            status=AnalysisStatus.COMPLETED,
            predicted_class="real",
            fake_probability=0.12,
            confidence=0.88,
            risk_score=12.0,
            details_json={"is_experimental": True, "is_calibrated": False},
            created_at=now_utc - timedelta(minutes=50),
        )
        analysis_audio_failed = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.AUDIO,
            status=AnalysisStatus.FAILED,
            details_json={"error_code": "AUDIO_DECODE_FAILED", "is_experimental": True},
            created_at=now_utc - timedelta(minutes=45),
        )
        db.add_all([analysis_video, analysis_audio_failed])

        dec_a_old = AuthenticationDecision(
            session_id=sess_a.id,
            decision=DecisionOutcome.MANUAL_REVIEW,
            risk_score=None,
            reason_codes_json=["EXPERIMENTAL_EVIDENCE_ONLY"],
            policy_version="policy-v1.0.0",
            created_at=now_utc - timedelta(minutes=40),
        )
        dec_a_new = AuthenticationDecision(
            session_id=sess_a.id,
            decision=DecisionOutcome.MANUAL_REVIEW,
            risk_score=None,
            reason_codes_json=["STEP_UP_REQUIRED_EXPERIMENTAL_HIGH_RISK"],
            policy_version="policy-v1.0.0",
            created_at=now_utc - timedelta(minutes=20),
        )
        dec_b = AuthenticationDecision(
            session_id=sess_b.id,
            decision=DecisionOutcome.MANUAL_REVIEW,
            risk_score=None,
            reason_codes_json=["NO_USABLE_EVIDENCE"],
            policy_version="policy-v1.0.0",
            created_at=now_utc - timedelta(minutes=10),
        )
        db.add_all([dec_a_old, dec_a_new, dec_b])
        db.commit()
        db.refresh(dec_a_old)
        db.refresh(dec_a_new)
        db.refresh(dec_b)

        audit_snap_a_old = AuditLog(
            actor_user_id=analyst_a.id,
            event_type="AUTHENTICATION_DECISION_EVALUATED",
            resource_type="authentication_decision",
            resource_reference=str(dec_a_old.id),
            outcome="success",
            timestamp=now_utc - timedelta(minutes=40),
            details_json={
                "decision_status": "REVIEW_REQUIRED",
                "safe_next_action": "ROUTE_TO_ANALYST_REVIEW",
                "evidence_quality": "experimental_only",
                "decision_reasons": ["Experimental evidence requires human review."],
                "reason_codes": ["EXPERIMENTAL_EVIDENCE_ONLY"],
                "is_experimental": True,
                "is_calibrated": False,
                "is_production_approved": False,
                "storage_key": "should/be/redacted.mp4",
                "otp": "999888",
            },
        )
        audit_snap_a_new = AuditLog(
            actor_user_id=analyst_a.id,
            event_type="AUTHENTICATION_DECISION_EVALUATED",
            resource_type="authentication_decision",
            resource_reference=str(dec_a_new.id),
            outcome="success",
            timestamp=now_utc - timedelta(minutes=20),
            details_json={
                "decision_status": "STEP_UP_REQUIRED",
                "safe_next_action": "TRIGGER_STEP_UP_VERIFICATION",
                "evidence_quality": "experimental_only",
                "decision_reasons": ["Step-up verification required."],
                "reason_codes": ["STEP_UP_REQUIRED_EXPERIMENTAL_HIGH_RISK"],
                "is_experimental": True,
                "is_calibrated": False,
                "is_production_approved": False,
            },
        )
        audit_snap_b = AuditLog(
            actor_user_id=analyst_b.id,
            event_type="AUTHENTICATION_DECISION_EVALUATED",
            resource_type="authentication_decision",
            resource_reference=str(dec_b.id),
            outcome="success",
            timestamp=now_utc - timedelta(minutes=10),
            details_json={
                "decision_status": "ABSTAIN",
                "safe_next_action": "COLLECT_ADDITIONAL_EVIDENCE",
                "evidence_quality": "insufficient",
                "decision_reasons": ["No usable evidence."],
                "reason_codes": ["NO_USABLE_EVIDENCE"],
                "is_experimental": True,
                "is_calibrated": False,
                "is_production_approved": False,
                "token": "secret-jwt-token-b",
            },
        )
        db.add_all([audit_snap_a_old, audit_snap_a_new, audit_snap_b])
        db.commit()

        token_a, _, _ = create_access_token(
            subject=str(analyst_a.id), custom_claims={"role": analyst_a.role.value}
        )
        token_b, _, _ = create_access_token(
            subject=str(analyst_b.id), custom_claims={"role": analyst_b.role.value}
        )
        token_auditor, _, _ = create_access_token(
            subject=str(auditor.id), custom_claims={"role": auditor.role.value}
        )

        yield {
            "client": client,
            "db": db,
            "SessionLocal": TestingSessionLocal,
            "analyst_a": analyst_a,
            "analyst_b": analyst_b,
            "auditor": auditor,
            "sess_a": sess_a,
            "sess_a_no_dec": sess_a_no_dec,
            "sess_b": sess_b,
            "dec_a_old": dec_a_old,
            "dec_a_new": dec_a_new,
            "dec_b": dec_b,
            "token_a": token_a,
            "token_b": token_b,
            "token_auditor": token_auditor,
        }
    finally:
        db.close()
        app.dependency_overrides.clear()
        get_settings.cache_clear()


class TestStep17ReportsHistoryAPI:
    def test_unauthenticated_requests_rejected(
        self, isolated_reports_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_reports_env["client"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_reports_env["sess_a"]  # type: ignore[assignment]

        for method, path in [
            ("GET", "/api/v1/decisions"),
            ("GET", f"/api/v1/sessions/{sess_a.id}/history"),
            ("GET", "/api/v1/audit-logs"),
            ("GET", f"/api/v1/sessions/{sess_a.id}/report"),
        ]:
            resp = client.request(method, path)
            assert resp.status_code == 401

    def test_decision_history_pagination_filtering_and_rbac(
        self, isolated_reports_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_reports_env["client"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_reports_env["sess_a"]  # type: ignore[assignment]
        sess_b: VerificationSession = isolated_reports_env["sess_b"]  # type: ignore[assignment]
        dec_a_new: AuthenticationDecision = isolated_reports_env["dec_a_new"]  # type: ignore[assignment]
        dec_a_old: AuthenticationDecision = isolated_reports_env["dec_a_old"]  # type: ignore[assignment]
        token_a: str = isolated_reports_env["token_a"]  # type: ignore[assignment]
        token_auditor: str = isolated_reports_env["token_auditor"]  # type: ignore[assignment]
        db: Session = isolated_reports_env["db"]  # type: ignore[assignment]

        # Analyst A only sees their own 2 decisions, newest first
        resp = client.get(
            "/api/v1/decisions",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["total"] == 2
        assert [item["decision_id"] for item in data["items"]] == [
            str(dec_a_new.id),
            str(dec_a_old.id),
        ]

        # Pagination slice
        resp_page = client.get(
            "/api/v1/decisions?skip=1&limit=1",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_page.status_code == 200
        assert resp_page.json()["data"]["total"] == 2
        assert len(resp_page.json()["data"]["items"]) == 1
        assert resp_page.json()["data"]["items"][0]["decision_id"] == str(dec_a_old.id)

        # Filter by decision_status
        resp_filtered = client.get(
            "/api/v1/decisions?decision_status=STEP_UP_REQUIRED",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_filtered.status_code == 200
        assert resp_filtered.json()["data"]["total"] == 1
        assert resp_filtered.json()["data"]["items"][0]["decision_id"] == str(dec_a_new.id)

        # Auditor sees all 3 decisions across users
        resp_aud = client.get(
            "/api/v1/decisions",
            headers={"Authorization": f"Bearer {token_auditor}"},
        )
        assert resp_aud.status_code == 200
        assert resp_aud.json()["data"]["total"] == 3

        # Analyst A cannot filter by Analyst B's session_id (IDOR + audit log)
        resp_idor = client.get(
            f"/api/v1/decisions?session_id={sess_b.id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_idor.status_code == 403
        idor_audit = (
            db.query(AuditLog)
            .filter(
                AuditLog.event_type == "UNAUTHORIZED_RESOURCE_ACCESS",
                AuditLog.resource_reference == str(sess_b.id),
            )
            .first()
        )
        assert idor_audit is not None

        # Validation errors: limit > 100, invalid decision_status, invalid/broad date range
        assert (
            client.get(
                "/api/v1/decisions?limit=101",
                headers={"Authorization": f"Bearer {token_a}"},
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/v1/decisions?decision_status=BOGUS",
                headers={"Authorization": f"Bearer {token_a}"},
            ).status_code
            == 422
        )
        now = datetime.now(timezone.utc)
        resp_bad_dates = client.get(
            "/api/v1/decisions",
            params={
                "start_date": now.isoformat(),
                "end_date": (now - timedelta(days=1)).isoformat(),
            },
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_bad_dates.status_code == 422

        resp_broad_dates = client.get(
            "/api/v1/decisions",
            params={
                "start_date": (now - timedelta(days=400)).isoformat(),
                "end_date": now.isoformat(),
            },
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_broad_dates.status_code == 422

        # Filtering own session works
        resp_own_sess = client.get(
            f"/api/v1/decisions?session_id={sess_a.id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_own_sess.status_code == 200
        assert resp_own_sess.json()["data"]["total"] == 2

    def test_session_history_and_redaction(
        self, isolated_reports_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_reports_env["client"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_reports_env["sess_a"]  # type: ignore[assignment]
        token_a: str = isolated_reports_env["token_a"]  # type: ignore[assignment]
        token_b: str = isolated_reports_env["token_b"]  # type: ignore[assignment]

        resp = client.get(
            f"/api/v1/sessions/{sess_a.id}/history",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp.status_code == 200
        body = resp.json()["data"]
        assert body["session_id"] == str(sess_a.id)
        assert body["media_asset_count"] == 1
        assert body["media_types_present"] == ["video"]
        assert body["evidence_availability"]["video"] == "available"
        assert body["evidence_availability"]["audio"] == "failed_or_pending"
        assert body["evidence_availability"]["liveness"] == "missing"
        assert len(body["analyses"]) == 2
        assert len(body["decisions"]) == 2
        assert len(body["audit_events"]) >= 2

        # Ensure sensitive paths, filenames, and OTPs are never leaked
        raw_text = resp.text
        assert "secret/path/to/video_a.mp4" not in raw_text
        assert "private_customer_video.mp4" not in raw_text
        assert "should/be/redacted.mp4" not in raw_text
        assert "999888" not in raw_text

        # IDOR check for Analyst B
        resp_b = client.get(
            f"/api/v1/sessions/{sess_a.id}/history",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp_b.status_code == 403

        # Not found
        resp_missing = client.get(
            f"/api/v1/sessions/{uuid.uuid4()}/history",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_missing.status_code == 404

    def test_audit_logs_rbac_redaction_and_non_recursive(
        self, isolated_reports_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_reports_env["client"]  # type: ignore[assignment]
        dec_b: AuthenticationDecision = isolated_reports_env["dec_b"]  # type: ignore[assignment]
        token_a: str = isolated_reports_env["token_a"]  # type: ignore[assignment]
        token_auditor: str = isolated_reports_env["token_auditor"]  # type: ignore[assignment]
        db: Session = isolated_reports_env["db"]  # type: ignore[assignment]

        # Analyst A only sees their own audit events, never Analyst B's
        resp_a = client.get(
            "/api/v1/audit-logs",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_a.status_code == 200
        refs_a = {item["resource_reference"] for item in resp_a.json()["data"]["items"]}
        assert str(dec_b.id) not in refs_a
        assert "999888" not in resp_a.text
        assert "should/be/redacted.mp4" not in resp_a.text

        # Auditor sees all logs, with secrets redacted
        resp_aud = client.get(
            "/api/v1/audit-logs?event_type=AUTHENTICATION_DECISION_EVALUATED",
            headers={"Authorization": f"Bearer {token_auditor}"},
        )
        assert resp_aud.status_code == 200
        assert resp_aud.json()["data"]["total"] == 3
        assert "secret-jwt-token-b" not in resp_aud.text

        # Non-recursive audit logging recorded AUDIT_HISTORY_ACCESSED
        access_logs = (
            db.query(AuditLog)
            .filter(AuditLog.event_type == "AUDIT_HISTORY_ACCESSED")
            .all()
        )
        assert len(access_logs) == 2

    def test_structured_report_persisted_only_non_mutating_and_deterministic(
        self, isolated_reports_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_reports_env["client"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_reports_env["sess_a"]  # type: ignore[assignment]
        sess_a_no_dec: VerificationSession = isolated_reports_env["sess_a_no_dec"]  # type: ignore[assignment]
        dec_a_new: AuthenticationDecision = isolated_reports_env["dec_a_new"]  # type: ignore[assignment]
        token_a: str = isolated_reports_env["token_a"]  # type: ignore[assignment]
        db: Session = isolated_reports_env["db"]  # type: ignore[assignment]

        before_analyses = db.query(AnalysisResult).count()
        before_decisions = db.query(AuthenticationDecision).count()

        # Report for session with STEP_UP_REQUIRED decision
        resp1 = client.get(
            f"/api/v1/sessions/{sess_a.id}/report",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp1.status_code == 200
        r1 = resp1.json()["data"]
        assert r1["report_status"] == "STEP_UP_REQUIRED"
        assert r1["latest_decision_id"] == str(dec_a_new.id)
        assert r1["is_experimental"] is True
        assert r1["is_calibrated"] is False
        assert r1["is_production_approved"] is False
        assert "does not independently guarantee identity" in r1["disclaimer"]
        assert r1["evidence_by_modality"]["video"]["availability"] == "available"
        assert r1["evidence_by_modality"]["audio"]["availability"] == "failed_or_pending"

        # Repeated call is deterministic in assessment fields and non-mutating
        resp2 = client.get(
            f"/api/v1/sessions/{sess_a.id}/report",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp2.status_code == 200
        r2 = resp2.json()["data"]
        assert r2["report_status"] == r1["report_status"]
        assert r2["latest_decision_id"] == r1["latest_decision_id"]
        assert r2["reason_codes"] == r1["reason_codes"]
        assert r2["evidence_by_modality"] == r1["evidence_by_modality"]

        assert db.query(AnalysisResult).count() == before_analyses
        assert db.query(AuthenticationDecision).count() == before_decisions

        # Audit event recorded for report generation
        rep_audit = (
            db.query(AuditLog)
            .filter(
                AuditLog.event_type == "AUTHENTICATION_REPORT_GENERATED",
                AuditLog.resource_reference == str(sess_a.id),
            )
            .all()
        )
        assert len(rep_audit) == 2

        # Session with no decision returns NO_DECISION_AVAILABLE
        resp_none = client.get(
            f"/api/v1/sessions/{sess_a_no_dec.id}/report",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert resp_none.status_code == 200
        r_none = resp_none.json()["data"]
        assert r_none["report_status"] == "NO_DECISION_AVAILABLE"
        assert r_none["latest_decision_id"] is None
        assert r_none["is_experimental"] is True
        assert r_none["is_production_approved"] is False
