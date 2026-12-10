"""Comprehensive security, integrity, and performance hardening tests for Step 18.

Uses synthetic fixtures only. Verifies rate limiting, Audit 3 remediations
(AUDIT-03-SEC-01, AUDIT-03-INT-01, AUDIT-03-FUS-01, AUDIT-03-FUS-02, AUDIT-03-LIV-01),
Step 17 decision-snapshot conflict handling, RBAC/IDOR protections, and bounded resource limits.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ai.decision.engine import AuthenticationDecisionEngine
from ai.decision.schemas import DecisionStatus, EvidenceItem
from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.schemas import FusionConfig, FusionStatus, ModalityInput, ModalityName
from ai.liveness.face_quality import FaceQualityAnalyzer
from ai.liveness.schemas import FaceQualityStatus
from backend.core.config import SecuritySettings, get_settings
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
from backend.security.rate_limit import get_rate_limiter


@pytest.fixture
def isolated_sec_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[Dict[str, object], None, None]:
    get_rate_limiter().clear_all()
    db_path = tmp_path / "test_step18.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("RATE_LIMIT_INFERENCE_ATTEMPTS", "5")
    monkeypatch.setenv("RATE_LIMIT_INFERENCE_WINDOW_SECONDS", "60")
    monkeypatch.setenv("RATE_LIMIT_DECISION_ATTEMPTS", "2")
    monkeypatch.setenv("RATE_LIMIT_DECISION_WINDOW_SECONDS", "60")
    monkeypatch.setenv("RATE_LIMIT_REPORTS_ATTEMPTS", "4")
    monkeypatch.setenv("RATE_LIMIT_REPORTS_WINDOW_SECONDS", "60")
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
            email="sec_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        analyst_b = User(
            email="sec_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add_all([analyst_a, analyst_b])
        db.commit()
        db.refresh(analyst_a)
        db.refresh(analyst_b)

        now_utc = datetime.now(timezone.utc)
        sess_a = VerificationSession(
            user_id=analyst_a.id,
            session_reference="KYC-SEC-A1",
            verification_type=VerificationType.MULTIMODAL_AUTH,
            status=SessionStatus.COMPLETED,
            created_at=now_utc,
        )
        sess_b = VerificationSession(
            user_id=analyst_b.id,
            session_reference="KYC-SEC-B1",
            verification_type=VerificationType.MULTIMODAL_AUTH,
            status=SessionStatus.COMPLETED,
            created_at=now_utc,
        )
        db.add_all([sess_a, sess_b])
        db.commit()
        db.refresh(sess_a)
        db.refresh(sess_b)

        asset_a_aud = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.AUDIO,
            storage_key="audio/sec_a.wav",
            original_filename="sec_a.wav",
            mime_type="audio/wav",
            file_size_bytes=512,
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        asset_a_vid = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.VIDEO,
            storage_key="video/sec_a.mp4",
            original_filename="sec_a.mp4",
            mime_type="video/mp4",
            file_size_bytes=1024,
            sha256_checksum="b" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add_all([asset_a_aud, asset_a_vid])

        r_vid = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.VIDEO,
            status=AnalysisStatus.COMPLETED,
            predicted_class="genuine",
            fake_probability=0.10,
            details_json={"is_experimental": True, "is_calibrated": False},
            created_at=now_utc,
        )
        r_aud = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.AUDIO,
            status=AnalysisStatus.COMPLETED,
            predicted_class="genuine",
            fake_probability=0.20,
            details_json={"is_experimental": True, "is_calibrated": False},
            created_at=now_utc,
        )
        db.add_all([r_vid, r_aud])
        db.commit()
        db.refresh(asset_a_aud)
        db.refresh(asset_a_vid)

        tok_a, _, _ = create_access_token(
            subject=str(analyst_a.id), custom_claims={"role": analyst_a.role.value}
        )
        tok_b, _, _ = create_access_token(
            subject=str(analyst_b.id), custom_claims={"role": analyst_b.role.value}
        )

        yield {
            "client": client,
            "db": db,
            "analyst_a": analyst_a,
            "analyst_b": analyst_b,
            "sess_a": sess_a,
            "sess_b": sess_b,
            "asset_a_aud": asset_a_aud,
            "asset_a_vid": asset_a_vid,
            "tok_a": tok_a,
            "tok_b": tok_b,
        }
    finally:
        get_rate_limiter().clear_all()
        db.close()
        app.dependency_overrides.clear()
        get_settings.cache_clear()


class TestStep18RateLimiting:
    def test_rate_limit_config_validation_rejects_invalid(self) -> None:
        with pytest.raises(ValidationError):
            SecuritySettings(rate_limit_inference_attempts=0)
        with pytest.raises(ValidationError):
            SecuritySettings(rate_limit_evaluation_window_seconds=0)

    def test_rate_limit_enforcement_isolation_and_reset(
        self, isolated_sec_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_sec_env["client"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_sec_env["sess_a"]  # type: ignore[assignment]
        sess_b: VerificationSession = isolated_sec_env["sess_b"]  # type: ignore[assignment]
        tok_a: str = isolated_sec_env["tok_a"]  # type: ignore[assignment]
        tok_b: str = isolated_sec_env["tok_b"]  # type: ignore[assignment]

        # Decision limit is 2 per window
        for _ in range(2):
            r = client.post(
                f"/api/v1/sessions/{sess_a.id}/decision",
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert r.status_code == 200

        r_429 = client.post(
            f"/api/v1/sessions/{sess_a.id}/decision",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert r_429.status_code == 429
        assert "Retry-After" in r_429.headers

        # User B is isolated from User A's exhaustion
        r_b = client.post(
            f"/api/v1/sessions/{sess_b.id}/decision",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        assert r_b.status_code == 200

        # Reset/expiry restores access
        get_rate_limiter().clear_all()
        r_after = client.post(
            f"/api/v1/sessions/{sess_a.id}/decision",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert r_after.status_code == 200

        # Unauthenticated requests cannot bypass protection
        r_unauth = client.post(f"/api/v1/sessions/{sess_a.id}/decision")
        assert r_unauth.status_code == 401


class TestStep18AuditLinkageAndIntegrity:
    def test_audit_03_int_01_session_resource_reference_populated(
        self, isolated_sec_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_sec_env["client"]  # type: ignore[assignment]
        db: Session = isolated_sec_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_sec_env["sess_a"]  # type: ignore[assignment]
        asset_a_aud: MediaAsset = isolated_sec_env["asset_a_aud"]  # type: ignore[assignment]
        asset_a_vid: MediaAsset = isolated_sec_env["asset_a_vid"]  # type: ignore[assignment]
        tok_a: str = isolated_sec_env["tok_a"]  # type: ignore[assignment]
        tok_b: str = isolated_sec_env["tok_b"]  # type: ignore[assignment]

        # Unauthorized cross-user attempts across Steps 12-15
        assert (
            client.post(
                f"/api/v1/media/{asset_a_aud.id}/analyze/audio",
                headers={"Authorization": f"Bearer {tok_b}"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/media/{asset_a_vid.id}/analyze/liveness",
                headers={"Authorization": f"Bearer {tok_b}"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/sessions/{sess_a.id}/analyze/behaviour",
                headers={"Authorization": f"Bearer {tok_b}"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/sessions/{sess_a.id}/analyze/fusion",
                headers={"Authorization": f"Bearer {tok_b}"},
            ).status_code
            == 403
        )

        # Authorized fusion also logs MULTIMODAL_FUSION_COMPUTED with resource_reference=str(sess_a.id)
        assert (
            client.post(
                f"/api/v1/sessions/{sess_a.id}/analyze/fusion",
                headers={"Authorization": f"Bearer {tok_a}"},
            ).status_code
            == 200
        )

        linked_logs = (
            db.query(AuditLog)
            .filter(AuditLog.resource_reference == str(sess_a.id))
            .all()
        )
        event_types = {log.event_type for log in linked_logs}
        assert "unauthorized_media_analysis_attempt" in event_types
        assert "unauthorized_analysis_access_attempt" in event_types
        assert "MULTIMODAL_FUSION_COMPUTED" in event_types

    def test_crafted_resource_reference_cannot_bypass_audit_ownership(
        self, isolated_sec_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_sec_env["client"]  # type: ignore[assignment]
        db: Session = isolated_sec_env["db"]  # type: ignore[assignment]
        analyst_b: User = isolated_sec_env["analyst_b"]  # type: ignore[assignment]
        sess_b: VerificationSession = isolated_sec_env["sess_b"]  # type: ignore[assignment]
        tok_a: str = isolated_sec_env["tok_a"]  # type: ignore[assignment]

        secret_audit = AuditLog(
            actor_user_id=analyst_b.id,
            event_type="SENSITIVE_B_EVENT",
            resource_type="verification_session",
            resource_reference=str(sess_b.id),
            outcome="success",
            details_json={"token": "must-not-leak"},
        )
        db.add(secret_audit)
        db.commit()

        resp = client.get(
            f"/api/v1/audit-logs?resource_reference={sess_b.id}",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["total"] == 0
        assert "SENSITIVE_B_EVENT" not in resp.text
        assert "must-not-leak" not in resp.text


class TestStep18FusionLivenessAndReportSafety:
    def test_fusion_risk_score_uncalibrated_and_consensus_guards(
        self, isolated_sec_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_sec_env["client"]  # type: ignore[assignment]
        db: Session = isolated_sec_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_sec_env["sess_a"]  # type: ignore[assignment]
        sess_b: VerificationSession = isolated_sec_env["sess_b"]  # type: ignore[assignment]
        tok_a: str = isolated_sec_env["tok_a"]  # type: ignore[assignment]
        tok_b: str = isolated_sec_env["tok_b"]  # type: ignore[assignment]

        # 2-modality fusion: risk_score in DB is None (AUDIT-03-FUS-01), consensus is True
        r_two = client.post(
            f"/api/v1/sessions/{sess_a.id}/analyze/fusion",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert r_two.status_code == 200
        d_two = r_two.json()["data"]
        assert d_two["is_calibrated"] is False
        assert d_two["is_multimodal_consensus"] is True
        row = (
            db.query(AnalysisResult)
            .filter(AnalysisResult.id == uuid.UUID(d_two["fusion_analysis_id"]))
            .one()
        )
        assert row.fake_probability is None
        assert row.risk_score is None

        # 1-modality session: default API (min_valid_modalities=2) abstains (AUDIT-03-FUS-02)
        db.add(
            AnalysisResult(
                session_id=sess_b.id,
                analysis_type=AnalysisType.VIDEO,
                status=AnalysisStatus.COMPLETED,
                predicted_class="genuine",
                fake_probability=0.10,
                details_json={"is_experimental": True, "is_calibrated": False},
            )
        )
        db.commit()

        r_one_default = client.post(
            f"/api/v1/sessions/{sess_b.id}/analyze/fusion",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        assert r_one_default.status_code == 200
        d_one_def = r_one_default.json()["data"]
        assert d_one_def["fusion_status"] == FusionStatus.INCONCLUSIVE_INSUFFICIENT_EVIDENCE.value
        assert d_one_def["is_multimodal_consensus"] is False

        # Exploratory 1-modality engine never claims multimodal consensus
        engine = MultimodalFusionEngine(FusionConfig(min_valid_modalities=1))
        res_exp = engine.fuse(
            {ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, "v1", "completed", "genuine", 0.1)}
        )
        assert res_exp.data_quality_status == "partial"
        assert res_exp.is_multimodal_consensus is False
        assert any("does NOT constitute multimodal consensus" in r for r in res_exp.reasons)

        # Step 16 never auto-approves/rejects uncalibrated evidence
        dec_engine = AuthenticationDecisionEngine()
        dec = dec_engine.evaluate(
            session_id=str(sess_a.id),
            modality_items={
                "video": EvidenceItem(
                    analysis_id="v1",
                    session_id=str(sess_a.id),
                    analysis_type="video",
                    status="completed",
                    predicted_class="genuine",
                    raw_score=0.05,
                    is_experimental=True,
                    is_calibrated=False,
                    is_production_approved=False,
                    created_at=datetime.now(timezone.utc),
                )
            },
        )
        assert dec.decision_status not in (DecisionStatus.APPROVED, DecisionStatus.REJECTED)

    def test_decision_snapshot_conflict_returns_safe_inconclusive_report(
        self, isolated_sec_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_sec_env["client"]  # type: ignore[assignment]
        db: Session = isolated_sec_env["db"]  # type: ignore[assignment]
        analyst_a: User = isolated_sec_env["analyst_a"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_sec_env["sess_a"]  # type: ignore[assignment]
        tok_a: str = isolated_sec_env["tok_a"]  # type: ignore[assignment]

        dec = AuthenticationDecision(
            session_id=sess_a.id,
            decision=DecisionOutcome.MANUAL_REVIEW,
            risk_score=None,
            reason_codes_json=["EXPERIMENTAL_EVIDENCE_ONLY"],
            policy_version="policy-v1.0.0",
        )
        db.add(dec)
        db.commit()
        db.refresh(dec)

        # Conflicting audit snapshot claiming APPROVED while DB row is MANUAL_REVIEW
        db.add(
            AuditLog(
                actor_user_id=analyst_a.id,
                event_type="AUTHENTICATION_DECISION_EVALUATED",
                resource_type="authentication_decision",
                resource_reference=str(dec.id),
                outcome="success",
                details_json={"decision_status": "APPROVED"},
            )
        )
        db.commit()

        before_dec_count = db.query(AuthenticationDecision).count()
        resp = client.get(
            f"/api/v1/sessions/{sess_a.id}/report",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert resp.status_code == 200
        body = resp.json()["data"]
        assert body["report_status"] == "INCONCLUSIVE_RECORD_CONFLICT"
        assert "DECISION_SNAPSHOT_CONFLICT" in body["reason_codes"]
        assert body["risk_score_100"] is None
        assert body["is_production_approved"] is False
        assert db.query(AuthenticationDecision).count() == before_dec_count

    def test_liveness_face_quality_handles_non_finite_and_bounded_frames(self) -> None:
        analyzer = FaceQualityAnalyzer()
        bad_frames = np.full((2, 32, 32, 3), np.nan, dtype=np.float32)
        rep = analyzer.analyze_frames(bad_frames)
        assert rep.quality_status == FaceQualityStatus.DECODE_FAILED
        assert rep.face_detected is False

        # Oversized frame batch is bounded to 64 frames
        many_frames = np.zeros((80, 16, 16, 3), dtype=np.float32)
        rep_many = analyzer.analyze_frames(many_frames)
        assert rep_many.frames_evaluated <= 64

    def test_synthetic_report_and_pagination_resource_bounds(
        self, isolated_sec_env: Dict[str, object]
    ) -> None:
        client: TestClient = isolated_sec_env["client"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_sec_env["sess_a"]  # type: ignore[assignment]
        tok_a: str = isolated_sec_env["tok_a"]  # type: ignore[assignment]

        assert (
            client.get(
                "/api/v1/decisions?limit=500",
                headers={"Authorization": f"Bearer {tok_a}"},
            ).status_code
            == 422
        )

        t0 = time.perf_counter()
        r = client.get(
            f"/api/v1/sessions/{sess_a.id}/report",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200
        assert elapsed_ms < 2000.0
