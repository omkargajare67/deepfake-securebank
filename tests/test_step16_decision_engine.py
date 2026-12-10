"""Comprehensive automated test suite for Step 16: Authentication Decision Engine.

Uses synthetic fixtures only. Synthetic tests verify policy abstention, evidence
validation, security controls, and persistence—NOT real-world authentication accuracy.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ai.decision.engine import AuthenticationDecisionEngine
from ai.decision.schemas import (
    DecisionPolicyConfig,
    DecisionStatus,
    EvidenceItem,
    EvidenceQuality,
    SafeNextAction,
)
from backend.core.config import get_settings
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.authentication_decision import (
    AuthenticationDecision,
    DecisionOutcome,
)
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.services.decision import DecisionBackendService


@pytest.fixture
def isolated_decision_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, object], None, None]:
    db_path = tmp_path / "test_step16.db"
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
        user_a = User(
            email="dec_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        user_b = User(
            email="dec_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add_all([user_a, user_b])
        db.commit()
        db.refresh(user_a)
        db.refresh(user_b)

        now_utc = datetime.now(timezone.utc)
        sess_a = VerificationSession(
            user_id=user_a.id,
            session_reference="KYC-DEC-001",
            verification_type=VerificationType.MULTIMODAL_AUTH,
            created_at=now_utc,
        )
        db.add(sess_a)
        db.commit()
        db.refresh(sess_a)

        # Populate experimental synthetic modality & fusion records
        r_vid = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.VIDEO,
            predicted_class="genuine",
            fake_probability=0.10,
            status=AnalysisStatus.COMPLETED,
            details_json={"is_synthetic_model": True, "is_experimental": True, "is_calibrated": False},
            created_at=now_utc,
        )
        r_fus = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.MULTIMODAL,
            predicted_class="low_risk_signal",
            fake_probability=None,
            risk_score=10.0,
            status=AnalysisStatus.COMPLETED,
            details_json={
                "aggregate_risk_indicator": 0.10,
                "data_quality_status": "partial",
                "coverage_ratio": 0.25,
                "valid_modalities_count": 1,
                "is_synthetic": True,
                "is_experimental": True,
                "is_calibrated": False,
                "is_production_approved": False,
            },
            created_at=now_utc,
        )
        db.add_all([r_vid, r_fus])
        db.commit()

        tok_a, _, _ = create_access_token(subject=str(user_a.id), custom_claims={"role": user_a.role.value})
        tok_b, _, _ = create_access_token(subject=str(user_b.id), custom_claims={"role": user_b.role.value})

        yield {
            "client": client,
            "db": db,
            "user_a": user_a,
            "user_b": user_b,
            "sess_a": sess_a,
            "headers_a": {"Authorization": f"Bearer {tok_a}"},
            "headers_b": {"Authorization": f"Bearer {tok_b}"},
        }
    finally:
        db.close()
        engine.dispose()
        get_settings.cache_clear()


# ==============================================================================
# 1. Decision Policy & Evidence Validation Unit Tests
# ==============================================================================
class TestAuthenticationDecisionCore:
    def test_config_validation(self):
        with pytest.raises(ValueError, match="min_valid_modalities"):
            DecisionPolicyConfig(min_valid_modalities=0).validate()
        with pytest.raises(ValueError, match="max_evidence_age_seconds"):
            DecisionPolicyConfig(max_evidence_age_seconds=-5).validate()
        with pytest.raises(ValueError, match="Thresholds"):
            DecisionPolicyConfig(approve_risk_threshold=0.80, reject_risk_threshold=0.20).validate()

    def test_no_evidence_abstains_safely(self):
        engine = AuthenticationDecisionEngine()
        res = engine.evaluate(
            session_id="sess-empty",
            modality_items={},
            fusion_item=None,
        )
        assert res.decision_status == DecisionStatus.ABSTAIN
        assert res.safe_next_action == SafeNextAction.MANUAL_HUMAN_REVIEW
        assert res.evidence_quality == EvidenceQuality.NONE
        assert res.risk_score_100 is None
        assert "NO_SESSION_EVIDENCE" in res.reason_codes

    def test_experimental_synthetic_uncalibrated_never_auto_approves_or_rejects(self):
        now = datetime.now(timezone.utc)
        engine = AuthenticationDecisionEngine(DecisionPolicyConfig(prefer_review_on_elevated_experimental=False))

        # Low risk synthetic/experimental/uncalibrated evidence -> still ABSTAIN
        mod_items = {
            "video": EvidenceItem("v1", "s1", "video", "completed", "genuine", 0.05, is_synthetic=True, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now),
            "audio": EvidenceItem("a1", "s1", "audio", "completed", "genuine", 0.05, is_synthetic=True, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now),
        }
        fusion = EvidenceItem(
            "f1", "s1", "multimodal", "completed", "low_risk_signal", 0.05,
            is_synthetic=True, is_experimental=True, is_calibrated=False, is_production_approved=False,
            data_quality_status="partial", coverage_ratio=0.50, valid_modalities_count=2, created_at=now,
        )
        res = engine.evaluate("s1", mod_items, fusion, reference_time=now)
        assert res.decision_status == DecisionStatus.ABSTAIN
        assert res.risk_score_100 is None
        assert res.is_calibrated is False
        assert res.is_production_approved is False

    def test_elevated_experimental_escalates_to_review_required_not_rejected(self):
        now = datetime.now(timezone.utc)
        engine = AuthenticationDecisionEngine(DecisionPolicyConfig(prefer_review_on_elevated_experimental=True))
        mod_items = {
            "video": EvidenceItem("v1", "s1", "video", "completed", "manipulated", 0.95, is_synthetic=True, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now),
        }
        res = engine.evaluate("s1", mod_items, None, reference_time=now)
        assert res.decision_status == DecisionStatus.REVIEW_REQUIRED
        assert res.safe_next_action == SafeNextAction.MANUAL_HUMAN_REVIEW
        assert res.risk_score_100 is None

    def test_step_up_required_when_step_up_available(self):
        engine = AuthenticationDecisionEngine(DecisionPolicyConfig(step_up_available=True))
        res = engine.evaluate("s1", {}, None)
        assert res.decision_status == DecisionStatus.STEP_UP_REQUIRED
        assert res.safe_next_action == SafeNextAction.INDEPENDENT_STEP_UP_VERIFICATION

    def test_stale_failed_inconclusive_and_malformed_evidence_excluded(self):
        now = datetime.now(timezone.utc)
        engine = AuthenticationDecisionEngine(DecisionPolicyConfig(max_evidence_age_seconds=300))
        mod_items = {
            "video": EvidenceItem("v1", "s1", "video", "completed", "genuine", 0.1, is_synthetic=False, is_experimental=False, is_calibrated=True, is_production_approved=True, created_at=now - timedelta(seconds=600)),
            "audio": EvidenceItem("a1", "s1", "audio", "failed", None, None, created_at=now),
            "liveness": EvidenceItem("l1", "s1", "liveness", "completed", "INCONCLUSIVE", None, created_at=now),
            "behaviour": EvidenceItem("b1", "s1", "behaviour", "completed", "NORMAL", float("nan"), created_at=now),
        }
        res = engine.evaluate("s1", mod_items, None, reference_time=now)
        assert res.decision_status == DecisionStatus.ABSTAIN
        assert res.modality_availability["video"] == "stale"
        assert res.modality_availability["audio"] == "failed"
        assert res.modality_availability["liveness"] == "inconclusive"
        assert res.modality_availability["behaviour"] == "invalid"

    def test_partial_single_modality_fusion_rejected_even_if_calibrated(self):
        now = datetime.now(timezone.utc)
        engine = AuthenticationDecisionEngine(DecisionPolicyConfig(min_valid_modalities=2, min_coverage_ratio=0.50))
        mod_items = {
            "video": EvidenceItem("v1", "s1", "video", "completed", "genuine", 0.05, is_synthetic=False, is_experimental=False, is_calibrated=True, is_production_approved=True, created_at=now),
        }
        partial_fusion = EvidenceItem(
            "f1", "s1", "multimodal", "completed", "low_risk_signal", 0.05,
            is_synthetic=False, is_experimental=False, is_calibrated=True, is_production_approved=True,
            data_quality_status="partial", coverage_ratio=0.25, valid_modalities_count=1, created_at=now,
        )
        res = engine.evaluate("s1", mod_items, partial_fusion, reference_time=now)
        assert res.decision_status == DecisionStatus.ABSTAIN
        assert res.modality_availability["multimodal"] == "excluded_partial"

    def test_deterministic_evaluation(self):
        now = datetime.now(timezone.utc)
        engine = AuthenticationDecisionEngine()
        r1 = engine.evaluate("s1", {}, None, reference_time=now)
        r2 = engine.evaluate("s1", {}, None, reference_time=now)
        assert r1.to_dict() == r2.to_dict()


# ==============================================================================
# 2. Backend API, IDOR, Forged Input Rejection & Persistence Tests
# ==============================================================================
class TestAuthenticationDecisionAPI:
    def test_capabilities_endpoint(self, isolated_decision_env: Dict[str, object]):
        client: TestClient = isolated_decision_env["client"]  # type: ignore[assignment]
        res = client.get("/api/v1/media/capabilities/decision")
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["available"] is True
        assert d["automated_approval_enabled"] is False
        assert d["automated_rejection_enabled"] is False
        assert d["is_production_approved"] is False

    def test_decision_api_persistence_idor_forged_inputs_and_pagination(self, isolated_decision_env: Dict[str, object]):
        client: TestClient = isolated_decision_env["client"]  # type: ignore[assignment]
        db: Session = isolated_decision_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_decision_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_decision_env["headers_a"]  # type: ignore[assignment]
        headers_b: Dict[str, str] = isolated_decision_env["headers_b"]  # type: ignore[assignment]

        # Unauthenticated -> 401
        assert client.post(f"/api/v1/sessions/{sess_a.id}/decision").status_code == 401

        # IDOR -> 403 + AuditLog with resource_reference == str(sess_a.id)
        assert client.post(f"/api/v1/sessions/{sess_a.id}/decision", headers=headers_b).status_code == 403
        unauth_audit = db.execute(
            select(AuditLog).where(
                AuditLog.event_type == "unauthorized_decision_access_attempt",
                AuditLog.resource_reference == str(sess_a.id),
            )
        ).scalar_one_or_none()
        assert unauth_audit is not None

        # Missing session -> 404
        assert client.post(f"/api/v1/sessions/{uuid.uuid4()}/decision", headers=headers_a).status_code == 404

        # Forged client decision_status & scores are ignored
        res = client.post(
            f"/api/v1/sessions/{sess_a.id}/decision",
            json={
                "decision_status": "APPROVED",
                "risk_score_100": 0.0,
                "is_calibrated": True,
                "is_production_approved": True,
            },
            headers=headers_a,
        )
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["decision_status"] == "ABSTAIN"
        assert d["persisted_outcome"] == DecisionOutcome.MANUAL_REVIEW.value
        assert d["risk_score_100"] is None
        assert d["is_calibrated"] is False
        assert d["is_production_approved"] is False

        did = uuid.UUID(d["decision_id"])
        row = db.execute(select(AuthenticationDecision).where(AuthenticationDecision.id == did)).scalar_one()
        assert row.decision == DecisionOutcome.MANUAL_REVIEW
        assert row.risk_score is None

        # Retrieval & pagination + IDOR
        assert client.get(f"/api/v1/decisions/{did}", headers=headers_b).status_code == 403
        assert client.get(f"/api/v1/decisions/{did}", headers=headers_a).status_code == 200
        res_list = client.get(f"/api/v1/sessions/{sess_a.id}/decisions?skip=0&limit=10", headers=headers_a)
        assert res_list.status_code == 200
        assert len(res_list.json()["data"]) == 1

    def test_database_rollback_on_commit_failure(self, isolated_decision_env: Dict[str, object], monkeypatch: pytest.MonkeyPatch):
        db: Session = isolated_decision_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_decision_env["sess_a"]  # type: ignore[assignment]
        user_a: User = isolated_decision_env["user_a"]  # type: ignore[assignment]

        rollback_called = {"flag": False}
        orig_rollback = db.rollback

        def spy_rollback():
            rollback_called["flag"] = True
            return orig_rollback()

        def failing_commit():
            raise RuntimeError("Simulated DB commit failure")

        monkeypatch.setattr(db, "rollback", spy_rollback)
        monkeypatch.setattr(db, "commit", failing_commit)

        svc = DecisionBackendService()
        with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
            svc.evaluate_session(db=db, session_id=sess_a.id, current_user=user_a)
        assert rollback_called["flag"] is True
