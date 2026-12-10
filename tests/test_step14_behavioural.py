"""Comprehensive automated test suite for Step 14: Behavioural Signal Analysis.

Uses synthetic session event fixtures only. Synthetic tests verify software
correctness, privacy minimization, and leakage/IDOR controls, NOT real-world
fraud detection accuracy.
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

from ai.behaviour.extractor import BehaviourFeatureExtractor
from ai.behaviour.schemas import (
    BehaviourConfig,
    BehaviourDataQualityStatus,
    BehaviourEvent,
    BehaviourSignalStatus,
)
from ai.behaviour.service import BehaviourSignalService
from backend.core.config import get_settings
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.schemas.behaviour import BehaviourAnalysisRequest
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.services.behaviour import BehaviourBackendService


@pytest.fixture
def isolated_behaviour_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, object], None, None]:
    db_path = tmp_path / "test_step14.db"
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
            email="behav_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        user_b = User(
            email="behav_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add_all([user_a, user_b])
        db.commit()
        db.refresh(user_a)
        db.refresh(user_b)

        t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
        sess_a = VerificationSession(
            user_id=user_a.id,
            session_reference="KYC-BEH-001",
            verification_type=VerificationType.MULTIMODAL_AUTH,
            created_at=t0,
        )
        db.add(sess_a)
        db.commit()
        db.refresh(sess_a)

        # Add spaced normal media upload events
        asset1 = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.VIDEO,
            storage_key=f"sessions/{sess_a.id}/v1.mp4",
            original_filename="v1.mp4",
            mime_type="video/mp4",
            file_size_bytes=1024,
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.READY,
            created_at=t0 + timedelta(seconds=5),
        )
        asset2 = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.AUDIO,
            storage_key=f"sessions/{sess_a.id}/a1.wav",
            original_filename="a1.wav",
            mime_type="audio/wav",
            file_size_bytes=512,
            sha256_checksum="b" * 64,
            processing_status=MediaProcessingStatus.READY,
            created_at=t0 + timedelta(seconds=12),
        )
        db.add_all([asset1, asset2])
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
# 1. Feature Extraction & Scoring Unit Tests
# ==============================================================================
class TestBehaviourFeatureExtractionAndScoring:
    def test_valid_normal_session_events(self):
        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        events = [
            BehaviourEvent("session_lifecycle", "success", t0),
            BehaviourEvent("media_upload", "success", t0 + timedelta(seconds=5)),
            BehaviourEvent("media_upload", "success", t0 + timedelta(seconds=11)),
            BehaviourEvent("analysis", "success", t0 + timedelta(seconds=16)),
        ]
        svc = BehaviourSignalService()
        res = svc.analyze_events(events, is_synthetic_input=True)

        assert res.signal_status == BehaviourSignalStatus.NORMAL
        assert res.data_quality_status == BehaviourDataQualityStatus.OK
        assert res.behaviour_score is not None and res.behaviour_score <= 0.35
        assert res.events_analyzed == 4
        assert res.is_experimental is True
        assert res.is_calibrated is False
        assert res.is_production_approved is False
        assert len(res.feature_explanations) == 4

    def test_anomalous_burst_and_failures(self):
        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        # 6 failed events within 0.5 seconds -> burst + high failure ratio + ultra-short duration
        events = [
            BehaviourEvent("media_upload", "failure", t0 + timedelta(milliseconds=i * 80))
            for i in range(6)
        ]
        svc = BehaviourSignalService()
        res = svc.analyze_events(events, is_synthetic_input=True)

        assert res.signal_status == BehaviourSignalStatus.ANOMALOUS
        assert res.behaviour_score is not None and res.behaviour_score >= 0.60
        assert res.features_summary["max_burst_events"] == 6
        assert res.features_summary["failure_ratio"] == 1.0

    def test_insufficient_and_malformed_events_return_inconclusive(self):
        svc = BehaviourSignalService(BehaviourConfig(min_events_required=2))

        res_empty = svc.analyze_events([])
        assert res_empty.signal_status == BehaviourSignalStatus.INCONCLUSIVE
        assert res_empty.behaviour_score is None
        assert res_empty.data_quality_status == BehaviourDataQualityStatus.INSUFFICIENT_DATA

        res_single = svc.analyze_events([BehaviourEvent("session_lifecycle", "success", datetime.now(timezone.utc))])
        assert res_single.signal_status == BehaviourSignalStatus.INCONCLUSIVE
        assert res_single.behaviour_score is None

        res_malformed = svc.analyze_events([BehaviourEvent("session_lifecycle", "success", None)])  # type: ignore[arg-type]
        assert res_malformed.signal_status == BehaviourSignalStatus.INCONCLUSIVE
        assert res_malformed.data_quality_status == BehaviourDataQualityStatus.MALFORMED_EVENTS

    def test_out_of_order_determinism_and_event_cap(self):
        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        ordered = [
            BehaviourEvent("session_lifecycle", "success", t0),
            BehaviourEvent("media_upload", "success", t0 + timedelta(seconds=4)),
            BehaviourEvent("analysis", "success", t0 + timedelta(seconds=9)),
        ]
        shuffled = [ordered[2], ordered[0], ordered[1]]

        svc = BehaviourSignalService()
        r1 = svc.analyze_events(ordered)
        r2 = svc.analyze_events(shuffled)
        assert r1.features_summary == r2.features_summary
        assert r1.behaviour_score == r2.behaviour_score

        # Event cap enforcement
        capped_ext = BehaviourFeatureExtractor(BehaviourConfig(max_events=5))
        many_events = [BehaviourEvent("analysis", "success", t0 + timedelta(seconds=i)) for i in range(20)]
        feats, _ = capped_ext.extract(many_events)
        assert feats.events_analyzed == 5


# ==============================================================================
# 2. Backend API, Ownership, Privacy & Rollback Tests
# ==============================================================================
class TestBehaviourAPIAndSecurity:
    def test_capabilities_endpoint(self, isolated_behaviour_env: Dict[str, object]):
        client: TestClient = isolated_behaviour_env["client"]  # type: ignore[assignment]
        res = client.get("/api/v1/media/capabilities/behaviour")
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["available"] is True
        assert d["is_calibrated"] is False
        assert d["is_production_approved"] is False

    def test_analyze_session_persistence_idor_and_privacy(self, isolated_behaviour_env: Dict[str, object]):
        client: TestClient = isolated_behaviour_env["client"]  # type: ignore[assignment]
        db: Session = isolated_behaviour_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_behaviour_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_behaviour_env["headers_a"]  # type: ignore[assignment]
        headers_b: Dict[str, str] = isolated_behaviour_env["headers_b"]  # type: ignore[assignment]

        # Unauthenticated
        assert client.post(f"/api/v1/sessions/{sess_a.id}/analyze/behaviour").status_code == 401

        # IDOR blocked for user B
        assert client.post(f"/api/v1/sessions/{sess_a.id}/analyze/behaviour", headers=headers_b).status_code == 403

        # Missing session -> 404
        assert client.post(f"/api/v1/sessions/{uuid.uuid4()}/analyze/behaviour", headers=headers_a).status_code == 404

        # Client tries to inject forged behaviour_score or sensitive keystrokes -> ignored by server!
        res = client.post(
            f"/api/v1/sessions/{sess_a.id}/analyze/behaviour",
            json={
                "behaviour_score": 0.99,
                "signal_status": "ANOMALOUS",
                "password": "SuperSecretPassword123!",
                "otp": "998877",
            },
            headers=headers_a,
        )
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["signal_status"] == "NORMAL"
        assert d["behaviour_score"] == 0.0
        assert d["is_experimental"] is True
        assert d["is_calibrated"] is False
        assert d["is_production_approved"] is False
        assert "not a fraud probability" in d["disclaimer"]

        # Verify sensitive fields are NOT persisted anywhere in details_json
        bid = uuid.UUID(d["behaviour_analysis_id"])
        row = db.execute(select(AnalysisResult).where(AnalysisResult.id == bid)).scalar_one()
        assert row.analysis_type == AnalysisType.BEHAVIOUR
        assert row.status == AnalysisStatus.COMPLETED
        assert row.fake_probability is None
        serialized_details = str(row.details_json)
        assert "SuperSecretPassword123!" not in serialized_details
        assert "998877" not in serialized_details

        # Retrieval & IDOR check
        assert client.get(f"/api/v1/behaviour-analyses/{bid}", headers=headers_b).status_code == 403
        assert client.get(f"/api/v1/behaviour-analyses/{bid}", headers=headers_a).status_code == 200
        res_list = client.get(f"/api/v1/sessions/{sess_a.id}/behaviour-analyses", headers=headers_a)
        assert res_list.status_code == 200
        assert len(res_list.json()["data"]) == 1

    def test_database_rollback_on_commit_failure(self, isolated_behaviour_env: Dict[str, object], monkeypatch: pytest.MonkeyPatch):
        db: Session = isolated_behaviour_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_behaviour_env["sess_a"]  # type: ignore[assignment]
        user_a: User = isolated_behaviour_env["user_a"]  # type: ignore[assignment]

        rollback_called = {"flag": False}
        orig_rollback = db.rollback

        def spy_rollback():
            rollback_called["flag"] = True
            return orig_rollback()

        def failing_commit():
            raise RuntimeError("Simulated DB failure")

        monkeypatch.setattr(db, "rollback", spy_rollback)
        monkeypatch.setattr(db, "commit", failing_commit)

        svc = BehaviourBackendService()
        with pytest.raises(RuntimeError, match="Simulated DB failure"):
            svc.analyze_session(db=db, session_id=sess_a.id, current_user=user_a)
        assert rollback_called["flag"] is True
