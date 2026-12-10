"""Comprehensive automated test suite for Step 15: Multimodal Intelligence and Risk Engine.

Uses synthetic modality records only. Synthetic tests verify software correctness,
normalization, abstention, explainability, and security controls—NOT real-world accuracy.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.schemas import (
    FusionConfig,
    FusionSignalBand,
    FusionStatus,
    ModalityAvailability,
    ModalityInput,
    ModalityName,
)
from backend.core.config import get_settings
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.services.fusion import FusionBackendService


@pytest.fixture
def isolated_fusion_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, object], None, None]:
    db_path = tmp_path / "test_step15.db"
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
            email="fusion_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        user_b = User(
            email="fusion_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add_all([user_a, user_b])
        db.commit()
        db.refresh(user_a)
        db.refresh(user_b)

        t0 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
        sess_a = VerificationSession(
            user_id=user_a.id,
            session_reference="KYC-FUS-001",
            verification_type=VerificationType.MULTIMODAL_AUTH,
            created_at=t0,
        )
        db.add(sess_a)
        db.commit()
        db.refresh(sess_a)

        # Populate all 4 synthetic modality results for sess_a
        r_vid = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.VIDEO,
            predicted_class="genuine",
            fake_probability=0.10,
            status=AnalysisStatus.COMPLETED,
            details_json={"is_synthetic_model": True, "is_calibrated": False},
            created_at=t0 + timedelta(seconds=1),
        )
        r_aud = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.AUDIO,
            predicted_class="genuine",
            fake_probability=0.20,
            status=AnalysisStatus.COMPLETED,
            details_json={"is_synthetic": True, "is_experimental": True, "is_calibrated": False},
            created_at=t0 + timedelta(seconds=2),
        )
        r_liv = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.LIVENESS,
            predicted_class="LIVE",
            fake_probability=None,
            status=AnalysisStatus.COMPLETED,
            details_json={
                "liveness_status": "LIVE",
                "liveness_score": 0.90,  # risk = 1 - 0.90 = 0.10
                "is_synthetic": True,
                "is_experimental": True,
                "is_calibrated": False,
            },
            created_at=t0 + timedelta(seconds=3),
        )
        r_beh = AnalysisResult(
            session_id=sess_a.id,
            analysis_type=AnalysisType.BEHAVIOUR,
            predicted_class="NORMAL",
            fake_probability=None,
            status=AnalysisStatus.COMPLETED,
            details_json={
                "signal_status": "NORMAL",
                "behaviour_score": 0.05,
                "is_synthetic": True,
                "is_experimental": True,
                "is_calibrated": False,
            },
            created_at=t0 + timedelta(seconds=4),
        )
        db.add_all([r_vid, r_aud, r_liv, r_beh])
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
# 1. Fusion Engine Core Logic & Edge-Case Tests
# ==============================================================================
class TestMultimodalFusionCore:
    def test_config_validation_rejects_invalid_weights_and_bounds(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            FusionConfig(weights={"video": 0.5, "audio": 0.5, "liveness": 0.5, "behaviour": 0.0}).validate()
        with pytest.raises(ValueError, match="in \\[0.0, 1.0\\]"):
            FusionConfig(weights={"video": -0.1, "audio": 0.5, "liveness": 0.4, "behaviour": 0.2}).validate()
        with pytest.raises(ValueError, match="min_valid_modalities"):
            FusionConfig(min_valid_modalities=0).validate()

    def test_all_four_modalities_available_and_deterministic(self):
        engine = MultimodalFusionEngine()
        inputs = {
            ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, "v1", "completed", "genuine", 0.10, is_synthetic=True),
            ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, "a1", "completed", "genuine", 0.20, is_synthetic=True),
            ModalityName.LIVENESS: ModalityInput(ModalityName.LIVENESS, True, "l1", "completed", "LIVE", 0.90, is_synthetic=True),
            ModalityName.BEHAVIOUR: ModalityInput(ModalityName.BEHAVIOUR, True, "b1", "completed", "NORMAL", 0.00, is_synthetic=True),
        }
        res1 = engine.fuse(inputs)
        res2 = engine.fuse(inputs)

        # Expected: 0.35*0.10 + 0.35*0.20 + 0.20*(1-0.90) + 0.10*0.0 = 0.035 + 0.070 + 0.020 + 0 = 0.125
        assert res1.fusion_status == FusionStatus.ASSESSMENT_AVAILABLE
        assert res1.signal_band == FusionSignalBand.LOW
        assert res1.aggregate_risk_indicator == pytest.approx(0.125, abs=1e-5)
        assert res1.data_quality_status == "complete"
        assert res1.valid_modalities_count == 4
        assert res1.is_calibrated is False
        assert res1.is_experimental is True
        assert res1.is_production_approved is False
        assert res1.aggregate_risk_indicator == res2.aggregate_risk_indicator
        assert all(c.contributed is True for c in res1.modality_breakdown)

    def test_missing_modalities_never_treated_as_fraud_and_renormalized(self):
        engine = MultimodalFusionEngine()
        # Only Video (0.10) available; Audio/Liveness/Behaviour missing
        inputs = {
            ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, "v1", "completed", "genuine", 0.10),
        }
        res = engine.fuse(inputs)
        assert res.fusion_status == FusionStatus.ASSESSMENT_AVAILABLE
        assert res.aggregate_risk_indicator == pytest.approx(0.10, abs=1e-5)
        assert res.data_quality_status == "partial"
        assert res.valid_modalities_count == 1
        excluded = [c for c in res.modality_breakdown if not c.contributed]
        assert len(excluded) == 3
        assert all(c.availability == ModalityAvailability.MISSING.value for c in excluded)

    def test_failed_and_inconclusive_modalities_excluded_with_reasons(self):
        engine = MultimodalFusionEngine()
        inputs = {
            ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, "v1", "completed", "manipulated", 0.80),
            ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, "a1", "failed", None, None),
            ModalityName.LIVENESS: ModalityInput(ModalityName.LIVENESS, True, "l1", "completed", "INCONCLUSIVE", None),
            ModalityName.BEHAVIOUR: ModalityInput(ModalityName.BEHAVIOUR, True, "b1", "completed", "NORMAL", 0.10),
        }
        res = engine.fuse(inputs)
        assert res.fusion_status == FusionStatus.ASSESSMENT_AVAILABLE
        assert res.valid_modalities_count == 2
        by_mod = {c.modality: c for c in res.modality_breakdown}
        assert by_mod["audio"].availability == "failed"
        assert by_mod["audio"].contributed is False
        assert "failed" in by_mod["audio"].exclusion_reason.lower()
        assert by_mod["liveness"].availability == "inconclusive"
        assert by_mod["liveness"].contributed is False

    def test_malformed_and_invalid_scores_rejected_or_inconclusive(self):
        engine = MultimodalFusionEngine()
        inputs = {
            ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, "v1", "completed", "genuine", float("nan")),
            ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, "a1", "completed", "spoof", 1.5),
            ModalityName.LIVENESS: ModalityInput(ModalityName.LIVENESS, True, "l1", "completed", "LIVE", -0.2),
        }
        res = engine.fuse(inputs)
        assert res.fusion_status == FusionStatus.INCONCLUSIVE_UNRELIABLE_INPUTS
        assert res.signal_band == FusionSignalBand.INCONCLUSIVE
        assert res.aggregate_risk_indicator is None
        assert res.data_quality_status == "unreliable"

    def test_insufficient_evidence_abstention_when_only_low_weight_behaviour_present(self):
        engine = MultimodalFusionEngine(FusionConfig(min_active_weight=0.20))
        inputs = {
            ModalityName.BEHAVIOUR: ModalityInput(ModalityName.BEHAVIOUR, True, "b1", "completed", "ANOMALOUS", 0.90),
        }
        res = engine.fuse(inputs)
        assert res.fusion_status == FusionStatus.INCONCLUSIVE_INSUFFICIENT_EVIDENCE
        assert res.aggregate_risk_indicator is None
        assert res.signal_band == FusionSignalBand.INCONCLUSIVE


# ==============================================================================
# 2. Backend API, IDOR, Forged Input Rejection & Persistence Tests
# ==============================================================================
class TestMultimodalFusionAPI:
    def test_capabilities_endpoint(self, isolated_fusion_env: Dict[str, object]):
        client: TestClient = isolated_fusion_env["client"]  # type: ignore[assignment]
        res = client.get("/api/v1/media/capabilities/fusion")
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["available"] is True
        assert d["is_calibrated"] is False
        assert d["is_production_approved"] is False
        assert set(d["supported_modalities"]) == {"video", "audio", "liveness", "behaviour"}

    def test_fusion_api_persistence_idor_forged_scores_and_pagination(self, isolated_fusion_env: Dict[str, object]):
        client: TestClient = isolated_fusion_env["client"]  # type: ignore[assignment]
        db: Session = isolated_fusion_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_fusion_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_fusion_env["headers_a"]  # type: ignore[assignment]
        headers_b: Dict[str, str] = isolated_fusion_env["headers_b"]  # type: ignore[assignment]

        # Unauthenticated -> 401
        assert client.post(f"/api/v1/sessions/{sess_a.id}/analyze/fusion").status_code == 401

        # IDOR -> 403
        assert client.post(f"/api/v1/sessions/{sess_a.id}/analyze/fusion", headers=headers_b).status_code == 403

        # Missing session -> 404
        assert client.post(f"/api/v1/sessions/{uuid.uuid4()}/analyze/fusion", headers=headers_a).status_code == 404

        # Forged client scores must be ignored; server computes from DB records (0.1300)
        res = client.post(
            f"/api/v1/sessions/{sess_a.id}/analyze/fusion",
            json={
                "aggregate_risk_indicator": 0.99,
                "video_score": 1.0,
                "audio_score": 1.0,
                "is_production_approved": True,
            },
            headers=headers_a,
        )
        assert res.status_code == 200
        d = res.json()["data"]
        # 0.35*0.10 + 0.35*0.20 + 0.20*(1-0.90) + 0.10*0.05 = 0.035 + 0.070 + 0.020 + 0.005 = 0.13
        assert d["aggregate_risk_indicator"] == pytest.approx(0.13, abs=1e-5)
        assert d["fusion_status"] == "experimental_assessment_available"
        assert d["signal_band"] == "low_risk_signal"
        assert d["is_synthetic"] is True
        assert d["is_experimental"] is True
        assert d["is_calibrated"] is False
        assert d["is_production_approved"] is False
        assert "NOT a calibrated real-world fraud probability" in d["disclaimer"]

        fid = uuid.UUID(d["fusion_analysis_id"])
        row = db.execute(select(AnalysisResult).where(AnalysisResult.id == fid)).scalar_one()
        assert row.analysis_type == AnalysisType.MULTIMODAL
        assert row.fake_probability is None  # Never store uncalibrated indicator as probability

        # Prior 4 modality records remain untouched (total = 5)
        all_rows = db.execute(
            select(AnalysisResult).where(AnalysisResult.session_id == sess_a.id)
        ).scalars().all()
        assert len(all_rows) == 5

        # Audit log recorded
        audit_row = db.execute(
            select(AuditLog).where(AuditLog.event_type == "MULTIMODAL_FUSION_COMPUTED")
        ).scalar_one_or_none()
        assert audit_row is not None

        # Retrieval & pagination + IDOR check
        assert client.get(f"/api/v1/fusion-analyses/{fid}", headers=headers_b).status_code == 403
        assert client.get(f"/api/v1/fusion-analyses/{fid}", headers=headers_a).status_code == 200
        res_list = client.get(f"/api/v1/sessions/{sess_a.id}/fusion-analyses?skip=0&limit=10", headers=headers_a)
        assert res_list.status_code == 200
        assert len(res_list.json()["data"]) == 1

    def test_database_rollback_on_commit_failure(self, isolated_fusion_env: Dict[str, object], monkeypatch: pytest.MonkeyPatch):
        db: Session = isolated_fusion_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_fusion_env["sess_a"]  # type: ignore[assignment]
        user_a: User = isolated_fusion_env["user_a"]  # type: ignore[assignment]

        rollback_called = {"flag": False}
        orig_rollback = db.rollback

        def spy_rollback():
            rollback_called["flag"] = True
            return orig_rollback()

        def failing_commit():
            raise RuntimeError("Simulated DB commit failure")

        monkeypatch.setattr(db, "rollback", spy_rollback)
        monkeypatch.setattr(db, "commit", failing_commit)

        svc = FusionBackendService()
        with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
            svc.analyze_session(db=db, session_id=sess_a.id, current_user=user_a)
        assert rollback_called["flag"] is True
