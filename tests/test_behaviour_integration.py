"""Comprehensive integration tests for Behavioural Signal Collection, Extraction, Fusion, Decision, and Reports.

Uses synthetic event streams and temporary SQLite fixtures only.
Synthetic tests verify software correctness, privacy boundaries, and policy behavior,
NOT real-world fraud-detection accuracy.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ai.behaviour.extractor import BehaviourFeatureExtractor
from ai.behaviour.schemas import BehaviourConfig, BehaviourDataQualityStatus, BehaviourEvent, BehaviourSignalStatus
from ai.behaviour.service import BehaviourSignalService
from ai.decision.engine import AuthenticationDecisionEngine
from ai.decision.schemas import DecisionPolicyConfig, DecisionStatus, EvidenceItem
from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.schemas import ModalityAvailability, ModalityInput, ModalityName
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.password import hash_password
from backend.services.fusion import FusionBackendService
from backend.services.reports import ReportsAndHistoryService


# ------------------------------------------------------------------------------
# 1. Feature Extraction & Risk Assessment Unit Tests
# ------------------------------------------------------------------------------
def test_feature_extraction_normal_rapid_repeated_focus_and_insufficient() -> None:
    base = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    extractor = BehaviourFeatureExtractor(BehaviourConfig())

    # Out-of-order + duplicate + normal timing
    normal_events = [
        BehaviourEvent("navigation", "success", base + timedelta(seconds=10), event_action="step_navigate"),
        BehaviourEvent("session_lifecycle", "success", base, event_action="created"),
        BehaviourEvent("media_upload", "success", base + timedelta(seconds=4), event_action="upload"),
        BehaviourEvent("media_upload", "success", base + timedelta(seconds=4), event_action="upload"),  # duplicate
        BehaviourEvent("focus_visibility", "interrupted", base + timedelta(seconds=7), event_action="tab_hidden", duration_ms=1500.0),
    ]
    feats, q = extractor.extract(normal_events)
    assert q == BehaviourDataQualityStatus.OK
    assert feats.events_analyzed == 4  # duplicate deduplicated
    assert feats.focus_change_count == 1
    assert feats.total_inactive_seconds == 1.5
    assert feats.evidence_coverage > 0.0

    # Insufficient activity (< min_events_required)
    insuff_feats, insuff_q = extractor.extract([BehaviourEvent("session_lifecycle", "success", base)])
    assert insuff_q == BehaviourDataQualityStatus.INSUFFICIENT_DATA
    assert insuff_feats.events_analyzed == 1

    # Rapid interactions, repeated actions, upload & verification retries
    rapid_events = [
        BehaviourEvent("media_upload", "failure", base + timedelta(milliseconds=100 * i), event_action="upload_retry")
        for i in range(6)
    ] + [
        BehaviourEvent("analysis", "failure", base + timedelta(milliseconds=700 + 50 * i), event_action="analysis_retry")
        for i in range(6)
    ]
    r_feats, r_q = extractor.extract(rapid_events)
    assert r_q == BehaviourDataQualityStatus.OK
    assert r_feats.rapid_action_count >= 5
    assert r_feats.repeated_action_count >= 5
    assert r_feats.upload_retry_count >= 4
    assert r_feats.verification_retry_count >= 5


def test_behaviour_assessment_levels_normal_elevated_high_inconclusive() -> None:
    base = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    svc = BehaviourSignalService()

    # Normal pacing
    res_norm = svc.analyze_events([
        BehaviourEvent("session_lifecycle", "success", base),
        BehaviourEvent("media_upload", "success", base + timedelta(seconds=5)),
        BehaviourEvent("analysis", "success", base + timedelta(seconds=12)),
    ])
    assert res_norm.signal_status == BehaviourSignalStatus.NORMAL
    assert res_norm.risk_level in ("NORMAL", "LOW_RISK")

    # High risk (burst + high failures)
    res_high = svc.analyze_events([
        BehaviourEvent("media_upload", "failure", base + timedelta(milliseconds=50 * i), event_action="upload_retry")
        for i in range(8)
    ])
    assert res_high.signal_status == BehaviourSignalStatus.ANOMALOUS
    assert res_high.risk_level == "HIGH_RISK"
    assert len(res_high.risk_indicators) > 0

    # Elevated risk (moderate failure ratio without extreme burst -> INCONCLUSIVE/ELEVATED_RISK band)
    res_elev = svc.analyze_events([
        BehaviourEvent("session_lifecycle", "success", base),
        BehaviourEvent("media_upload", "failure", base + timedelta(seconds=4)),
        BehaviourEvent("media_upload", "failure", base + timedelta(seconds=8)),
        BehaviourEvent("analysis", "success", base + timedelta(seconds=12)),
    ])
    assert res_elev.risk_level in ("ELEVATED_RISK", "HIGH_RISK", "LOW_RISK")

    # Inconclusive (insufficient events)
    res_inc = svc.analyze_events([])
    assert res_inc.signal_status == BehaviourSignalStatus.INCONCLUSIVE
    assert res_inc.risk_level == "INCONCLUSIVE"
    assert res_inc.behaviour_score is None


# ------------------------------------------------------------------------------
# 2. API Event Collection, Security & Ownership Tests
# ------------------------------------------------------------------------------
@pytest.fixture()
def api_setup(tmp_path: Path):
    db_path = tmp_path / "beh_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = create_app()
    app.dependency_overrides[get_db] = lambda: TestingSession()
    client = TestClient(app)

    db = TestingSession()
    u1 = User(id=uuid.uuid4(), email="beh_u1@example.com", password_hash=hash_password("StrongPassword123!"), role=UserRole.ANALYST, is_active=True)
    u2 = User(id=uuid.uuid4(), email="beh_u2@example.com", password_hash=hash_password("StrongPassword123!"), role=UserRole.ANALYST, is_active=True)
    s1 = VerificationSession(id=uuid.uuid4(), user_id=u1.id, session_reference="KYC-BEH-01", verification_type=VerificationType.MULTIMODAL_AUTH)
    db.add_all([u1, u2, s1])
    db.commit()

    tok1 = client.post("/api/v1/auth/login", json={"email": "beh_u1@example.com", "password": "StrongPassword123!"}).json()["access_token"]
    tok2 = client.post("/api/v1/auth/login", json={"email": "beh_u2@example.com", "password": "StrongPassword123!"}).json()["access_token"]
    yield client, db, s1, u1, {"Authorization": f"Bearer {tok1}"}, {"Authorization": f"Bearer {tok2}"}
    db.close()


def test_event_collection_security_and_validation(api_setup) -> None:
    client, _, s1, _, h1, h2 = api_setup
    now = datetime.now(timezone.utc)

    # Unauthorized -> 401
    r_unauth = client.post(f"/api/v1/sessions/{s1.id}/behaviour/events", json={"events": []})
    assert r_unauth.status_code == 401

    # Cross-user IDOR -> 403
    r_idor = client.post(
        f"/api/v1/sessions/{s1.id}/behaviour/events",
        headers=h2,
        json={"events": [{"event_category": "navigation", "event_action": "step_navigate", "outcome": "success", "timestamp": now.isoformat()}]},
    )
    assert r_idor.status_code == 403

    # Future timestamp -> 422
    r_fut = client.post(
        f"/api/v1/sessions/{s1.id}/behaviour/events",
        headers=h1,
        json={"events": [{"event_category": "navigation", "event_action": "step_navigate", "outcome": "success", "timestamp": (now + timedelta(hours=1)).isoformat()}]},
    )
    assert r_fut.status_code == 422

    # Oversized batch (> 50) -> 422
    r_big = client.post(
        f"/api/v1/sessions/{s1.id}/behaviour/events",
        headers=h1,
        json={
            "events": [
                {"event_category": "navigation", "event_action": "step_navigate", "outcome": "success", "timestamp": (now - timedelta(seconds=i)).isoformat()}
                for i in range(51)
            ]
        },
    )
    assert r_big.status_code == 422

    # Valid batch with duplicate + ignored client risk_score -> 202
    ts = (now - timedelta(seconds=5)).isoformat()
    r_ok = client.post(
        f"/api/v1/sessions/{s1.id}/behaviour/events",
        headers=h1,
        json={
            "events": [
                {"event_category": "focus_visibility", "event_action": "tab_hidden", "outcome": "interrupted", "timestamp": ts, "client_risk_score": 0.99},
                {"event_category": "focus_visibility", "event_action": "tab_hidden", "outcome": "interrupted", "timestamp": ts},
            ]
        },
    )
    assert r_ok.status_code == 202
    assert r_ok.json()["data"]["accepted_count"] == 1
    assert r_ok.json()["data"]["ignored_count"] == 1


# ------------------------------------------------------------------------------
# 3. Fusion, Decision Engine & Report Integration Tests
# ------------------------------------------------------------------------------
def test_fusion_and_decision_with_behaviour_cases(api_setup) -> None:
    _, db, s1, u1, _, _ = api_setup
    now = datetime.now(timezone.utc)
    eng = MultimodalFusionEngine()

    # Missing, failed, and inconclusive behaviour in fusion
    f_miss = eng.fuse({
        ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
    })
    b_miss = next(b for b in f_miss.modality_breakdown if b.modality == "behaviour")
    assert b_miss.contributed is False and b_miss.availability == ModalityAvailability.MISSING.value

    f_fail = eng.fuse({
        ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.BEHAVIOUR: ModalityInput(ModalityName.BEHAVIOUR, True, execution_status="failed", predicted_class=None, raw_score=None),
    })
    b_fail = next(b for b in f_fail.modality_breakdown if b.modality == "behaviour")
    assert b_fail.contributed is False and b_fail.availability == ModalityAvailability.FAILED.value

    # Decision engine cases
    dec_default = AuthenticationDecisionEngine()
    norm_b = EvidenceItem("b1", "s1", "behaviour", "completed", "NORMAL", 0.05, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    assert dec_default.evaluate("s1", {"behaviour": norm_b}, None, reference_time=now).decision_status != DecisionStatus.APPROVED

    high_b = EvidenceItem("b2", "s1", "behaviour", "completed", "ANOMALOUS", 0.85, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_high = dec_default.evaluate("s1", {"behaviour": high_b}, None, reference_time=now)
    assert "BEHAVIOUR_RISK_ELEVATED" in res_high.reason_codes
    assert res_high.decision_status == DecisionStatus.REVIEW_REQUIRED

    fail_b = EvidenceItem("b3", "s1", "behaviour", "failed", None, None, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_fail = dec_default.evaluate("s1", {"behaviour": fail_b}, None, reference_time=now)
    assert "BEHAVIOUR_FAILED" in res_fail.reason_codes

    sus_v = EvidenceItem("v1", "s1", "video", "completed", "manipulated", 0.85, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_dis_v = dec_default.evaluate("s1", {"video": sus_v, "behaviour": norm_b}, None, reference_time=now)
    assert "MODALITY_DISAGREEMENT_BEHAVIOUR_VS_AV" in res_dis_v.reason_codes

    sus_a = EvidenceItem("a1", "s1", "audio", "completed", "spoof", 0.88, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_dis_a = dec_default.evaluate("s1", {"audio": sus_a, "behaviour": norm_b}, None, reference_time=now)
    assert "MODALITY_DISAGREEMENT_BEHAVIOUR_VS_AV" in res_dis_a.reason_codes

    # Duplicate DB behaviour records -> fusion uses latest only, report shows notes without raw events
    t0 = now - timedelta(seconds=10)
    db.add_all([
        AnalysisResult(
            id=uuid.uuid4(), session_id=s1.id, analysis_type=AnalysisType.VIDEO,
            predicted_class="genuine", fake_probability=0.2, status=AnalysisStatus.COMPLETED,
            details_json={"is_experimental": True, "is_calibrated": False}, created_at=t0,
        ),
        AnalysisResult(
            id=uuid.uuid4(), session_id=s1.id, analysis_type=AnalysisType.BEHAVIOUR,
            predicted_class="ANOMALOUS", status=AnalysisStatus.COMPLETED,
            details_json={"behaviour_score": 0.8, "risk_level": "HIGH_RISK", "events_analyzed": 8, "evidence_coverage": 1.0, "is_experimental": True, "is_calibrated": False},
            created_at=t0,
        ),
        AnalysisResult(
            id=uuid.uuid4(), session_id=s1.id, analysis_type=AnalysisType.BEHAVIOUR,
            predicted_class="NORMAL", status=AnalysisStatus.COMPLETED,
            details_json={"behaviour_score": 0.1, "risk_level": "NORMAL", "events_analyzed": 4, "evidence_coverage": 0.6667, "risk_indicators": [], "is_experimental": True, "is_calibrated": False},
            created_at=now,
        ),
    ])
    db.commit()

    fusion_res = FusionBackendService().analyze_session(db=db, session_id=s1.id, current_user=u1)
    beh_entries = [b for b in (fusion_res.details_json or {}).get("modality_breakdown", []) if b.get("modality") == "behaviour"]
    assert len(beh_entries) == 1
    assert beh_entries[0]["raw_status"] == "NORMAL"

    report = ReportsAndHistoryService.generate_session_report(db=db, session_id=s1.id, current_user=u1)
    beh_rep = report.evidence_by_modality["behaviour"]
    assert beh_rep.latest_predicted_class == "NORMAL"
    assert any("Risk level: NORMAL" in n for n in beh_rep.notes)
