"""Comprehensive integration tests for Facial Liveness PAD, Challenge-Response, Fusion, Decision, and Reports.

Uses synthetic frame arrays and temporary SQLite/storage fixtures only.
Synthetic tests verify software correctness, security boundaries, and policy behavior,
NOT real-world presentation-attack detection accuracy.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ai.decision.engine import AuthenticationDecisionEngine
from ai.decision.schemas import DecisionPolicyConfig, DecisionStatus, EvidenceItem
from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.schemas import ModalityAvailability, ModalityInput, ModalityName
from ai.liveness.challenge import LivenessChallengeType, verify_challenge_response
from ai.liveness.face_quality import FaceQualityAnalyzer
from ai.liveness.features import LivenessFeatureExtractor
from ai.liveness.schemas import FaceQualityStatus, LivenessConfig, LivenessStatus
from ai.liveness.scorer import LivenessScorer
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.audit_log import AuditLog
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.services.fusion import FusionBackendService
from backend.services.reports import ReportsAndHistoryService


def _make_frames(
    n_frames: int = 8,
    h: int = 160,
    w: int = 160,
    mode: str = "live",
) -> np.ndarray:
    """Create deterministic synthetic RGB float32 frames in [0, 1]."""
    if mode == "dark":
        return np.full((n_frames, h, w, 3), 0.01, dtype=np.float32)

    frames = np.full((n_frames, h, w, 3), 0.15, dtype=np.float32)
    skin = np.array([0.82, 0.62, 0.50], dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]

    if mode == "no_face":
        return frames

    for i in range(n_frames):
        cx, cy = w // 2, h // 2
        if mode == "head_left":
            cx = int(w // 2 - i * 3)
        elif mode == "head_right":
            cx = int(w // 2 + i * 3)
        elif mode == "head_move_return":
            offsets = [0, 6, 12, 14, 10, 5, 2, 0]
            cx = int(w // 2 + offsets[i % len(offsets)])
        elif mode == "live":
            cx = int(w // 2 + (i % 3) - 1)

        mask = ((yy - cy) / 38.0) ** 2 + ((xx - cx) / 28.0) ** 2 <= 1.0
        frames[i, mask] = skin
        # Add subtle facial texture
        tex = ((yy % 4 == 0) & (xx % 4 == 0)) & mask
        frames[i, tex] = np.array([0.65, 0.45, 0.35], dtype=np.float32)

        if mode == "blink" and i in (3, 4):
            # Darken eye-band during blink frames
            eye_mask = (yy >= cy - 16) & (yy <= cy - 4) & (xx >= cx - 16) & (xx <= cx + 16)
            frames[i, eye_mask] = np.array([0.25, 0.18, 0.14], dtype=np.float32)

        if mode == "multiple_faces":
            m2 = ((yy - 40) / 22.0) ** 2 + ((xx - 35) / 18.0) ** 2 <= 1.0
            frames[i, m2] = skin

    return frames


# ------------------------------------------------------------------------------
# 1. Face Quality & PAD Unit Tests
# ------------------------------------------------------------------------------
def test_face_detected_ok() -> None:
    analyzer = FaceQualityAnalyzer(LivenessConfig(num_frames=8))
    rep = analyzer.analyze_frames(_make_frames(mode="live"))
    assert rep.face_detected is True
    assert rep.quality_status == FaceQualityStatus.OK


def test_no_face_detected_inconclusive() -> None:
    analyzer = FaceQualityAnalyzer(LivenessConfig(num_frames=8))
    frames = _make_frames(mode="no_face")
    rep = analyzer.analyze_frames(frames)
    assert rep.face_detected is False
    assert rep.quality_status == FaceQualityStatus.NO_FACE
    feats = LivenessFeatureExtractor().extract(frames, rep)
    status, score, *_ = LivenessScorer().score(feats, rep)
    assert status == LivenessStatus.INCONCLUSIVE
    assert score is None


def test_multiple_faces_inconclusive() -> None:
    analyzer = FaceQualityAnalyzer(LivenessConfig(num_frames=8))
    rep = analyzer.analyze_frames(_make_frames(mode="multiple_faces"))
    assert rep.quality_status == FaceQualityStatus.MULTIPLE_FACES


def test_poor_quality_frames_inconclusive() -> None:
    analyzer = FaceQualityAnalyzer(LivenessConfig(num_frames=8))
    rep = analyzer.analyze_frames(_make_frames(mode="dark"))
    assert rep.quality_status in (FaceQualityStatus.NO_FACE, FaceQualityStatus.POOR_LIGHTING)


def test_static_photo_suspected_replay() -> None:
    frames = _make_frames(mode="static")
    rep = FaceQualityAnalyzer(LivenessConfig(num_frames=8)).analyze_frames(frames)
    feats = LivenessFeatureExtractor().extract(frames, rep)
    status, score, *_ = LivenessScorer().score(feats, rep)
    assert status == LivenessStatus.SPOOF
    assert score is not None and score < 0.35


# ------------------------------------------------------------------------------
# 2. Active Liveness Challenge Tests
# ------------------------------------------------------------------------------
def test_blink_challenge_success_and_failure() -> None:
    analyzer = FaceQualityAnalyzer(LivenessConfig(num_frames=8))

    blink_frames = _make_frames(mode="blink")
    rep_ok = analyzer.analyze_frames(blink_frames)
    passed, _, _ = verify_challenge_response(LivenessChallengeType.BLINK_NATURALLY.value, blink_frames, rep_ok)
    assert passed is True

    static_frames = _make_frames(mode="static")
    rep_static = analyzer.analyze_frames(static_frames)
    failed, _, _ = verify_challenge_response(LivenessChallengeType.BLINK_NATURALLY.value, static_frames, rep_static)
    assert failed is False


def test_head_movement_challenge_success_and_failure() -> None:
    analyzer = FaceQualityAnalyzer(LivenessConfig(num_frames=8))

    left_frames = _make_frames(mode="head_left")
    rep_left = analyzer.analyze_frames(left_frames)
    ok_left, _, _ = verify_challenge_response(LivenessChallengeType.TURN_HEAD_LEFT.value, left_frames, rep_left)
    assert ok_left is True

    right_frames = _make_frames(mode="head_right")
    rep_right = analyzer.analyze_frames(right_frames)
    ok_right, _, _ = verify_challenge_response(LivenessChallengeType.TURN_HEAD_RIGHT.value, right_frames, rep_right)
    assert ok_right is True

    move_frames = _make_frames(mode="head_move_return")
    rep_move = analyzer.analyze_frames(move_frames)
    ok_move, _, _ = verify_challenge_response(LivenessChallengeType.MOVE_HEAD_SLIGHTLY.value, move_frames, rep_move)
    assert ok_move is True

    static_frames = _make_frames(mode="static")
    rep_static = analyzer.analyze_frames(static_frames)
    fail_left, _, _ = verify_challenge_response(LivenessChallengeType.TURN_HEAD_LEFT.value, static_frames, rep_static)
    assert fail_left is False


# ------------------------------------------------------------------------------
# 3. API Challenge Expiration & Single-Use Enforcement
# ------------------------------------------------------------------------------
@pytest.fixture()
def api_client_and_db(tmp_path: Path):
    db_path = tmp_path / "liveness_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = create_app()

    def override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    client = TestClient(app)

    db = TestingSession()
    user = User(
        id=uuid.uuid4(),
        email="liveness_analyst@example.com",
        password_hash=hash_password("StrongPassword123!"),
        role=UserRole.ANALYST,
        is_active=True,
    )
    sess = VerificationSession(
        id=uuid.uuid4(),
        user_id=user.id,
        session_reference="KYC-LIV-TEST-01",
        verification_type=VerificationType.VIDEO_KYC,
    )
    db.add_all([user, sess])
    db.commit()

    # Create a tiny valid mp4 inside default media storage
    from backend.core.config import get_settings
    settings = get_settings()
    storage_dir = Path(settings.media_storage_root).resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    rel_key = f"test_liveness_{uuid.uuid4().hex[:8]}.mp4"
    mp4_path = storage_dir / rel_key
    frames_u8 = (_make_frames(mode="blink") * 255.0).astype(np.uint8)
    iio.imwrite(str(mp4_path), frames_u8, fps=8)

    asset = MediaAsset(
        id=uuid.uuid4(),
        session_id=sess.id,
        media_type=MediaType.VIDEO,
        storage_key=rel_key,
        mime_type="video/mp4",
        file_size_bytes=mp4_path.stat().st_size,
        duration_seconds=1.0,
        sha256_checksum="a" * 64,
        processing_status=MediaProcessingStatus.READY,
    )
    db.add(asset)
    db.commit()

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "liveness_analyst@example.com", "password": "StrongPassword123!"},
    )
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    yield client, db, headers, sess, asset

    db.close()
    if mp4_path.exists():
        mp4_path.unlink()


def test_expired_and_reused_challenge_rejected(api_client_and_db) -> None:
    client, db, headers, sess, asset = api_client_and_db

    # 1. Generate challenge
    resp = client.post(f"/api/v1/sessions/{sess.id}/liveness-challenge", headers=headers)
    assert resp.status_code == 201
    ch_id = resp.json()["data"]["challenge_id"]

    # 2. First use succeeds
    r1 = client.post(
        f"/api/v1/media/{asset.id}/analyze/liveness",
        headers=headers,
        json={"allow_experimental": True, "challenge_id": ch_id, "num_frames": 8},
    )
    assert r1.status_code == 200
    assert r1.json()["data"]["challenge_id"] == ch_id

    # 3. Reuse must be rejected (409 CHALLENGE_ALREADY_USED)
    r2 = client.post(
        f"/api/v1/media/{asset.id}/analyze/liveness",
        headers=headers,
        json={"allow_experimental": True, "challenge_id": ch_id, "num_frames": 8},
    )
    assert r2.status_code == 409

    # 4. Expired challenge must be rejected (422 CHALLENGE_EXPIRED)
    exp_id = str(uuid.uuid4())
    db.add(
        AuditLog(
            actor_user_id=sess.user_id,
            event_type="LIVENESS_CHALLENGE_ISSUED",
            outcome="success",
            resource_reference=exp_id,
            details_json={
                "challenge_id": exp_id,
                "session_id": str(sess.id),
                "challenge_type": "blink_naturally",
                "expires_at_utc": (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(),
            },
        )
    )
    db.commit()
    r3 = client.post(
        f"/api/v1/media/{asset.id}/analyze/liveness",
        headers=headers,
        json={"allow_experimental": True, "challenge_id": exp_id, "num_frames": 8},
    )
    assert r3.status_code == 422


# ------------------------------------------------------------------------------
# 4. Decision Engine Integration Cases
# ------------------------------------------------------------------------------
def test_decision_missing_failed_inconclusive_spoof_and_disagreement() -> None:
    now = datetime.now(timezone.utc)
    policy = DecisionPolicyConfig(
        reject_experimental=False,
        require_calibrated=False,
        require_production_approved=False,
    )
    eng = AuthenticationDecisionEngine(policy=policy)

    genuine_v = EvidenceItem("v1", "s1", "video", "completed", "genuine", 0.05, is_experimental=False, is_calibrated=True, is_production_approved=True, created_at=now)
    genuine_a = EvidenceItem("a1", "s1", "audio", "completed", "genuine", 0.05, is_experimental=False, is_calibrated=True, is_production_approved=True, created_at=now)
    low_fus = EvidenceItem("f1", "s1", "multimodal", "completed", "low_risk_signal", 0.05, is_experimental=False, is_calibrated=True, is_production_approved=True, coverage_ratio=0.75, valid_modalities_count=3, created_at=now)

    # Missing liveness -> LIVENESS_MISSING recorded
    res_missing = eng.evaluate("s1", {"video": genuine_v, "audio": genuine_a}, low_fus, reference_time=now)
    assert "LIVENESS_MISSING" in res_missing.reason_codes

    # Failed liveness -> LIVENESS_FAILED recorded, never APPROVED
    failed_l = EvidenceItem("l_fail", "s1", "liveness", "failed", None, None, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_fail = eng.evaluate("s1", {"video": genuine_v, "audio": genuine_a, "liveness": failed_l}, low_fus, reference_time=now)
    assert "LIVENESS_FAILED" in res_fail.reason_codes
    assert res_fail.decision_status != DecisionStatus.APPROVED

    # Inconclusive liveness -> LIVENESS_INCONCLUSIVE, never APPROVED
    inc_l = EvidenceItem("l_inc", "s1", "liveness", "completed", "INCONCLUSIVE", None, is_experimental=False, is_calibrated=True, is_production_approved=True, created_at=now)
    res_inc = eng.evaluate("s1", {"video": genuine_v, "audio": genuine_a, "liveness": inc_l}, low_fus, reference_time=now)
    assert "LIVENESS_INCONCLUSIVE" in res_inc.reason_codes
    assert res_inc.decision_status != DecisionStatus.APPROVED

    # Suspected spoof -> LIVENESS_SPOOF_SUSPECTED, blocks APPROVED
    spoof_l = EvidenceItem("l_spoof", "s1", "liveness", "completed", "SPOOF", 0.15, is_experimental=False, is_calibrated=True, is_production_approved=True, created_at=now)
    res_spoof = eng.evaluate("s1", {"video": genuine_v, "audio": genuine_a, "liveness": spoof_l}, low_fus, reference_time=now)
    assert "LIVENESS_SPOOF_SUSPECTED" in res_spoof.reason_codes
    assert res_spoof.decision_status != DecisionStatus.APPROVED
    assert res_spoof.ai_fake_probability is not None and res_spoof.ai_fake_probability >= 0.75

    # Liveness passes alone -> never auto-approves under default production policy
    default_eng = AuthenticationDecisionEngine()
    live_l = EvidenceItem("l_live", "s1", "liveness", "completed", "LIVE", 0.85, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_live_only = default_eng.evaluate("s1", {"liveness": live_l}, None, reference_time=now)
    assert res_live_only.decision_status != DecisionStatus.APPROVED

    # Liveness passes, but video or audio is suspicious -> disagreement preserved
    sus_v = EvidenceItem("v_bad", "s1", "video", "completed", "manipulated", 0.85, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_disagree_v = default_eng.evaluate("s1", {"video": sus_v, "liveness": live_l}, None, reference_time=now)
    assert "MODALITY_DISAGREEMENT_LIVENESS_VS_AV" in res_disagree_v.reason_codes
    assert res_disagree_v.decision_status != DecisionStatus.APPROVED

    sus_a = EvidenceItem("a_bad", "s1", "audio", "completed", "spoof", 0.88, is_experimental=True, is_calibrated=False, is_production_approved=False, created_at=now)
    res_disagree_a = default_eng.evaluate("s1", {"audio": sus_a, "liveness": live_l}, None, reference_time=now)
    assert "MODALITY_DISAGREEMENT_LIVENESS_VS_AV" in res_disagree_a.reason_codes
    assert res_disagree_a.decision_status != DecisionStatus.APPROVED


# ------------------------------------------------------------------------------
# 5. Fusion & Report Integration Tests
# ------------------------------------------------------------------------------
def test_fusion_missing_failed_and_duplicate_liveness(api_client_and_db) -> None:
    _, db, _, sess, _ = api_client_and_db
    eng = MultimodalFusionEngine()

    # Missing liveness
    f_miss = eng.fuse({
        ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.LIVENESS: ModalityInput(ModalityName.LIVENESS, False),
    })
    liv_bd = next(b for b in f_miss.modality_breakdown if b.modality == "liveness")
    assert liv_bd.contributed is False
    assert liv_bd.availability == ModalityAvailability.MISSING.value

    # Failed liveness
    f_fail = eng.fuse({
        ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, execution_status="completed", predicted_class="genuine", raw_score=0.2),
        ModalityName.LIVENESS: ModalityInput(ModalityName.LIVENESS, True, execution_status="failed", predicted_class=None, raw_score=None),
    })
    liv_fail_bd = next(b for b in f_fail.modality_breakdown if b.modality == "liveness")
    assert liv_fail_bd.contributed is False
    assert liv_fail_bd.availability == ModalityAvailability.FAILED.value

    # Duplicate liveness records in DB -> only latest used (never double-counted)
    t0 = datetime.now(timezone.utc) - timedelta(seconds=10)
    t1 = datetime.now(timezone.utc)
    db.add_all([
        AnalysisResult(
            id=uuid.uuid4(), session_id=sess.id, analysis_type=AnalysisType.VIDEO,
            predicted_class="genuine", fake_probability=0.2, status=AnalysisStatus.COMPLETED,
            details_json={"is_experimental": True, "is_calibrated": False}, created_at=t0,
        ),
        AnalysisResult(
            id=uuid.uuid4(), session_id=sess.id, analysis_type=AnalysisType.LIVENESS,
            predicted_class="SPOOF", status=AnalysisStatus.COMPLETED,
            details_json={"liveness_score": 0.15, "face_detected": True, "quality_status": "ok", "presentation_attack_suspected": True, "is_experimental": True, "is_calibrated": False},
            created_at=t0,
        ),
        AnalysisResult(
            id=uuid.uuid4(), session_id=sess.id, analysis_type=AnalysisType.LIVENESS,
            predicted_class="LIVE", status=AnalysisStatus.COMPLETED,
            details_json={"liveness_score": 0.85, "face_detected": True, "quality_status": "ok", "challenge_type": "blink_naturally", "challenge_completed": True, "presentation_attack_suspected": False, "is_experimental": True, "is_calibrated": False},
            created_at=t1,
        ),
    ])
    db.commit()

    user = db.get(User, sess.user_id)
    fusion_res = FusionBackendService().analyze_session(db=db, session_id=sess.id, current_user=user)
    bd_list = (fusion_res.details_json or {}).get("modality_breakdown", [])
    liv_entries = [b for b in bd_list if b.get("modality") == "liveness"]
    assert len(liv_entries) == 1
    assert liv_entries[0]["raw_status"] == "LIVE"

    # Report displays liveness contribution notes
    report = ReportsAndHistoryService.generate_session_report(db=db, session_id=sess.id, current_user=user)
    liv_rep = report.evidence_by_modality["liveness"]
    assert liv_rep.latest_predicted_class == "LIVE"
    assert any("Face detected: True" in n for n in liv_rep.notes)
    assert any("Challenge (blink_naturally): completed" in n for n in liv_rep.notes)
