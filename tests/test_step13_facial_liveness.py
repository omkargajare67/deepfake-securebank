"""Comprehensive automated test suite for Step 13: Facial Liveness Detection.

Uses procedurally generated synthetic frame sequences and MP4 videos only.
Synthetic tests verify software correctness and edge-case handling, NOT real-world
presentation-attack detection accuracy.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, Generator

import imageio.v3 as iio
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ai.liveness.evaluation import LivenessEvaluator
from ai.liveness.face_quality import FaceQualityAnalyzer
from ai.liveness.features import LivenessFeatureExtractor
from ai.liveness.schemas import (
    FaceQualityStatus,
    LivenessConfig,
    LivenessFeatureVector,
    LivenessStatus,
)
from ai.liveness.scorer import LivenessModelLoader, LivenessScorer
from ai.liveness.service import FacialLivenessService, LivenessAnalysisError
from backend.core.config import get_settings
from backend.core.exceptions import MediaStorageError, ModelNotAvailableError
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.services.storage import LocalStorageBackend


# ==============================================================================
# Procedural Synthetic Frame & Video Helpers
# ==============================================================================
def make_skin_face_frames(
    n_frames: int = 8,
    h: int = 160,
    w: int = 160,
    mode: str = "live",
) -> np.ndarray:
    """Generate synthetic (N, H, W, 3) float32 frames in [0, 1] with YCbCr skin-toned regions."""
    frames = np.full((n_frames, h, w, 3), 0.15, dtype=np.float32)  # dark neutral background
    skin_rgb = np.array([0.82, 0.62, 0.50], dtype=np.float32)  # clear YCbCr skin tone

    yy, xx = np.ogrid[:h, :w]

    for i in range(n_frames):
        if mode == "no_face":
            continue
        elif mode == "multiple_faces":
            for cx, cy in [(45, 80), (115, 80)]:
                mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 22 ** 2
                frames[i][mask] = skin_rgb
        elif mode == "tiny_face":
            mask = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 6 ** 2
            frames[i][mask] = skin_rgb
        elif mode == "poor_lighting":
            mask = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 35 ** 2
            frames[i][mask] = np.array([0.05, 0.04, 0.03], dtype=np.float32)
        elif mode == "static_spoof":
            mask = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 35 ** 2
            frames[i][mask] = skin_rgb
            # Add sharp internal texture so blur check passes, identical across all frames
            eye_l = ((xx - 68) ** 2 + (yy - 70) ** 2) <= 4 ** 2
            eye_r = ((xx - 92) ** 2 + (yy - 70) ** 2) <= 4 ** 2
            frames[i][eye_l] = 0.1
            frames[i][eye_r] = 0.1
        elif mode == "live":
            # Subtle natural micro-shift + texture variation
            dx = int(round(2.0 * np.sin(i * 0.6)))
            dy = int(round(1.5 * np.cos(i * 0.5)))
            cx, cy = 80 + dx, 80 + dy
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 36 ** 2
            frames[i][mask] = skin_rgb
            eye_l = ((xx - (cx - 12)) ** 2 + (yy - (cy - 10)) ** 2) <= 4 ** 2
            eye_r = ((xx - (cx + 12)) ** 2 + (yy - (cy - 10)) ** 2) <= 4 ** 2
            frames[i][eye_l] = 0.1
            frames[i][eye_r] = 0.1

    return frames


def write_synthetic_mp4(filepath: Path, frames_float: np.ndarray, fps: int = 10) -> Path:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    uint8_frames = (np.clip(frames_float, 0.0, 1.0) * 255.0).astype(np.uint8)
    iio.imwrite(str(filepath), uint8_frames, fps=fps, codec="libx264")
    return filepath


@pytest.fixture
def isolated_liveness_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, object], None, None]:
    db_path = tmp_path / "test_step13.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    media_root = tmp_path / "storage" / "media"
    liveness_model_root = tmp_path / "models" / "liveness"
    media_root.mkdir(parents=True, exist_ok=True)
    liveness_model_root.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("MEDIA_STORAGE_ROOT", str(media_root))
    monkeypatch.setenv("LIVENESS_MODEL_DIR", str(liveness_model_root))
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
            email="liveness_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        user_b = User(
            email="liveness_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add_all([user_a, user_b])
        db.commit()
        db.refresh(user_a)
        db.refresh(user_b)

        sess_a = VerificationSession(
            user_id=user_a.id,
            session_reference="KYC-LIV-001",
            verification_type=VerificationType.VIDEO_KYC,
        )
        db.add(sess_a)
        db.commit()
        db.refresh(sess_a)

        storage = LocalStorageBackend(media_root)
        live_frames = make_skin_face_frames(n_frames=10, mode="live")
        mp4_tmp = write_synthetic_mp4(tmp_path / "live_vid.mp4", live_frames)
        key_a = f"sessions/{sess_a.id}/live_vid.mp4"
        storage.save_file(mp4_tmp, key_a)

        asset_a = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.VIDEO,
            storage_key=key_a,
            original_filename="kyc_face.mp4",
            mime_type="video/mp4",
            file_size_bytes=storage.get_file_size(key_a),
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add(asset_a)
        db.commit()
        db.refresh(asset_a)

        tok_a, _, _ = create_access_token(subject=str(user_a.id), custom_claims={"role": user_a.role.value})
        tok_b, _, _ = create_access_token(subject=str(user_b.id), custom_claims={"role": user_b.role.value})

        yield {
            "client": client,
            "db": db,
            "tmp_path": tmp_path,
            "storage": storage,
            "user_a": user_a,
            "user_b": user_b,
            "sess_a": sess_a,
            "asset_a": asset_a,
            "headers_a": {"Authorization": f"Bearer {tok_a}"},
            "headers_b": {"Authorization": f"Bearer {tok_b}"},
        }
    finally:
        db.close()
        engine.dispose()
        get_settings.cache_clear()


# ==============================================================================
# 1. Face Quality & Sampling Limits
# ==============================================================================
class TestFaceQualityAndConfig:
    def test_sampling_limits_validated(self):
        with pytest.raises(ValueError, match="between 2 and 32"):
            LivenessConfig(num_frames=1).validate()
        with pytest.raises(ValueError, match="between 2 and 32"):
            LivenessConfig(num_frames=64).validate()

    def test_no_face_multiple_faces_tiny_and_poor_lighting(self):
        analyzer = FaceQualityAnalyzer(LivenessConfig())

        rep_no = analyzer.analyze_frames(make_skin_face_frames(mode="no_face"))
        assert rep_no.quality_status == FaceQualityStatus.NO_FACE
        assert rep_no.face_detected is False

        rep_multi = analyzer.analyze_frames(make_skin_face_frames(mode="multiple_faces"))
        assert rep_multi.quality_status == FaceQualityStatus.MULTIPLE_FACES

        rep_tiny = analyzer.analyze_frames(make_skin_face_frames(mode="tiny_face"))
        assert rep_tiny.quality_status == FaceQualityStatus.TINY_FACE

        rep_dark = analyzer.analyze_frames(make_skin_face_frames(mode="poor_lighting"))
        assert rep_dark.quality_status in (FaceQualityStatus.NO_FACE, FaceQualityStatus.POOR_LIGHTING)

    def test_blurry_face_detected(self):
        # Smooth skin blob blurred with Gaussian defocus filter
        from scipy import ndimage
        frames = np.full((6, 160, 160, 3), 0.15, dtype=np.float32)
        yy, xx = np.ogrid[:160, :160]
        mask = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 35 ** 2
        for i in range(6):
            frames[i][mask] = np.array([0.82, 0.62, 0.50], dtype=np.float32)
            frames[i] = ndimage.gaussian_filter(frames[i], sigma=(5.0, 5.0, 0.0))

        analyzer = FaceQualityAnalyzer(LivenessConfig(min_blur_variance=0.002))
        rep = analyzer.analyze_frames(frames)
        assert rep.quality_status == FaceQualityStatus.BLURRY


# ==============================================================================
# 2. Liveness Signals, Scoring & Determinism
# ==============================================================================
class TestLivenessScoringAndService:
    def test_live_spoof_and_inconclusive_statuses(self, tmp_path: Path):
        svc = FacialLivenessService(
            config=LivenessConfig(num_frames=8),
            model_loader=LivenessModelLoader(tmp_path / "empty_models"),
        )

        # 1. Live synthetic sequence
        live_mp4 = write_synthetic_mp4(tmp_path / "live.mp4", make_skin_face_frames(n_frames=8, mode="live"))
        res_live = svc.analyze_video_file(live_mp4, storage_root=tmp_path, is_synthetic_input=True)
        assert res_live.liveness_status == LivenessStatus.LIVE
        assert res_live.face_detected is True
        assert res_live.is_experimental is True
        assert res_live.is_calibrated is False
        assert res_live.is_production_approved is False

        # Deterministic repeat
        res_live_2 = svc.analyze_video_file(live_mp4, storage_root=tmp_path, is_synthetic_input=True)
        assert res_live.liveness_score == res_live_2.liveness_score
        assert res_live.liveness_status == res_live_2.liveness_status

        # 2. Static photo spoof sequence
        spoof_mp4 = write_synthetic_mp4(tmp_path / "spoof.mp4", make_skin_face_frames(n_frames=8, mode="static_spoof"))
        res_spoof = svc.analyze_video_file(spoof_mp4, storage_root=tmp_path, is_synthetic_input=True)
        assert res_spoof.liveness_status == LivenessStatus.SPOOF
        assert res_spoof.liveness_score is not None and res_spoof.liveness_score < 0.35

        # 3. No-face -> INCONCLUSIVE with None score
        no_face_mp4 = write_synthetic_mp4(tmp_path / "no_face.mp4", make_skin_face_frames(n_frames=8, mode="no_face"))
        res_inc = svc.analyze_video_file(no_face_mp4, storage_root=tmp_path, is_synthetic_input=True)
        assert res_inc.liveness_status == LivenessStatus.INCONCLUSIVE
        assert res_inc.liveness_score is None
        assert res_inc.quality_status == FaceQualityStatus.NO_FACE

    def test_ambiguous_score_returns_inconclusive(self, tmp_path: Path):
        scorer = LivenessScorer(
            LivenessConfig(live_threshold=0.70, spoof_threshold=0.30),
            model_loader=LivenessModelLoader(tmp_path / "empty_models"),
        )
        from ai.liveness.schemas import FaceQualityReport
        ok_qr = FaceQualityReport(
            quality_status=FaceQualityStatus.OK,
            face_detected=True,
            frames_evaluated=8,
            valid_face_frames=8,
            mean_face_area_ratio=0.15,
            mean_blur_score=0.01,
            mean_luminance=0.5,
            box_jitter_ratio=0.02,
        )
        feats = LivenessFeatureVector(
            temporal_consistency=0.55,
            natural_variation=0.015,
            motion_smoothness=0.50,
            high_freq_texture_ratio=0.20,
            luminance_flicker=0.01,
            num_transitions=7,
        )
        status, score, *_ = scorer.score(feats, ok_qr, allow_experimental=True)
        assert status == LivenessStatus.INCONCLUSIVE
        assert score is not None and 0.30 < score < 0.70

    def test_model_unavailable_when_required(self, tmp_path: Path):
        svc = FacialLivenessService(
            config=LivenessConfig(num_frames=6, require_trained_model=True),
            model_loader=LivenessModelLoader(tmp_path / "empty_models"),
        )
        live_mp4 = write_synthetic_mp4(tmp_path / "live_req.mp4", make_skin_face_frames(n_frames=6, mode="live"))
        with pytest.raises(ModelNotAvailableError):
            svc.analyze_video_file(live_mp4)

    def test_corrupt_empty_missing_and_traversal_rejected(self, tmp_path: Path):
        svc = FacialLivenessService(model_loader=LivenessModelLoader(tmp_path / "empty_models"))

        empty_p = tmp_path / "empty.mp4"
        empty_p.write_bytes(b"")
        with pytest.raises(LivenessAnalysisError, match="empty"):
            svc.analyze_video_file(empty_p)

        corrupt_p = tmp_path / "corrupt.mp4"
        corrupt_p.write_bytes(b"NOT_AN_MP4_CONTAINER_12345")
        with pytest.raises(LivenessAnalysisError, match="Failed to decode"):
            svc.analyze_video_file(corrupt_p)

        safe_dir = tmp_path / "safe"
        safe_dir.mkdir()
        outside_p = write_synthetic_mp4(tmp_path / "outside.mp4", make_skin_face_frames(6, mode="live"))
        with pytest.raises(MediaStorageError, match="traversal"):
            svc.analyze_video_file(outside_p, storage_root=safe_dir)

    def test_liveness_evaluator_summary(self):
        from ai.liveness.schemas import LivenessAssessment
        gt = [LivenessStatus.LIVE, LivenessStatus.SPOOF, LivenessStatus.LIVE]
        preds = [
            LivenessAssessment(LivenessStatus.LIVE, 0.8, True, FaceQualityStatus.OK, 8, "v1", True, True, False, False),
            LivenessAssessment(LivenessStatus.SPOOF, 0.2, True, FaceQualityStatus.OK, 8, "v1", True, True, False, False),
            LivenessAssessment(LivenessStatus.INCONCLUSIVE, None, False, FaceQualityStatus.NO_FACE, 8, "v1", True, True, False, False),
        ]
        summary = LivenessEvaluator.evaluate(gt, preds, is_synthetic=True)
        assert summary.total_videos == 3
        assert summary.decisive_accuracy == 1.0
        assert summary.inconclusive_count == 1


# ==============================================================================
# 3. Backend API, Ownership, Persistence & Error Handling
# ==============================================================================
class TestLivenessAPI:
    def test_capabilities_endpoint(self, isolated_liveness_env: Dict[str, object]):
        client: TestClient = isolated_liveness_env["client"]  # type: ignore[assignment]
        res = client.get("/api/v1/media/capabilities/liveness")
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["available"] is True
        assert d["is_production_approved"] is False
        assert d["is_calibrated"] is False

    def test_analyze_retrieve_and_idor_enforcement(self, isolated_liveness_env: Dict[str, object]):
        client: TestClient = isolated_liveness_env["client"]  # type: ignore[assignment]
        db: Session = isolated_liveness_env["db"]  # type: ignore[assignment]
        asset_a: MediaAsset = isolated_liveness_env["asset_a"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_liveness_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_liveness_env["headers_a"]  # type: ignore[assignment]
        headers_b: Dict[str, str] = isolated_liveness_env["headers_b"]  # type: ignore[assignment]

        # Unauthenticated
        assert client.post(f"/api/v1/media/{asset_a.id}/analyze/liveness").status_code == 401

        # IDOR blocked for user B
        assert client.post(f"/api/v1/media/{asset_a.id}/analyze/liveness", headers=headers_b).status_code == 403

        # Valid owner request
        res = client.post(
            f"/api/v1/media/{asset_a.id}/analyze/liveness",
            json={"num_frames": 8, "allow_experimental": True},
            headers=headers_a,
        )
        assert res.status_code == 200
        d = res.json()["data"]
        assert d["modality"] == "video"
        assert d["liveness_status"] == "LIVE"
        assert d["face_detected"] is True
        assert d["quality_status"] == "ok"
        assert d["is_experimental"] is True
        assert d["is_calibrated"] is False
        assert d["is_production_approved"] is False
        assert "does not prove" in d["disclaimer"]

        lid = d["liveness_analysis_id"]
        assert client.get(f"/api/v1/liveness-analyses/{lid}", headers=headers_b).status_code == 403
        assert client.get(f"/api/v1/liveness-analyses/{lid}", headers=headers_a).status_code == 200
        res_list = client.get(f"/api/v1/sessions/{sess_a.id}/liveness-analyses", headers=headers_a)
        assert res_list.status_code == 200
        assert len(res_list.json()["data"]) == 1

        row = db.execute(select(AnalysisResult).where(AnalysisResult.id == uuid.UUID(lid))).scalar_one()
        assert row.analysis_type == AnalysisType.LIVENESS
        assert row.status == AnalysisStatus.COMPLETED
        assert row.fake_probability is None

    def test_corrupt_video_persists_failed_record_and_rejects_audio_asset(self, isolated_liveness_env: Dict[str, object]):
        client: TestClient = isolated_liveness_env["client"]  # type: ignore[assignment]
        db: Session = isolated_liveness_env["db"]  # type: ignore[assignment]
        tmp_path: Path = isolated_liveness_env["tmp_path"]  # type: ignore[assignment]
        storage: LocalStorageBackend = isolated_liveness_env["storage"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_liveness_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_liveness_env["headers_a"]  # type: ignore[assignment]

        bad_tmp = tmp_path / "bad.mp4"
        bad_tmp.write_bytes(b"CORRUPT_VIDEO")
        key_bad = f"sessions/{sess_a.id}/bad.mp4"
        storage.save_file(bad_tmp, key_bad)

        bad_asset = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.VIDEO,
            storage_key=key_bad,
            original_filename="bad.mp4",
            mime_type="video/mp4",
            file_size_bytes=13,
            sha256_checksum="b" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        audio_asset = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.AUDIO,
            storage_key=f"sessions/{sess_a.id}/aud.wav",
            original_filename="aud.wav",
            mime_type="audio/wav",
            file_size_bytes=100,
            sha256_checksum="c" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add_all([bad_asset, audio_asset])
        db.commit()
        db.refresh(bad_asset)
        db.refresh(audio_asset)

        res_bad = client.post(f"/api/v1/media/{bad_asset.id}/analyze/liveness", headers=headers_a)
        assert res_bad.status_code == 400
        assert str(tmp_path) not in res_bad.json()["error"]["message"]

        failed_row = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.media_asset_id == bad_asset.id,
                AnalysisResult.analysis_type == AnalysisType.LIVENESS,
            )
        ).scalar_one()
        assert failed_row.status == AnalysisStatus.FAILED

        res_aud = client.post(f"/api/v1/media/{audio_asset.id}/analyze/liveness", headers=headers_a)
        assert res_aud.status_code == 415
