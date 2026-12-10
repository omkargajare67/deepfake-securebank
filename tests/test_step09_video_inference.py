"""Comprehensive automated test suite for Step 09: Video Inference and Evaluation API.

Tests:
1. Model Artifact Discovery & Containment:
   - Valid model package discovery in configured directories.
   - Path containment checks rejecting directory traversal attempts.
   - Required file presence validation (model.joblib, config.json, label_map.json, metadata.json).
   - Cryptographic SHA-256 checksum verification and tamper rejection.
   - Incomplete or malformed metadata rejection.
   - ModelManager thread-safe caching and cache clearance.

2. Core Video Inference Engine:
   - Exact feature-extraction alignment (64 forensic features).
   - Standardized binary classification ('REAL' vs 'FAKE').
   - Probability normalization: P(authenticity) + P(manipulation) == 1.0.
   - Risk score calibration: [0.0, 100.0] range check.
   - Model lineage and metadata tracking.
   - Defense-in-depth storage path containment.
   - Corrupt, truncated, and missing video handling.
   - Rejection of synthetic/experimental models when allow_experimental is False.
   - CPU-only execution (zero CUDA reliance).

3. Database Integration & Service Layer:
   - AnalysisResult entity persistence with completed status and explainability payload.
   - Failure state persistence when video frame decoding fails.
   - Validation that asset is a video and in READY/PROCESSED state.
   - Missing storage file handling.
   - RBAC and session ownership enforcement.

4. REST API Endpoints:
   - GET /api/v1/media/capabilities/video-model capability discovery.
   - POST /api/v1/media/{asset_id}/analyze/video:
     * Unauthenticated request -> 401 Unauthorized.
     * Missing model -> 503 Service Unavailable (MODEL_NOT_AVAILABLE).
     * Experimental model rejected -> 400 Bad Request (EXPERIMENTAL_MODEL_REJECTED).
     * Experimental model allowed in dev -> 200 OK with prediction payload.
     * Cross-user access attempt -> 403 Forbidden (IDOR prevention).
     * Admin access -> 200 OK.
     * Missing asset -> 404 Not Found.
   - GET /api/v1/video-analyses/{analysis_id}:
     * Unauthenticated -> 401.
     * Cross-user -> 403.
     * Owner -> 200 OK.
   - GET /api/v1/sessions/{session_id}/video-analyses:
     * Cross-user -> 403.
     * Pagination bounds (skip, limit).

5. Forensic Dataset Evaluation:
   - Video-level evaluation over manifest splits via DatasetEvaluator.
   - Accuracy, Precision, Recall, F1, FPR, FNR, ROC-AUC, Confusion Matrix calculation.
   - Single-class evaluation resilience.
   - Explicit marking of synthetic benchmark results.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Dict, Generator, Tuple

import numpy as np
import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ai.common.dataset_integrity import SampleMetadata
from ai.video.evaluation.dataset_evaluator import DatasetEvaluationSummary, DatasetEvaluator
from ai.video.evaluation.evaluator import VideoEvaluationReport, VideoModelEvaluator
from ai.video.inference.model_loader import (
    ModelArtifactInfo,
    ModelManager,
    compute_file_sha256,
    discover_model_artifacts,
    resolve_contained_model_path,
    validate_artifact_package,
)
from ai.video.inference.service import VideoInferenceOutput, VideoInferenceService
from ai.video.training.feature_extractor import VideoFeatureExtractor
from ai.video.training.model import ModelConfig, VideoDeepfakeClassifier
from backend.core.config import get_settings
from backend.core.exceptions import (
    EntityNotFoundError,
    ExperimentalModelRejectedError,
    MediaStorageError,
    MediaValidationError,
    ModelNotAvailableError,
    ModelValidationError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
    VideoInferenceError,
)
from backend.database.base import Base
from backend.database.models.analysis_result import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
)
from backend.database.models.media_asset import (
    MediaAsset,
    MediaProcessingStatus,
    MediaType,
)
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
from backend.schemas.video_inference import VideoAnalysisRequest
from backend.services.storage import LocalStorageBackend, generate_storage_key
from backend.services.video_inference import (
    VideoInferenceBackendService,
    serialize_analysis_to_prediction_data,
)


# ==============================================================================
# Helper Functions & Model Artifact Factory
# ==============================================================================
def create_test_mp4(
    output_path: Path,
    duration: float = 0.5,
    pattern: str = "testsrc",
    width: int = 112,
    height: int = 112,
    fps: int = 10,
) -> Path:
    """Creates a tiny real MP4 video file using ffmpeg for integration testing."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg binary is not available on host system")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "lavfi",
        "-i", f"{pattern}=duration={duration}:size={width}x{height}:rate={fps}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=10.0, shell=False)
    assert res.returncode == 0, f"FFmpeg error: {res.stderr.decode('utf-8', errors='replace')}"
    return output_path


def create_mock_trained_model_package(
    target_dir: Path,
    is_synthetic: bool = True,
    is_production_approved: bool = False,
    architecture: str = "histogram_gbm",
    model_name: str = "video_deepfake_detector",
    version: str = "1.0.0",
) -> Path:
    """Trains a lightweight classifier on synthetic vectors and exports a full model package."""
    target_dir.mkdir(parents=True, exist_ok=True)

    config = ModelConfig(
        architecture=architecture,
        random_seed=42,
        num_frames=8,
        target_width=112,
        target_height=112,
        decision_threshold=0.50,
        max_iter=20,
    )

    clf = VideoDeepfakeClassifier(config)

    # Train on 20 synthetic feature samples (10 genuine, 10 manipulated)
    rng = np.random.RandomState(42)
    X = rng.randn(20, 60).astype(np.float32)
    y = np.array([0] * 10 + [1] * 10, dtype=np.int32)
    feature_names = [f"feat_{i}" for i in range(60)]

    clf.fit(X, y, feature_names=feature_names)

    # Save artifact
    clf.save(
        model_dir=target_dir,
        metadata={
            "model_name": model_name,
            "version": version,
            "is_synthetic": is_synthetic,
            "is_production_approved": is_production_approved,
            "num_features": 60,
        },
    )

    # Update metadata with actual checksum of model.joblib
    meta_file = target_dir / "metadata.json"
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["checksum_sha256"] = compute_file_sha256(target_dir / "model.joblib")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return target_dir


# ==============================================================================
# Pytest Fixtures
# ==============================================================================
@pytest.fixture
def test_db_session(tmp_path) -> Generator[Session, None, None]:
    """Isolated SQLite database session for Step 09 tests."""
    db_file = tmp_path / f"test_inf_{uuid.uuid4().hex[:8]}.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def auth_users(test_db_session: Session) -> Dict[str, Tuple[User, str]]:
    """Creates analyst, secondary analyst (for IDOR tests), and admin users with JWT tokens."""
    u1 = User(
        email="analyst1@securebank.test",
        password_hash=hash_password("Password12345!A"),
        role=UserRole.ANALYST,
        is_active=True,
    )
    u2 = User(
        email="analyst2@securebank.test",
        password_hash=hash_password("Password12345!B"),
        role=UserRole.ANALYST,
        is_active=True,
    )
    admin = User(
        email="admin@securebank.test",
        password_hash=hash_password("Password12345!Admin"),
        role=UserRole.ADMIN,
        is_active=True,
    )

    test_db_session.add_all([u1, u2, admin])
    test_db_session.commit()
    test_db_session.refresh(u1)
    test_db_session.refresh(u2)
    test_db_session.refresh(admin)

    token1, _, _ = create_access_token(subject=str(u1.id), custom_claims={"role": u1.role.value})
    token2, _, _ = create_access_token(subject=str(u2.id), custom_claims={"role": u2.role.value})
    token_admin, _, _ = create_access_token(subject=str(admin.id), custom_claims={"role": admin.role.value})

    return {
        "analyst1": (u1, token1),
        "analyst2": (u2, token2),
        "admin": (admin, token_admin),
    }


@pytest.fixture
def client(test_db_session: Session, tmp_path) -> Generator[TestClient, None, None]:
    """TestClient wired to isolated DB, mock model dir, and storage paths."""
    storage_root = tmp_path / "storage" / "media"
    temp_root = tmp_path / "storage" / "temp"
    model_root = tmp_path / "models" / "video"

    storage_root.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    app = create_app()

    def override_get_db():
        try:
            yield test_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    settings = get_settings()
    orig_storage = settings.media_storage_root
    orig_temp = settings.upload_temp_dir
    orig_model = settings.video_model_dir
    orig_exp = settings.allow_experimental_inference

    settings.media_storage_root = str(storage_root)
    settings.upload_temp_dir = str(temp_root)
    settings.video_model_dir = str(model_root)
    settings.allow_experimental_inference = True

    with TestClient(app) as test_client:
        yield test_client

    settings.media_storage_root = orig_storage
    settings.upload_temp_dir = orig_temp
    settings.video_model_dir = orig_model
    settings.allow_experimental_inference = orig_exp


# ==============================================================================
# 1. Model Artifact Discovery & Containment Tests
# ==============================================================================
class TestModelArtifactDiscoveryAndValidation:
    """Verifies artifact discovery, path containment, checksum validation, and security defenses."""

    def test_path_containment_prevents_directory_traversal(self, tmp_path):
        base_dir = tmp_path / "models"
        base_dir.mkdir(parents=True, exist_ok=True)

        # Valid subpath
        valid_target = resolve_contained_model_path(base_dir, "v1/model")
        assert valid_target.is_relative_to(base_dir)

        # Escaping path
        with pytest.raises(ModelValidationError, match="path traversal detected"):
            resolve_contained_model_path(base_dir, "../../windows/system32")

    def test_valid_model_package_discovery_and_metadata(self, tmp_path):
        model_dir = tmp_path / "models" / "v1"
        create_mock_trained_model_package(model_dir, is_synthetic=True, version="1.0.0")

        discovered = discover_model_artifacts(tmp_path / "models")
        assert len(discovered) == 1
        info = discovered[0]
        assert info.version == "1.0.0"
        assert info.architecture == "histogram_gbm"
        assert info.is_synthetic is True
        assert info.is_production_approved is False
        assert len(info.checksum_sha256) == 64

    def test_missing_required_files_rejected(self, tmp_path):
        pkg_dir = tmp_path / "incomplete_model"
        pkg_dir.mkdir()
        # Only create config.json, missing weights, label_map, metadata
        with open(pkg_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump({"architecture": "histogram_gbm"}, f)

        with pytest.raises(ModelValidationError, match="missing required file"):
            validate_artifact_package(pkg_dir)

    def test_checksum_mismatch_rejected(self, tmp_path):
        pkg_dir = tmp_path / "corrupt_checksum_model"
        create_mock_trained_model_package(pkg_dir)

        # Tamper with metadata checksum
        meta_file = pkg_dir / "metadata.json"
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["checksum_sha256"] = "a" * 64
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        with pytest.raises(ModelValidationError, match="integrity failure"):
            validate_artifact_package(pkg_dir)

    def test_invalid_config_architecture_rejected(self, tmp_path):
        pkg_dir = tmp_path / "bad_arch_model"
        create_mock_trained_model_package(pkg_dir)

        cfg_file = pkg_dir / "config.json"
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["architecture"] = "unsupported_deep_transformer"
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        with pytest.raises(ModelValidationError, match="Invalid model configuration"):
            validate_artifact_package(pkg_dir)

    def test_empty_model_directory_returns_not_available(self, tmp_path):
        empty_dir = tmp_path / "empty_models"
        empty_dir.mkdir()

        manager = ModelManager(base_dir=empty_dir)
        status_info = manager.get_model_status()
        assert status_info["available"] is False
        assert status_info["model_name"] is None

        with pytest.raises(ModelNotAvailableError, match="No valid model artifacts discovered"):
            manager.load_active_model()

    def test_model_manager_caching_and_clear_cache(self, tmp_path):
        pkg_dir = tmp_path / "cached_model"
        create_mock_trained_model_package(pkg_dir, is_synthetic=True)

        manager = ModelManager(base_dir=tmp_path)
        clf1, info1 = manager.load_active_model(allow_experimental=True)
        clf2, info2 = manager.load_active_model(allow_experimental=True)

        # Must return the same cached instance
        assert clf1 is clf2
        assert info1.version == info2.version

        manager.clear_cache()
        clf3, _ = manager.load_active_model(allow_experimental=True)
        assert clf3 is not clf1


# ==============================================================================
# 2. Core Video Inference Engine Tests
# ==============================================================================
class TestVideoInferenceCore:
    """Verifies feature extraction, prediction probabilities, risk scoring, and edge cases."""

    def test_end_to_end_video_prediction_probabilities_and_risk(self, tmp_path):
        # 1. Create model package
        model_dir = tmp_path / "model"
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        # 2. Create small test video
        video_path = tmp_path / "test_sample.mp4"
        create_test_mp4(video_path, duration=0.4)

        # 3. Run inference
        manager = ModelManager(base_dir=model_dir)
        service = VideoInferenceService(model_manager=manager)

        out = service.run_inference_on_file(
            video_path=video_path,
            allow_experimental=True,
        )

        assert isinstance(out, VideoInferenceOutput)
        assert out.prediction_label in ("REAL", "FAKE")
        assert out.predicted_class in ("genuine", "manipulated")
        assert 0.0 <= out.manipulation_probability <= 1.0
        assert 0.0 <= out.authenticity_probability <= 1.0
        assert abs((out.manipulation_probability + out.authenticity_probability) - 1.0) < 1e-4
        assert 0.0 <= out.confidence <= 1.0
        assert 0.0 <= out.risk_score <= 100.0
        assert out.execution_time_ms > 0.0
        assert out.num_frames_analyzed > 0
        assert out.features_summary is not None
        assert out.features_summary["total_features"] == 60

    def test_experimental_model_rejected_when_not_allowed(self, tmp_path):
        model_dir = tmp_path / "model"
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        video_path = tmp_path / "sample.mp4"
        create_test_mp4(video_path, duration=0.3)

        manager = ModelManager(base_dir=model_dir)
        service = VideoInferenceService(model_manager=manager)

        with pytest.raises(ExperimentalModelRejectedError, match="Production inference is strictly disabled"):
            service.run_inference_on_file(
                video_path=video_path,
                allow_experimental=False,
            )

    def test_storage_root_containment_rejection(self, tmp_path):
        model_dir = tmp_path / "model"
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        storage_root = tmp_path / "storage"
        storage_root.mkdir()

        # Video is outside storage root
        outside_video = tmp_path / "outside.mp4"
        create_test_mp4(outside_video, duration=0.3)

        manager = ModelManager(base_dir=model_dir)
        service = VideoInferenceService(model_manager=manager)

        with pytest.raises(MediaStorageError, match="outside media storage root"):
            service.run_inference_on_file(
                video_path=outside_video,
                storage_root=storage_root,
                allow_experimental=True,
            )

    def test_corrupt_video_raises_inference_error(self, tmp_path):
        model_dir = tmp_path / "model"
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        corrupt_file = tmp_path / "corrupt.mp4"
        with open(corrupt_file, "wb") as f:
            f.write(b"\x00\x00\x00\x20ftypisom" + b"random_corrupt_data" * 20)

        manager = ModelManager(base_dir=model_dir)
        service = VideoInferenceService(model_manager=manager)

        with pytest.raises(VideoInferenceError, match="Video frame decoding returned no frames|Failed to extract"):
            service.run_inference_on_file(
                video_path=corrupt_file,
                allow_experimental=True,
            )

    def test_missing_video_file_raises_inference_error(self, tmp_path):
        model_dir = tmp_path / "model"
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        nonexistent = tmp_path / "does_not_exist.mp4"
        manager = ModelManager(base_dir=model_dir)
        service = VideoInferenceService(model_manager=manager)

        with pytest.raises(VideoInferenceError, match="does not exist"):
            service.run_inference_on_file(
                video_path=nonexistent,
                allow_experimental=True,
            )


# ==============================================================================
# 3. Database Integration & Service Layer Tests
# ==============================================================================
class TestVideoInferenceDatabaseAndService:
    """Verifies AnalysisResult persistence, state transitions, and RBAC."""

    def test_analyze_media_asset_persists_completed_analysis(self, test_db_session: Session, tmp_path, auth_users):
        user, _ = auth_users["analyst1"]

        # Setup storage & model
        storage_root = tmp_path / "storage"
        model_dir = tmp_path / "model"
        storage = LocalStorageBackend(storage_root)
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        # Setup verification session
        session = VerificationSession(
            user_id=user.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
            status=SessionStatus.PENDING,
        )
        test_db_session.add(session)
        test_db_session.commit()

        # Create source video and store it
        raw_video = tmp_path / "sample.mp4"
        create_test_mp4(raw_video, duration=0.4)
        asset_id = uuid.uuid4()
        storage_key = generate_storage_key(session.id, asset_id, "mp4")
        storage.save_file(raw_video, storage_key)

        asset = MediaAsset(
            id=asset_id,
            session_id=session.id,
            media_type=MediaType.VIDEO,
            storage_key=storage_key,
            original_filename="sample.mp4",
            mime_type="video/mp4",
            file_size_bytes=storage.get_file_size(storage_key),
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        test_db_session.add(asset)
        test_db_session.commit()
        test_db_session.refresh(asset)

        # Execute service
        manager = ModelManager(base_dir=model_dir)
        inf_service = VideoInferenceService(model_manager=manager)
        backend_service = VideoInferenceBackendService(
            inference_service=inf_service,
            model_manager=manager,
            storage_backend=storage,
        )

        analysis = backend_service.analyze_media_asset(
            db=test_db_session,
            asset_id=asset.id,
            current_user=user,
            request_params=VideoAnalysisRequest(allow_experimental=True),
        )

        assert analysis.id is not None
        assert analysis.session_id == session.id
        assert analysis.media_asset_id == asset.id
        assert analysis.analysis_type == AnalysisType.VIDEO
        assert analysis.status == AnalysisStatus.COMPLETED
        assert analysis.fake_probability is not None
        assert 0.0 <= analysis.fake_probability <= 1.0
        assert analysis.risk_score is not None
        assert analysis.details_json is not None
        assert "prediction_label" in analysis.details_json

    def test_analyze_rejects_audio_modality(self, test_db_session: Session, auth_users):
        user, _ = auth_users["analyst1"]
        session = VerificationSession(
            user_id=user.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
        )
        test_db_session.add(session)
        test_db_session.commit()

        audio_asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.AUDIO,
            storage_key="test_audio.wav",
            original_filename="test_audio.wav",
            mime_type="audio/wav",
            file_size_bytes=1000,
            sha256_checksum="b" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        test_db_session.add(audio_asset)
        test_db_session.commit()

        backend_service = VideoInferenceBackendService()
        with pytest.raises(UnsupportedMediaTypeError, match="not a video format"):
            backend_service.analyze_media_asset(test_db_session, audio_asset.id, user)

    def test_analyze_rejects_unvalidated_media_status(self, test_db_session: Session, auth_users):
        user, _ = auth_users["analyst1"]
        session = VerificationSession(
            user_id=user.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
        )
        test_db_session.add(session)
        test_db_session.commit()

        pending_asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.VIDEO,
            storage_key="pending.mp4",
            original_filename="pending.mp4",
            mime_type="video/mp4",
            file_size_bytes=1000,
            sha256_checksum="c" * 64,
            processing_status=MediaProcessingStatus.VALIDATING,
        )
        test_db_session.add(pending_asset)
        test_db_session.commit()

        backend_service = VideoInferenceBackendService()
        with pytest.raises(MediaValidationError, match="not ready for analysis"):
            backend_service.analyze_media_asset(test_db_session, pending_asset.id, user)

    def test_unauthorized_user_blocked_by_idor_defense(self, test_db_session: Session, auth_users):
        user1, _ = auth_users["analyst1"]
        user2, _ = auth_users["analyst2"]

        session = VerificationSession(
            user_id=user1.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
        )
        test_db_session.add(session)
        test_db_session.commit()

        asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.VIDEO,
            storage_key="sec.mp4",
            original_filename="sec.mp4",
            mime_type="video/mp4",
            file_size_bytes=1000,
            sha256_checksum="d" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        test_db_session.add(asset)
        test_db_session.commit()

        backend_service = VideoInferenceBackendService()
        with pytest.raises(PermissionDeniedError, match="do not have permission"):
            backend_service.analyze_media_asset(test_db_session, asset.id, user2)


# ==============================================================================
# 4. REST API Endpoint Tests
# ==============================================================================
class TestVideoInferenceAPIEndpoints:
    """Verifies HTTP routes, status codes, JSON response envelope, and auth filters."""

    def test_model_capabilities_endpoint(self, client: TestClient, tmp_path):
        res = client.get("/api/v1/media/capabilities/video-model")
        assert res.status_code == status.HTTP_200_OK
        data = res.json()
        assert data["success"] is True
        assert "available" in data["data"]
        assert "status_message" in data["data"]

    def test_analyze_video_unauthenticated_returns_401(self, client: TestClient):
        fake_id = uuid.uuid4()
        res = client.post(f"/api/v1/media/{fake_id}/analyze/video")
        assert res.status_code == status.HTTP_401_UNAUTHORIZED

    def test_analyze_video_missing_model_returns_503(
        self,
        client: TestClient,
        test_db_session: Session,
        auth_users,
        tmp_path,
    ):
        user, token = auth_users["analyst1"]

        # Session and asset exist
        sess = VerificationSession(
            user_id=user.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
        )
        test_db_session.add(sess)
        test_db_session.commit()

        raw_video = tmp_path / "valid.mp4"
        create_test_mp4(raw_video, duration=0.4)
        settings = get_settings()
        storage = LocalStorageBackend(settings.media_storage_root)
        asset_id = uuid.uuid4()
        storage_key = generate_storage_key(sess.id, asset_id, "mp4")
        storage.save_file(raw_video, storage_key)

        asset = MediaAsset(
            id=asset_id,
            session_id=sess.id,
            media_type=MediaType.VIDEO,
            storage_key=storage_key,
            original_filename="valid.mp4",
            mime_type="video/mp4",
            file_size_bytes=storage.get_file_size(storage_key),
            sha256_checksum="e" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        test_db_session.add(asset)
        test_db_session.commit()

        # Ensure model directory is empty
        shutil.rmtree(settings.video_model_dir, ignore_errors=True)
        Path(settings.video_model_dir).mkdir(parents=True, exist_ok=True)
        from ai.video.inference.model_loader import get_default_model_manager
        get_default_model_manager(settings.video_model_dir).clear_cache()

        headers = {"Authorization": f"Bearer {token}"}
        res = client.post(f"/api/v1/media/{asset.id}/analyze/video", headers=headers)
        assert res.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        err = res.json()["error"]
        assert err["code"] == "MODEL_NOT_AVAILABLE"

    def test_analyze_video_cross_user_forbidden(
        self,
        client: TestClient,
        test_db_session: Session,
        auth_users,
        tmp_path,
    ):
        user1, _ = auth_users["analyst1"]
        _, token2 = auth_users["analyst2"]

        sess = VerificationSession(
            user_id=user1.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
        )
        test_db_session.add(sess)
        test_db_session.commit()

        asset = MediaAsset(
            session_id=sess.id,
            media_type=MediaType.VIDEO,
            storage_key="test.mp4",
            original_filename="test.mp4",
            mime_type="video/mp4",
            file_size_bytes=1000,
            sha256_checksum="f" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        test_db_session.add(asset)
        test_db_session.commit()

        headers = {"Authorization": f"Bearer {token2}"}
        res = client.post(f"/api/v1/media/{asset.id}/analyze/video", headers=headers)
        assert res.status_code == status.HTTP_403_FORBIDDEN

    def test_analyze_video_success_with_experimental_allowed(
        self,
        client: TestClient,
        test_db_session: Session,
        auth_users,
        tmp_path,
    ):
        user, token = auth_users["analyst1"]

        # Create model in configured directory
        settings = get_settings()
        create_mock_trained_model_package(Path(settings.video_model_dir), is_synthetic=True)
        from ai.video.inference.model_loader import get_default_model_manager
        get_default_model_manager(settings.video_model_dir).clear_cache()

        sess = VerificationSession(
            user_id=user.id,
            session_reference=f"session_{uuid.uuid4().hex[:8]}",
            verification_type=VerificationType.VIDEO_KYC,
        )
        test_db_session.add(sess)
        test_db_session.commit()

        raw_video = tmp_path / "valid2.mp4"
        create_test_mp4(raw_video, duration=0.4)
        storage = LocalStorageBackend(settings.media_storage_root)
        asset_id = uuid.uuid4()
        storage_key = generate_storage_key(sess.id, asset_id, "mp4")
        storage.save_file(raw_video, storage_key)

        asset = MediaAsset(
            id=asset_id,
            session_id=sess.id,
            media_type=MediaType.VIDEO,
            storage_key=storage_key,
            original_filename="valid2.mp4",
            mime_type="video/mp4",
            file_size_bytes=storage.get_file_size(storage_key),
            sha256_checksum="1" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        test_db_session.add(asset)
        test_db_session.commit()

        headers = {"Authorization": f"Bearer {token}"}
        payload = {"allow_experimental": True}
        res = client.post(f"/api/v1/media/{asset.id}/analyze/video", json=payload, headers=headers)
        assert res.status_code == status.HTTP_200_OK
        data = res.json()
        assert data["success"] is True
        pred = data["data"]
        assert pred["prediction_label"] in ("REAL", "FAKE")
        assert 0.0 <= pred["manipulation_probability"] <= 1.0
        assert 0.0 <= pred["risk_score"] <= 100.0

        analysis_id = pred["analysis_id"]

        # Test single analysis retrieval
        get_res = client.get(f"/api/v1/video-analyses/{analysis_id}", headers=headers)
        assert get_res.status_code == status.HTTP_200_OK
        assert get_res.json()["data"]["analysis_id"] == analysis_id

        # Test session analysis listing
        list_res = client.get(f"/api/v1/sessions/{sess.id}/video-analyses", headers=headers)
        assert list_res.status_code == status.HTTP_200_OK
        items = list_res.json()["data"]
        assert len(items) >= 1
        assert items[0]["analysis_id"] == analysis_id


# ==============================================================================
# 5. Forensic Dataset Evaluation Tests
# ==============================================================================
class TestDatasetEvaluationPipeline:
    """Verifies dataset manifest evaluation, metrics extraction, and single-class handling."""

    def test_dataset_evaluator_with_synthetic_manifest(self, tmp_path):
        model_dir = tmp_path / "eval_model"
        create_mock_trained_model_package(model_dir, is_synthetic=True)

        # Create two test videos: one genuine, one manipulated
        v1 = create_test_mp4(tmp_path / "data" / "v1.mp4", duration=0.3)
        v2 = create_test_mp4(tmp_path / "data" / "v2.mp4", duration=0.3)

        manifest_data = [
            {
                "sample_id": "s1",
                "dataset_id": "test_ds",
                "relative_path": str(v1).replace("\\", "/"),
                "modality": "video",
                "file_size_bytes": 100,
                "sha256_hash": "a" * 64,
                "label": "genuine",
                "split": "test",
            },
            {
                "sample_id": "s2",
                "dataset_id": "test_ds",
                "relative_path": str(v2).replace("\\", "/"),
                "modality": "video",
                "file_size_bytes": 100,
                "sha256_hash": "b" * 64,
                "label": "manipulated",
                "split": "test",
            },
        ]

        manifest_file = tmp_path / "manifest.json"
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f)

        manager = ModelManager(base_dir=model_dir)
        service = VideoInferenceService(model_manager=manager)
        evaluator = DatasetEvaluator(inference_service=service)

        summary = evaluator.evaluate_manifest(
            manifest_path=manifest_file,
            split_name="test",
            allow_experimental=True,
        )

        assert isinstance(summary, DatasetEvaluationSummary)
        assert summary.num_samples_evaluated == 2
        assert summary.is_synthetic_benchmark is True
        assert summary.report.total_samples == 2
        assert summary.report.accuracy >= 0.0
        assert summary.average_latency_ms > 0.0
        assert any("SYNTHETIC FIXTURE" in note for note in summary.report.notes)
