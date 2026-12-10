"""Comprehensive automated test suite for Step 12: Audio Inference and Evaluation API.

Covers:
1. Audio Model Artifact Discovery, Containment & Checksum Caching:
   - Discovery and SHA-256 verification before loading.
   - Path traversal rejection and checksum mismatch rejection.
   - Cache hit & checksum-change invalidation.
   - Strict rejection of synthetic/experimental models when allow_experimental is False.
2. Core Audio Inference Engine:
   - Deterministic inference using Step 11 AudioFeatureExtractor and AudioDeepfakeClassifier.
   - Corrupt, empty, silent, and missing audio handling.
   - Storage root containment enforcement.
3. Database Persistence & Service Layer:
   - Immutable AnalysisResult persistence (AnalysisType.AUDIO, COMPLETED/FAILED).
   - Non-overwrite guarantee across repeated analyses.
   - Ownership & RBAC enforcement, modality checks, and processing status checks.
   - Transaction rollback on DB failure.
4. REST API Endpoints:
   - GET /api/v1/media/capabilities/audio-model
   - POST /api/v1/media/{asset_id}/analyze/audio
   - GET /api/v1/audio-analyses/{analysis_id}
   - GET /api/v1/sessions/{session_id}/audio-analyses
   - POST /api/v1/audio-evaluations
   - Unauthenticated (401), IDOR/Role forbidden (403), missing model (503), experimental rejected (400),
     path traversal rejection (422), safe error envelopes without filesystem path leaks.
"""

from __future__ import annotations

import json
import math
import struct
import uuid
import wave
from pathlib import Path
from typing import Dict, Generator, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ai.audio.data.audio_metadata import AudioDatasetManifest, AudioSampleMetadata, save_manifest
from ai.audio.data.audio_splitter import AudioDatasetSplitter, AudioSplitPlan
from ai.audio.data.audio_validator import compute_audio_sha256
from ai.audio.evaluation.dataset_evaluator import AudioDatasetEvaluator, resolve_registered_manifest
from ai.audio.inference.model_loader import (
    AudioModelManager,
    discover_audio_model_artifacts,
    inspect_audio_artifact_metadata,
)
from ai.audio.inference.service import AudioInferenceService
from ai.audio.preprocessing.feature_extractor import AudioFeatureConfig
from ai.audio.training.model import AudioDeepfakeClassifier, AudioModelConfig
from backend.core.config import get_settings
from backend.core.exceptions import (
    AudioInferenceError,
    ExperimentalModelRejectedError,
    MediaStorageError,
    ModelNotAvailableError,
    ModelValidationError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
)
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.services.audio_inference import AudioInferenceBackendService
from backend.services.storage import LocalStorageBackend


# ==============================================================================
# Helpers & Synthetic Fixtures
# ==============================================================================
def create_synthetic_wav(
    filepath: Path,
    freq: float = 440.0,
    duration_s: float = 0.6,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> Path:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(duration_s * sample_rate))
    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            frames.extend(struct.pack("<h", max(-32768, min(32767, val))))
        wf.writeframes(frames)
    return filepath


def create_synthetic_audio_model(
    target_dir: Path,
    version: str = "1.0.0",
    is_synthetic: bool = True,
    is_production_approved: bool = False,
) -> Path:
    """Train and save a tiny synthetic AudioDeepfakeClassifier for Step 12 tests."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(12, 120)).astype(np.float32)
    y = np.array([0, 1] * 6, dtype=np.int32)
    feat_cfg = AudioFeatureConfig(feature_type="lfcc", random_seed=42)
    model_cfg = AudioModelConfig(
        architecture="logistic",
        feature_config=feat_cfg.to_dict(),
        random_seed=42,
        model_version=version,
    )
    clf = AudioDeepfakeClassifier(model_cfg)
    clf.fit(X, y, feature_names=[f"f_{i}" for i in range(120)])
    return clf.save(
        target_dir,
        is_synthetic=is_synthetic,
        is_production_approved=is_production_approved,
    )


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Dict[str, object], None, None]:
    """Set up isolated SQLite DB, media storage, audio model dir, and TestClient."""
    db_path = tmp_path / "test_step12.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    media_root = tmp_path / "storage" / "media"
    model_root = tmp_path / "models" / "audio"
    manifests_root = tmp_path / "datasets" / "manifests"
    media_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)
    manifests_root.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("MEDIA_STORAGE_ROOT", str(media_root))
    monkeypatch.setenv("AUDIO_MODEL_DIR", str(model_root))
    monkeypatch.setenv("DATASET_MANIFESTS_DIR", str(manifests_root))
    monkeypatch.setenv("ALLOW_EXPERIMENTAL_INFERENCE", "true")
    get_settings.cache_clear()

    # Reset singleton manager so it picks up tmp model_root
    import ai.audio.inference.model_loader as ml_mod
    ml_mod._default_audio_manager = None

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
            email="analyst_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        user_b = User(
            email="analyst_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        officer = User(
            email="officer@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.OFFICER,
            is_active=True,
        )
        db.add_all([user_a, user_b, officer])
        db.commit()
        db.refresh(user_a)
        db.refresh(user_b)
        db.refresh(officer)

        sess_a = VerificationSession(
            user_id=user_a.id,
            session_reference="KYC-AUD-001",
            verification_type=VerificationType.VIDEO_KYC,
        )
        db.add(sess_a)
        db.commit()
        db.refresh(sess_a)

        storage = LocalStorageBackend(media_root)
        wav_tmp = create_synthetic_wav(tmp_path / "temp_upload.wav", freq=440.0, duration_s=0.6)
        storage_key_a = f"sessions/{sess_a.id}/audio_valid.wav"
        storage.save_file(wav_tmp, storage_key_a)

        asset_a = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.AUDIO,
            storage_key=storage_key_a,
            original_filename="voice.wav",
            mime_type="audio/wav",
            file_size_bytes=storage.get_file_size(storage_key_a),
            sha256_checksum=compute_audio_sha256(storage.get_absolute_path(storage_key_a)),
            processing_status=MediaProcessingStatus.READY,
        )
        db.add(asset_a)
        db.commit()
        db.refresh(asset_a)

        tok_a, _, _ = create_access_token(subject=str(user_a.id), custom_claims={"role": user_a.role.value})
        tok_b, _, _ = create_access_token(subject=str(user_b.id), custom_claims={"role": user_b.role.value})
        tok_off, _, _ = create_access_token(subject=str(officer.id), custom_claims={"role": officer.role.value})

        yield {
            "client": client,
            "db": db,
            "SessionLocal": TestingSessionLocal,
            "tmp_path": tmp_path,
            "media_root": media_root,
            "model_root": model_root,
            "manifests_root": manifests_root,
            "storage": storage,
            "user_a": user_a,
            "user_b": user_b,
            "officer": officer,
            "sess_a": sess_a,
            "asset_a": asset_a,
            "headers_a": {"Authorization": f"Bearer {tok_a}"},
            "headers_b": {"Authorization": f"Bearer {tok_b}"},
            "headers_officer": {"Authorization": f"Bearer {tok_off}"},
        }
    finally:
        db.close()
        engine.dispose()
        ml_mod._default_audio_manager = None
        get_settings.cache_clear()


# ==============================================================================
# 1. Model Loader, Containment, Checksum & Cache Invalidation
# ==============================================================================
class TestAudioModelLoaderSecurity:
    def test_missing_model_raises_model_not_available(self, tmp_path: Path):
        mgr = AudioModelManager(tmp_path / "empty_models")
        with pytest.raises(ModelNotAvailableError):
            mgr.load_active_model(allow_experimental=False)

    def test_synthetic_model_rejected_when_allow_experimental_false(self, tmp_path: Path):
        model_root = tmp_path / "models"
        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )
        mgr = AudioModelManager(model_root)
        with pytest.raises(ExperimentalModelRejectedError):
            mgr.load_active_model(allow_experimental=False)

        clf, info = mgr.load_active_model(allow_experimental=True)
        assert clf.is_fitted is True
        assert info.is_synthetic is True
        assert info.is_production_approved is False

    def test_checksum_mismatch_rejected(self, tmp_path: Path):
        model_root = tmp_path / "models"
        pkg = create_synthetic_audio_model(model_root / "v_1.0.0_logistic", is_synthetic=True)
        meta_p = pkg / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["checksum_sha256"] = "0" * 64
        meta_p.write_text(json.dumps(meta), encoding="utf-8")

        with pytest.raises(ModelValidationError, match="SHA-256 mismatch"):
            inspect_audio_artifact_metadata(pkg, trusted_root=model_root)

    def test_path_traversal_rejected_by_artifact_inspector(self, tmp_path: Path):
        model_root = tmp_path / "models"
        outside = create_synthetic_audio_model(tmp_path / "outside_model")
        model_root.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ModelValidationError, match="path traversal detected"):
            inspect_audio_artifact_metadata(outside, trusted_root=model_root)

    def test_cache_invalidates_when_model_checksum_changes(self, tmp_path: Path):
        model_root = tmp_path / "models"
        pkg = create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            version="1.0.0",
            is_synthetic=True,
        )
        mgr = AudioModelManager(model_root)
        clf1, info1 = mgr.load_active_model(allow_experimental=True)
        clf2, info2 = mgr.load_active_model(allow_experimental=True)
        assert clf1 is clf2  # Cached hit

        # Re-save a new model at same path with different weights -> new checksum
        rng = np.random.default_rng(999)
        X_new = rng.normal(loc=2.0, size=(12, 120)).astype(np.float32)
        y_new = np.array([0, 1] * 6, dtype=np.int32)
        new_clf = AudioDeepfakeClassifier(AudioModelConfig(architecture="logistic", model_version="1.0.0"))
        new_clf.fit(X_new, y_new, feature_names=[f"f_{i}" for i in range(120)])
        new_clf.save(pkg, is_synthetic=True)

        clf3, info3 = mgr.load_active_model(allow_experimental=True)
        assert info3.checksum_sha256 != info1.checksum_sha256
        assert clf3 is not clf1


# ==============================================================================
# 2. Core Audio Inference Service
# ==============================================================================
class TestAudioInferenceCore:
    def test_deterministic_inference_on_synthetic_model(self, tmp_path: Path):
        model_root = tmp_path / "models"
        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )
        wav_p = create_synthetic_wav(tmp_path / "sample.wav", freq=440.0, duration_s=0.6)
        mgr = AudioModelManager(model_root)
        svc = AudioInferenceService(model_manager=mgr)

        out1 = svc.run_inference_on_file(wav_p, storage_root=tmp_path, allow_experimental=True)
        out2 = svc.run_inference_on_file(wav_p, storage_root=tmp_path, allow_experimental=True)

        assert out1.prediction_label in ("REAL", "FAKE")
        assert out1.spoof_probability == out2.spoof_probability
        assert out1.is_synthetic is True
        assert out1.is_calibrated is False
        assert out1.is_production_approved is False

    def test_silent_and_corrupt_audio_handling(self, tmp_path: Path):
        model_root = tmp_path / "models"
        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )
        svc = AudioInferenceService(model_manager=AudioModelManager(model_root))

        silent_wav = create_synthetic_wav(tmp_path / "silent.wav", amplitude=0.0, duration_s=0.6)
        out_silent = svc.run_inference_on_file(silent_wav, allow_experimental=True)
        assert out_silent.is_silent is True

        corrupt_wav = tmp_path / "corrupt.wav"
        corrupt_wav.write_bytes(b"BAD_AUDIO_BYTES")
        with pytest.raises(AudioInferenceError):
            svc.run_inference_on_file(corrupt_wav, allow_experimental=True)

    def test_storage_escape_rejected(self, tmp_path: Path):
        storage_root = tmp_path / "safe_storage"
        storage_root.mkdir()
        outside_wav = create_synthetic_wav(tmp_path / "outside.wav")
        svc = AudioInferenceService(model_manager=AudioModelManager(tmp_path / "models"))
        with pytest.raises(MediaStorageError, match="traversal"):
            svc.run_inference_on_file(outside_wav, storage_root=storage_root, allow_experimental=True)


# ==============================================================================
# 3. REST API, Persistence, RBAC & Evaluation Endpoints
# ==============================================================================
class TestAudioInferenceAPI:
    def test_capabilities_endpoint_when_missing_and_present(self, isolated_env: Dict[str, object]):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        model_root: Path = isolated_env["model_root"]  # type: ignore[assignment]

        res1 = client.get("/api/v1/media/capabilities/audio-model")
        assert res1.status_code == 200
        assert res1.json()["data"]["available"] is False

        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )
        res2 = client.get("/api/v1/media/capabilities/audio-model")
        assert res2.status_code == 200
        data2 = res2.json()["data"]
        assert data2["available"] is True
        assert data2["is_synthetic"] is True
        assert data2["is_production_approved"] is False
        assert data2["is_calibrated"] is False

    def test_analyze_audio_requires_auth_and_enforces_model_availability(self, isolated_env: Dict[str, object]):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        asset_a: MediaAsset = isolated_env["asset_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_env["headers_a"]  # type: ignore[assignment]

        res_unauth = client.post(f"/api/v1/media/{asset_a.id}/analyze/audio")
        assert res_unauth.status_code == 401

        res_missing = client.post(f"/api/v1/media/{asset_a.id}/analyze/audio", headers=headers_a)
        assert res_missing.status_code == 503
        assert res_missing.json()["error"]["code"] == "MODEL_NOT_AVAILABLE"

    def test_analyze_audio_synthetic_success_persistence_and_non_overwrite(self, isolated_env: Dict[str, object]):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        db: Session = isolated_env["db"]  # type: ignore[assignment]
        model_root: Path = isolated_env["model_root"]  # type: ignore[assignment]
        asset_a: MediaAsset = isolated_env["asset_a"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_env["headers_a"]  # type: ignore[assignment]

        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )

        # Reject when allow_experimental is False
        res_rej = client.post(
            f"/api/v1/media/{asset_a.id}/analyze/audio",
            json={"allow_experimental": False},
            headers=headers_a,
        )
        assert res_rej.status_code == 400
        assert res_rej.json()["error"]["code"] == "EXPERIMENTAL_MODEL_REJECTED"

        # Succeed when allow_experimental is True
        res1 = client.post(
            f"/api/v1/media/{asset_a.id}/analyze/audio",
            json={"allow_experimental": True, "model_path": "../../etc/passwd"},  # arbitrary path ignored
            headers=headers_a,
        )
        assert res1.status_code == 200
        d1 = res1.json()["data"]
        assert d1["modality"] == "audio"
        assert d1["media_asset_id"] == str(asset_a.id)
        assert d1["prediction"] in ("REAL", "FAKE")
        assert 0.0 <= d1["spoof_probability"] <= 1.0
        assert d1["is_synthetic"] is True
        assert d1["is_experimental"] is True
        assert d1["is_calibrated"] is False
        assert d1["is_production_approved"] is False
        assert d1["analysis_status"] == "completed"
        assert len(d1["model_checksum"]) == 64
        assert "disclaimer" in d1

        # Second run creates a new immutable AnalysisResult (does not overwrite)
        res2 = client.post(
            f"/api/v1/media/{asset_a.id}/analyze/audio",
            json={"allow_experimental": True},
            headers=headers_a,
        )
        assert res2.status_code == 200
        assert res2.json()["data"]["analysis_id"] != d1["analysis_id"]

        rows = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.session_id == sess_a.id,
                AnalysisResult.analysis_type == AnalysisType.AUDIO,
            )
        ).scalars().all()
        assert len(rows) == 2

    def test_idor_ownership_and_retrieval_endpoints(self, isolated_env: Dict[str, object]):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        model_root: Path = isolated_env["model_root"]  # type: ignore[assignment]
        asset_a: MediaAsset = isolated_env["asset_a"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_env["headers_a"]  # type: ignore[assignment]
        headers_b: Dict[str, str] = isolated_env["headers_b"]  # type: ignore[assignment]
        headers_officer: Dict[str, str] = isolated_env["headers_officer"]  # type: ignore[assignment]

        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )

        # User B cannot analyze User A's asset
        res_idor = client.post(
            f"/api/v1/media/{asset_a.id}/analyze/audio",
            json={"allow_experimental": True},
            headers=headers_b,
        )
        assert res_idor.status_code == 403

        # User A creates an analysis
        res_ok = client.post(
            f"/api/v1/media/{asset_a.id}/analyze/audio",
            json={"allow_experimental": True},
            headers=headers_a,
        )
        analysis_id = res_ok.json()["data"]["analysis_id"]

        # User B cannot retrieve User A's analysis or list User A's session analyses
        assert client.get(f"/api/v1/audio-analyses/{analysis_id}", headers=headers_b).status_code == 403
        assert client.get(f"/api/v1/sessions/{sess_a.id}/audio-analyses", headers=headers_b).status_code == 403

        # Owner & Officer can retrieve
        assert client.get(f"/api/v1/audio-analyses/{analysis_id}", headers=headers_a).status_code == 200
        assert client.get(f"/api/v1/audio-analyses/{analysis_id}", headers=headers_officer).status_code == 200
        res_list = client.get(f"/api/v1/sessions/{sess_a.id}/audio-analyses", headers=headers_a)
        assert res_list.status_code == 200
        assert len(res_list.json()["data"]) == 1

    def test_corrupt_and_empty_audio_persist_failed_analysis_without_path_leaks(
        self, isolated_env: Dict[str, object]
    ):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        db: Session = isolated_env["db"]  # type: ignore[assignment]
        tmp_path: Path = isolated_env["tmp_path"]  # type: ignore[assignment]
        model_root: Path = isolated_env["model_root"]  # type: ignore[assignment]
        storage: LocalStorageBackend = isolated_env["storage"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_env["headers_a"]  # type: ignore[assignment]

        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )

        # Create empty 0-byte audio asset
        empty_tmp = tmp_path / "empty.wav"
        empty_tmp.write_bytes(b"")
        key_empty = f"sessions/{sess_a.id}/empty_audio.wav"
        storage.save_file(empty_tmp, key_empty)
        empty_asset = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.AUDIO,
            storage_key=key_empty,
            original_filename="empty.wav",
            mime_type="audio/wav",
            file_size_bytes=0,
            sha256_checksum="0" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add(empty_asset)
        db.commit()
        db.refresh(empty_asset)

        res = client.post(
            f"/api/v1/media/{empty_asset.id}/analyze/audio",
            json={"allow_experimental": True},
            headers=headers_a,
        )
        assert res.status_code == 422
        err_body = res.json()["error"]
        assert err_body["code"] == "AUDIO_INFERENCE_ERROR"
        # Ensure no internal filesystem path is leaked
        assert str(tmp_path) not in err_body["message"]

        failed_row = db.execute(
            select(AnalysisResult).where(
                AnalysisResult.media_asset_id == empty_asset.id,
                AnalysisResult.analysis_type == AnalysisType.AUDIO,
            )
        ).scalar_one()
        assert failed_row.status == AnalysisStatus.FAILED
        assert failed_row.details_json["error_code"] == "AUDIO_INFERENCE_ERROR"

    def test_video_asset_rejected_by_audio_endpoint(self, isolated_env: Dict[str, object]):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        db: Session = isolated_env["db"]  # type: ignore[assignment]
        sess_a: VerificationSession = isolated_env["sess_a"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_env["headers_a"]  # type: ignore[assignment]

        vid_asset = MediaAsset(
            session_id=sess_a.id,
            media_type=MediaType.VIDEO,
            storage_key=f"sessions/{sess_a.id}/vid.mp4",
            original_filename="vid.mp4",
            mime_type="video/mp4",
            file_size_bytes=1024,
            sha256_checksum="1" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add(vid_asset)
        db.commit()
        db.refresh(vid_asset)

        res = client.post(
            f"/api/v1/media/{vid_asset.id}/analyze/audio",
            json={"allow_experimental": True},
            headers=headers_a,
        )
        assert res.status_code == 415
        assert res.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

    def test_evaluation_endpoint_authorization_and_manifest_isolation(self, isolated_env: Dict[str, object]):
        client: TestClient = isolated_env["client"]  # type: ignore[assignment]
        tmp_path: Path = isolated_env["tmp_path"]  # type: ignore[assignment]
        model_root: Path = isolated_env["model_root"]  # type: ignore[assignment]
        manifests_root: Path = isolated_env["manifests_root"]  # type: ignore[assignment]
        headers_a: Dict[str, str] = isolated_env["headers_a"]  # type: ignore[assignment]
        headers_officer: Dict[str, str] = isolated_env["headers_officer"]  # type: ignore[assignment]

        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )

        # Analyst cannot call evaluation endpoint
        res_unauth_role = client.post(
            "/api/v1/audio-evaluations",
            json={"dataset_id": "syn_eval_ds", "split_name": "test", "allow_experimental": True},
            headers=headers_a,
        )
        assert res_unauth_role.status_code == 403

        # Path traversal in dataset_id rejected by schema validation (422)
        res_trav = client.post(
            "/api/v1/audio-evaluations",
            json={"dataset_id": "../../secret", "split_name": "test"},
            headers=headers_officer,
        )
        assert res_trav.status_code == 422

        # Create registered synthetic manifest and run evaluation via service with tmp dataset_root
        ds_root = tmp_path / "raw_eval"
        samples = []
        for i in range(4):
            spk = f"eval_spk_{i}"
            for lbl, freq in [("genuine", 350.0), ("spoof", 950.0)]:
                wp = create_synthetic_wav(ds_root / spk / f"{spk}_{lbl}.wav", freq=freq)
                samples.append(
                    AudioSampleMetadata(
                        sample_id=f"{spk}_{lbl}",
                        dataset_id="syn_eval_ds",
                        relative_path=str(wp.relative_to(ds_root)).replace("\\", "/"),
                        label=lbl,
                        speaker_id=spk,
                        sample_rate=16000,
                        duration_seconds=0.6,
                        num_channels=1,
                        file_size_bytes=wp.stat().st_size,
                        sha256=compute_audio_sha256(wp),
                    )
                )
        split_res = AudioDatasetSplitter(
            AudioSplitPlan(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, random_seed=42)
        ).split(samples)
        manifest = AudioDatasetManifest(
            dataset_id="syn_eval_ds",
            samples=split_res.train_samples + split_res.val_samples + split_res.test_samples,
            metadata={"is_synthetic": True},
        )
        save_manifest(manifest, manifests_root / "syn_eval_ds_manifest.json")

        db: Session = isolated_env["db"]  # type: ignore[assignment]
        officer: User = isolated_env["officer"]  # type: ignore[assignment]
        svc = AudioInferenceBackendService()
        eval_out = svc.evaluate_registered_dataset(
            db=db,
            current_user=officer,
            request_params=AudioDatasetEvaluator and __import__("backend.schemas.audio_inference", fromlist=["AudioEvaluationRequest"]).AudioEvaluationRequest(
                dataset_id="syn_eval_ds",
                split_name="test",
                allow_experimental=True,
            ),
            manifests_dir=manifests_root,
            dataset_root=ds_root,
        )
        assert eval_out.dataset_id == "syn_eval_ds"
        assert eval_out.is_synthetic_model is True
        assert eval_out.is_synthetic_dataset is True
        assert eval_out.is_calibrated is False
        assert eval_out.is_production_approved is False
        assert eval_out.num_samples_evaluated >= 2

    def test_database_rollback_on_commit_failure(self, isolated_env: Dict[str, object], monkeypatch: pytest.MonkeyPatch):
        db: Session = isolated_env["db"]  # type: ignore[assignment]
        model_root: Path = isolated_env["model_root"]  # type: ignore[assignment]
        asset_a: MediaAsset = isolated_env["asset_a"]  # type: ignore[assignment]
        user_a: User = isolated_env["user_a"]  # type: ignore[assignment]

        create_synthetic_audio_model(
            model_root / "experimental_synthetic" / "v_1.0.0_logistic",
            is_synthetic=True,
        )

        rollback_called = {"flag": False}
        orig_rollback = db.rollback

        def spy_rollback():
            rollback_called["flag"] = True
            return orig_rollback()

        def failing_commit():
            raise RuntimeError("Simulated DB commit failure")

        monkeypatch.setattr(db, "rollback", spy_rollback)
        monkeypatch.setattr(db, "commit", failing_commit)

        svc = AudioInferenceBackendService()
        from backend.schemas.audio_inference import AudioAnalysisRequest
        with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
            svc.analyze_media_asset(
                db=db,
                asset_id=asset_a.id,
                current_user=user_a,
                request_params=AudioAnalysisRequest(allow_experimental=True),
            )
        assert rollback_called["flag"] is True
