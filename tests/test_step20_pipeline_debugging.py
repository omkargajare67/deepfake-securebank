"""Targeted regression tests for AI analysis pipeline debugging (missing models, persistence, fusion, decoding)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Dict, Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ai.audio.preprocessing.feature_extractor import AudioFeatureExtractor, decode_audio_file
from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.schemas import FusionStatus, ModalityInput, ModalityName
from ai.video.preprocessing.frame_extractor import FrameExtractionConfig, VideoFrameExtractor
from backend.core.config import get_settings
from backend.database.base import Base
from backend.database.models.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession, VerificationType
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.security.rate_limit import get_rate_limiter
from backend.services.storage import LocalStorageBackend, generate_storage_key


def _write_synthetic_wav(path: Path, sr: int = 16000, duration_s: float = 0.5) -> None:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_audio_wav_and_ffmpeg_mp3_decoding_and_feature_extraction(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    _write_synthetic_wav(wav_path)
    arr, sr = decode_audio_file(wav_path)
    assert sr == 16000
    assert arr.size > 0

    extractor = AudioFeatureExtractor()
    feats = extractor.extract_features_from_file(wav_path)
    assert feats.feature_vector.ndim == 1
    assert feats.feature_vector.shape[0] == extractor.config.expected_feature_dim

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        mp3_path = tmp_path / "sample.mp3"
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(wav_path), str(mp3_path)],
            check=True,
            timeout=15,
        )
        arr_mp3, sr_mp3 = decode_audio_file(mp3_path)
        assert sr_mp3 == 16000
        assert arr_mp3.size > 0


def test_video_ffmpeg_frame_extraction_bounded(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("FFmpeg not available")
    vid_path = tmp_path / "sample.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.5",
            "-r", "10", str(vid_path),
        ],
        check=True,
        timeout=15,
    )
    extractor = VideoFrameExtractor(FrameExtractionConfig(num_frames=4, target_width=32, target_height=32, allow_cache=False))
    payload = extractor.extract_frames(vid_path)
    assert payload is not None
    assert payload.frames.shape == (4, 32, 32, 3)


def test_missing_models_persist_failed_analysis_and_fusion_excludes_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_rate_limiter().clear_all()
    db_path = tmp_path / "test_pipe_dbg.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("MEDIA_STORAGE_ROOT", str(tmp_path / "storage_media"))
    monkeypatch.setenv("AUDIO_MODEL_DIR", str(tmp_path / "empty_audio_models"))
    monkeypatch.setenv("VIDEO_MODEL_DIR", str(tmp_path / "empty_video_models"))
    (tmp_path / "empty_audio_models").mkdir()
    (tmp_path / "empty_video_models").mkdir()
    get_settings.cache_clear()

    app = create_app()
    app.dependency_overrides[get_db] = lambda: TestingSessionLocal()
    client = TestClient(app)

    db = TestingSessionLocal()
    try:
        user = User(
            email="pipe_dbg@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        sess = VerificationSession(
            user_id=user.id,
            session_reference="KYC-PIPE-DBG",
            verification_type=VerificationType.MULTIMODAL_AUTH,
        )
        db.add(sess)
        db.commit()
        db.refresh(sess)

        storage = LocalStorageBackend(str(tmp_path / "storage_media"))
        wav_src = tmp_path / "src.wav"
        _write_synthetic_wav(wav_src)
        aud_id = sess.id
        aud_key = generate_storage_key(sess.id, aud_id, "wav")
        storage.save_file(wav_src, aud_key)

        aud_asset = MediaAsset(
            id=aud_id,
            session_id=sess.id,
            media_type=MediaType.AUDIO,
            storage_key=aud_key,
            original_filename="src.wav",
            mime_type="audio/wav",
            file_size_bytes=storage.get_file_size(aud_key),
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.READY,
        )
        db.add(aud_asset)
        db.commit()

        tok, _, _ = create_access_token(subject=str(user.id), custom_claims={"role": "analyst"})
        headers = {"Authorization": f"Bearer {tok}"}

        r_aud = client.post(f"/api/v1/media/{aud_asset.id}/analyze/audio", headers=headers)
        assert r_aud.status_code == 503
        assert r_aud.json()["error"]["code"] == "MODEL_NOT_AVAILABLE"

        # Verify FAILED AnalysisResult was persisted and surfaced in session history
        r_hist = client.get(f"/api/v1/sessions/{sess.id}/history", headers=headers)
        assert r_hist.status_code == 200
        analyses = r_hist.json()["data"]["analyses"]
        assert len(analyses) == 1
        assert analyses[0]["status"] == "failed"
        assert analyses[0]["error_code"] == "MODEL_NOT_AVAILABLE"
        assert analyses[0]["model_loaded"] is False
        assert analyses[0]["inference_completed"] is False

        # Fusion excludes failed audio & video
        fusion_engine = MultimodalFusionEngine()
        res_fus = fusion_engine.fuse({
            ModalityName.AUDIO: ModalityInput(ModalityName.AUDIO, True, "a1", "failed", None, None),
            ModalityName.VIDEO: ModalityInput(ModalityName.VIDEO, True, "v1", "failed", None, None),
        })
        assert res_fus.fusion_status == FusionStatus.INCONCLUSIVE_UNRELIABLE_INPUTS
        assert res_fus.aggregate_risk_indicator is None
    finally:
        get_rate_limiter().clear_all()
        db.close()
        app.dependency_overrides.clear()
        get_settings.cache_clear()
