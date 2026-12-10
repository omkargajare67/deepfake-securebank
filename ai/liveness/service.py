"""Facial liveness analysis service orchestrating bounded sampling, quality checks, and scoring.

Reuses `VideoFrameExtractor` from Step 08 (`ai/video/preprocessing/frame_extractor.py`)
with caching disabled so no extracted frames are retained on disk.
"""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Optional

from ai.liveness.face_quality import FaceQualityAnalyzer
from ai.liveness.features import LivenessFeatureExtractor
from ai.liveness.schemas import (
    FaceQualityStatus,
    LivenessAssessment,
    LivenessConfig,
    LivenessStatus,
)
from ai.liveness.scorer import LivenessModelLoader, LivenessScorer
from ai.video.preprocessing.frame_extractor import (
    FrameExtractionConfig,
    VideoFrameExtractor,
    VideoPreprocessingError,
)
from backend.core.exceptions import MediaStorageError, MediaValidationError

logger = logging.getLogger("securebank.liveness.service")


class LivenessAnalysisError(MediaValidationError):
    """Raised when video decoding or liveness processing fails safely."""
    pass


class FacialLivenessService:
    """CPU-compatible facial liveness analysis service for stored video assets."""

    def __init__(
        self,
        config: Optional[LivenessConfig] = None,
        model_loader: Optional[LivenessModelLoader] = None,
    ) -> None:
        self.config = config or LivenessConfig()
        self.config.validate()
        self.frame_extractor = VideoFrameExtractor(
            FrameExtractionConfig(
                num_frames=self.config.num_frames,
                target_width=self.config.target_width,
                target_height=self.config.target_height,
                sampling_mode="uniform",
                allow_cache=False,  # Never retain extracted face frames on disk
            )
        )
        self.quality_analyzer = FaceQualityAnalyzer(self.config)
        self.feature_extractor = LivenessFeatureExtractor()
        self.scorer = LivenessScorer(self.config, model_loader=model_loader)

    def analyze_video_file(
        self,
        video_path: Path | str,
        storage_root: Optional[Path | str] = None,
        allow_experimental: bool = True,
        is_synthetic_input: bool = False,
    ) -> LivenessAssessment:
        """Analyze a video file for facial liveness without retaining frames or face crops."""
        start_time = time.perf_counter()
        v_path = Path(video_path).resolve()

        # 1. Storage containment check
        if storage_root is not None:
            s_root = Path(storage_root).resolve()
            try:
                v_path.relative_to(s_root)
            except ValueError as exc:
                raise MediaStorageError(
                    "Video path traversal detected: file is outside media storage root."
                ) from exc

        if not v_path.is_file():
            raise LivenessAnalysisError(f"Video file does not exist: {v_path.name}")
        if v_path.stat().st_size == 0:
            raise LivenessAnalysisError(f"Video file is empty (0 bytes): {v_path.name}")

        # 2. Bounded frame sampling
        payload = None
        try:
            payload = self.frame_extractor.extract_frames(v_path)
        except VideoPreprocessingError as exc:
            raise LivenessAnalysisError(f"Failed to decode video frames: {exc}") from exc
        except Exception as exc:
            raise LivenessAnalysisError(f"Unexpected video decoding failure: {exc}") from exc

        if payload is None or payload.frames.shape[0] == 0:
            raise LivenessAnalysisError("Video contains zero decodable frames.")

        if payload.duration_seconds > self.config.max_video_duration_seconds:
            raise LivenessAnalysisError(
                f"Video duration ({payload.duration_seconds:.1f}s) exceeds maximum allowed "
                f"({self.config.max_video_duration_seconds:.1f}s)."
            )

        try:
            frames = payload.frames
            frames_analyzed = int(frames.shape[0])

            # 3. Face detection & quality evaluation
            quality_report = self.quality_analyzer.analyze_frames(frames)

            # 4. Temporal & texture feature extraction
            features = self.feature_extractor.extract(frames, quality_report)

            # 5. Liveness scoring & status assignment
            (
                status,
                score,
                method_version,
                model_synthetic,
                is_experimental,
                is_calibrated,
                is_prod_approved,
                notes,
            ) = self.scorer.score(
                features=features,
                quality_report=quality_report,
                allow_experimental=allow_experimental,
            )

            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

            return LivenessAssessment(
                liveness_status=status,
                liveness_score=score,
                face_detected=quality_report.face_detected,
                quality_status=quality_report.quality_status,
                frames_analyzed=frames_analyzed,
                method_version=method_version,
                is_synthetic=bool(model_synthetic or is_synthetic_input),
                is_experimental=is_experimental,
                is_calibrated=is_calibrated,
                is_production_approved=is_prod_approved,
                signals_summary=features.to_dict(),
                notes=notes,
                execution_time_ms=elapsed_ms,
            )
        finally:
            # Ensure frame buffers are released promptly from RAM
            del payload
            gc.collect()
