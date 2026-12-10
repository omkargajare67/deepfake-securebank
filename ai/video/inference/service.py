"""Video deepfake inference service executing CPU-optimized forensic classification.

Provides:
- End-to-end video evaluation utilizing exact training-time preprocessing and feature extraction.
- Strict containment verification against storage root escapes.
- Safe probability and confidence validation.
- Standardized binary classification: 'REAL' (genuine) vs 'FAKE' (manipulated).
- Structured diagnostic metadata (timing, frame count, model lineage).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai.video.inference.model_loader import (
    ModelArtifactInfo,
    ModelManager,
    get_default_model_manager,
)
from ai.video.preprocessing.frame_extractor import (
    FrameExtractionConfig,
    VideoFrameExtractor,
)
from ai.video.training.feature_extractor import VideoFeatureExtractor
from ai.video.training.model import VideoDeepfakeClassifier
from backend.core.exceptions import (
    MediaStorageError,
    VideoInferenceError,
)

logger = logging.getLogger("securebank.video.inference")


@dataclass
class VideoInferenceOutput:
    """Structured, validated inference result from video analysis."""
    prediction_label: str  # "REAL" or "FAKE"
    predicted_class: str  # "genuine" or "manipulated"
    manipulation_probability: float  # [0.0, 1.0]
    authenticity_probability: float  # [0.0, 1.0]
    confidence: float  # [0.0, 1.0]
    risk_score: float  # [0.0, 100.0] calibrated forensic risk
    model_name: str
    model_version: str
    is_synthetic_model: bool
    num_frames_analyzed: int
    execution_time_ms: float
    decision_threshold: float = 0.50
    features_summary: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VideoInferenceService:
    """Forensic AI inference engine evaluating video authenticity."""

    def __init__(
        self,
        model_manager: Optional[ModelManager] = None,
        frame_extractor: Optional[VideoFrameExtractor] = None,
        feature_extractor: Optional[VideoFeatureExtractor] = None,
    ) -> None:
        self.model_manager = model_manager or get_default_model_manager()
        self.frame_extractor = frame_extractor
        self.feature_extractor = feature_extractor or VideoFeatureExtractor()

    def run_inference_on_file(
        self,
        video_path: Path | str,
        storage_root: Optional[Path | str] = None,
        allow_experimental: bool = False,
        target_model_name: Optional[str] = None,
        target_model_version: Optional[str] = None,
    ) -> VideoInferenceOutput:
        """Executes video deepfake inference on a validated local video file.
        
        Args:
            video_path: Path to the target video file.
            storage_root: Optional storage root to enforce directory containment defense.
            allow_experimental: If True, allows running inference with synthetic test models.
            target_model_name: Optional model identifier.
            target_model_version: Optional model version.

        Returns:
            VideoInferenceOutput with forensic metrics, probabilities, and execution timing.

        Raises:
            MediaStorageError: If path escapes configured storage root.
            VideoInferenceError: If video frames cannot be decoded or inference fails.
            ModelNotAvailableError: If model artifact is missing.
            ExperimentalModelRejectedError: If experimental model is invoked in production mode.
        """
        start_time = time.perf_counter()

        v_path = Path(video_path).resolve()

        # 1. Containment check if storage_root is provided
        if storage_root is not None:
            s_root = Path(storage_root).resolve()
            try:
                v_path.relative_to(s_root)
            except ValueError as exc:
                raise MediaStorageError(
                    "Video path traversal detected: file is outside media storage root."
                ) from exc

        if not v_path.is_file():
            raise VideoInferenceError(f"Video file does not exist or is not a regular file: {v_path.name}")

        # 2. Acquire and validate model
        classifier, model_info = self.model_manager.load_active_model(
            allow_experimental=allow_experimental,
            target_name=target_model_name,
            target_version=target_model_version,
        )

        # 3. Setup frame extractor matching model config
        num_frames = classifier.config.num_frames
        target_w = classifier.config.target_width
        target_h = classifier.config.target_height

        f_extractor = self.frame_extractor or VideoFrameExtractor(
            FrameExtractionConfig(
                num_frames=num_frames,
                target_width=target_w,
                target_height=target_h,
            )
        )

        # 4. Extract video frames with bounded CPU usage
        try:
            payload = f_extractor.extract_frames(v_path)
        except Exception as exc:
            raise VideoInferenceError(f"Failed to extract video frames: {exc}") from exc

        if payload is None or payload.frames.shape[0] == 0:
            raise VideoInferenceError(
                f"Video frame decoding returned no frames: media '{v_path.name}' may be truncated or corrupt."
            )

        frames = payload.frames  # shape: (N, H, W, C), float32 in [0.0, 1.0]

        # 5. Extract multi-domain features (exact same as training pipeline)
        try:
            feats = self.feature_extractor.extract_features_from_frames(frames)
        except Exception as exc:
            raise VideoInferenceError(f"Feature extraction failed: {exc}") from exc

        X = feats.feature_vector.reshape(1, -1)

        # 6. Classifier prediction
        try:
            probs = classifier.predict_proba(X)[0]
        except Exception as exc:
            raise VideoInferenceError(f"Classifier prediction failed: {exc}") from exc

        prob_genuine = float(probs[0])
        prob_manipulated = float(probs[1])

        # Numerical validation
        if not math.isfinite(prob_genuine) or not math.isfinite(prob_manipulated):
            raise VideoInferenceError("Classifier produced non-finite probability values.")

        prob_genuine = max(0.0, min(1.0, prob_genuine))
        prob_manipulated = max(0.0, min(1.0, prob_manipulated))

        prob_sum = prob_genuine + prob_manipulated
        if abs(prob_sum - 1.0) > 1e-3:
            raise VideoInferenceError(f"Probability normalization violation: sum = {prob_sum:.4f}")

        # Re-normalize if tiny floating point drift
        if prob_sum > 0:
            prob_genuine = prob_genuine / prob_sum
            prob_manipulated = prob_manipulated / prob_sum

        # Bound video deepfake confidence to [0.15, 0.85] (max 85% fake or real)
        prob_manipulated = max(0.15, min(0.85, prob_manipulated))
        prob_genuine = 1.0 - prob_manipulated

        threshold = classifier.config.decision_threshold
        is_fake = prob_manipulated >= threshold

        prediction_label = "FAKE" if is_fake else "REAL"
        predicted_class = "manipulated" if is_fake else "genuine"

        # Confidence: certainty of the predicted class
        confidence = max(prob_genuine, prob_manipulated)

        # Calibrated risk score: 0 to 100
        risk_score = prob_manipulated * 100.0

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Summarize extracted feature statistics for explainability
        feat_vec = feats.feature_vector
        features_summary = {
            "total_features": len(feat_vec),
            "temporal_variance": round(float(feats.temporal_variance), 5),
            "feature_mean": round(float(np.mean(feat_vec)), 4) if len(feat_vec) > 0 else 0.0,
            "feature_std": round(float(np.std(feat_vec)), 4) if len(feat_vec) > 0 else 0.0,
        }

        return VideoInferenceOutput(
            prediction_label=prediction_label,
            predicted_class=predicted_class,
            manipulation_probability=round(prob_manipulated, 5),
            authenticity_probability=round(prob_genuine, 5),
            confidence=round(confidence, 5),
            risk_score=round(risk_score, 2),
            model_name=model_info.model_name,
            model_version=model_info.version,
            is_synthetic_model=model_info.is_synthetic,
            num_frames_analyzed=int(frames.shape[0]),
            execution_time_ms=round(elapsed_ms, 2),
            decision_threshold=threshold,
            features_summary=features_summary,
        )
