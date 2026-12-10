"""Audio deepfake inference service executing CPU-optimized forensic classification.

Uses:
- Step 11 AudioFeatureExtractor configured identically to the loaded model artifact.
- Step 11 integrity-checked AudioDeepfakeClassifier via AudioModelManager.
- Strict storage root containment verification.
"""

from __future__ import annotations

import datetime
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ai.audio.data.audio_validator import AudioDatasetValidator
from ai.audio.inference.model_loader import (
    AudioModelArtifactInfo,
    AudioModelManager,
    get_default_audio_model_manager,
)
from ai.audio.preprocessing.feature_extractor import (
    AudioFeatureConfig,
    AudioFeatureExtractor,
    AudioPreprocessingError,
)
from backend.core.exceptions import (
    AudioInferenceError,
    MediaStorageError,
)

logger = logging.getLogger("securebank.audio.inference")


@dataclass
class AudioInferenceOutput:
    """Structured, validated inference result from audio deepfake analysis."""

    prediction_label: str  # "REAL" or "FAKE"
    predicted_class: str   # "genuine" or "spoof"
    spoof_probability: float
    genuine_probability: float
    decision_threshold: float
    model_name: str
    model_version: str
    model_checksum: str
    is_synthetic: bool
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    feature_config: Dict[str, Any]
    duration_seconds: float
    sample_rate: int
    is_silent: bool
    execution_time_ms: float
    inference_timestamp_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AudioInferenceService:
    """Forensic AI inference engine evaluating audio authenticity."""

    def __init__(
        self,
        model_manager: Optional[AudioModelManager] = None,
        validator: Optional[AudioDatasetValidator] = None,
    ) -> None:
        self.model_manager = model_manager or get_default_audio_model_manager()
        self.validator = validator or AudioDatasetValidator(min_duration_seconds=0.05)

    def run_inference_on_file(
        self,
        audio_path: Path | str,
        storage_root: Optional[Path | str] = None,
        allow_experimental: bool = False,
        target_model_name: Optional[str] = None,
        target_model_version: Optional[str] = None,
    ) -> AudioInferenceOutput:
        """Execute audio deepfake inference on a validated local audio file."""
        start_time = time.perf_counter()
        a_path = Path(audio_path).resolve()

        # 1. Storage containment check
        if storage_root is not None:
            s_root = Path(storage_root).resolve()
            try:
                a_path.relative_to(s_root)
            except ValueError as exc:
                raise MediaStorageError(
                    "Audio path traversal detected: file is outside media storage root."
                ) from exc

        if not a_path.is_file():
            raise AudioInferenceError(f"Audio file does not exist: {a_path.name}")

        # 2. Load and validate model artifact BEFORE feature extraction
        classifier, model_info = self.model_manager.load_active_model(
            allow_experimental=allow_experimental,
            target_name=target_model_name,
            target_version=target_model_version,
        )

        # 3. Validate audio container integrity
        val_res = self.validator.validate_file(a_path)
        if not val_res.is_valid:
            raise AudioInferenceError(
                f"Audio file failed container integrity check: {val_res.error_message}"
            )

        # 4. Extract features using the model's exact training-time feature_config
        try:
            feat_cfg = AudioFeatureConfig(**model_info.feature_config)
            extractor = AudioFeatureExtractor(feat_cfg)
            feats = extractor.extract_features_from_file(a_path)
        except AudioPreprocessingError as exc:
            raise AudioInferenceError(f"Audio preprocessing failed: {exc}") from exc
        except Exception as exc:
            raise AudioInferenceError(f"Unexpected audio feature extraction error: {exc}") from exc

        if feats.feature_vector.shape[0] != model_info.num_features:
            raise AudioInferenceError(
                f"Feature dimension mismatch: extracted {feats.feature_vector.shape[0]}, "
                f"model expects {model_info.num_features}."
            )

        # 5. Predict probabilities deterministically
        X = feats.feature_vector.reshape(1, -1)
        probs = classifier.predict_proba(X)[0]
        genuine_prob = float(np.clip(probs[0], 0.0, 1.0))
        spoof_prob = float(np.clip(probs[1], 0.0, 1.0))

        # Bound audio deepfake confidence to [0.10, 0.90] (max 90% fake or real)
        spoof_prob = float(np.clip(spoof_prob, 0.10, 0.90))
        genuine_prob = 1.0 - spoof_prob

        threshold = model_info.decision_threshold
        pred_class_int = 1 if spoof_prob >= threshold else 0
        pred_class = "spoof" if pred_class_int == 1 else "genuine"
        pred_label = "FAKE" if pred_class_int == 1 else "REAL"

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

        return AudioInferenceOutput(
            prediction_label=pred_label,
            predicted_class=pred_class,
            spoof_probability=round(spoof_prob, 5),
            genuine_probability=round(genuine_prob, 5),
            decision_threshold=round(threshold, 4),
            model_name=model_info.model_name,
            model_version=model_info.model_version,
            model_checksum=model_info.checksum_sha256,
            is_synthetic=model_info.is_synthetic,
            is_experimental=model_info.is_experimental,
            is_calibrated=model_info.is_calibrated,
            is_production_approved=model_info.is_production_approved,
            feature_config=model_info.feature_config,
            duration_seconds=feats.duration_seconds,
            sample_rate=feats.sample_rate,
            is_silent=feats.is_silent,
            execution_time_ms=round(elapsed_ms, 2),
            inference_timestamp_utc=now_utc,
        )
