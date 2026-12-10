"""Modular Video Deepfake Classifier architecture.

Provides:
- Standardized binary classification: 0 = genuine, 1 = manipulated.
- Multi-backbone architecture support:
  - 'histogram_gbm': Scikit-learn HistGradientBoostingClassifier (fast, robust, non-linear).
  - 'mlp': Scikit-learn MLPClassifier (Multi-Layer Perceptron neural network with early stopping).
  - 'logistic': L2-regularized LogisticRegression baseline.
- Feature scaling via StandardScaler.
- Clean serialization / deserialization using joblib and JSON metadata.
- Video-level end-to-end inference interface ready for future API integration (Step 09).
"""

from __future__ import annotations

import datetime
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from ai.video.preprocessing.frame_extractor import (
    FrameExtractionConfig,
    VideoFrameExtractor,
)
from ai.video.training.feature_extractor import VideoFeatureExtractor

logger = logging.getLogger("securebank.video.model")


@dataclass
class ModelConfig:
    """Configuration for VideoDeepfakeClassifier."""
    architecture: str = "histogram_gbm"  # "histogram_gbm", "mlp", "logistic"
    random_seed: int = 42
    learning_rate: float = 0.05
    max_iter: int = 100
    l2_regularization: float = 1.0
    early_stopping: bool = True
    num_frames: int = 8
    target_width: int = 112
    target_height: int = 112
    decision_threshold: float = 0.50

    def validate(self) -> None:
        if self.architecture not in ("histogram_gbm", "mlp", "logistic"):
            raise ValueError(f"Unsupported architecture '{self.architecture}'. Must be histogram_gbm, mlp, or logistic.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {self.max_iter}")
        if not (0.0 < self.decision_threshold < 1.0):
            raise ValueError(f"decision_threshold must be in (0.0, 1.0), got {self.decision_threshold}")


@dataclass
class VideoPredictionResult:
    """Structured output for video-level forensic scoring."""
    video_path: str
    predicted_label: str  # "genuine" or "manipulated"
    predicted_class: int  # 0 or 1
    manipulated_probability: float  # Score in [0.0, 1.0]
    genuine_probability: float  # Score in [0.0, 1.0]
    decision_threshold: float
    num_frames_analyzed: int
    execution_time_ms: float
    model_version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VideoDeepfakeClassifier:
    """Forensic binary classifier for video authenticity verification."""

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.config.validate()

        self.scaler = StandardScaler()
        self.classifier = self._build_classifier()
        self.is_fitted: bool = False
        self.feature_names: List[str] = []

    def _build_classifier(self) -> Any:
        """Instantiates classifier instance based on configuration."""
        arch = self.config.architecture
        seed = self.config.random_seed

        if arch == "histogram_gbm":
            return HistGradientBoostingClassifier(
                learning_rate=self.config.learning_rate,
                max_iter=self.config.max_iter,
                l2_regularization=self.config.l2_regularization,
                early_stopping=self.config.early_stopping,
                random_state=seed,
            )
        elif arch == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=self.config.l2_regularization,
                learning_rate_init=self.config.learning_rate,
                max_iter=self.config.max_iter,
                early_stopping=self.config.early_stopping,
                random_state=seed,
            )
        elif arch == "logistic":
            return LogisticRegression(
                C=1.0 / max(self.config.l2_regularization, 1e-4),
                max_iter=self.config.max_iter,
                random_state=seed,
                solver="lbfgs",
            )
        raise ValueError(f"Unknown architecture: {arch}")

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None) -> VideoDeepfakeClassifier:
        """Fits feature scaler and classifier on training data."""
        if X.ndim != 2:
            raise ValueError(f"X must be 2D array of shape (N, D), got {X.shape}")
        if len(y) != len(X):
            raise ValueError(f"Number of samples in X ({len(X)}) and y ({len(y)}) must match.")

        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Training requires both genuine (0) and manipulated (1) samples. Got only: {unique_labels}"
            )

        # Fit feature standardizer
        X_scaled = self.scaler.fit_transform(X)

        # For very small datasets (e.g. unit tests or smoke fixtures), disable internal early-stopping splits
        if len(X) < 20 and hasattr(self.classifier, "early_stopping"):
            self.classifier.set_params(early_stopping=False)

        # Fit core classifier
        self.classifier.fit(X_scaled, y)
        self.is_fitted = True
        self.feature_names = feature_names or [f"feat_{i}" for i in range(X.shape[1])]

        logger.info(
            "VideoDeepfakeClassifier [%s] fitted on %d samples (%d features).",
            self.config.architecture,
            len(X),
            X.shape[1],
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts binary class (0 = genuine, 1 = manipulated)."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before predict() is called.")
        probs = self.predict_proba(X)
        threshold = self.config.decision_threshold
        return (probs[:, 1] >= threshold).astype(np.int32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predicts class probabilities of shape (N, 2): [P(genuine), P(manipulated)]."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before predict_proba() is called.")
        X_scaled = self.scaler.transform(X)
        probs = self.classifier.predict_proba(X_scaled)
        return probs.astype(np.float32)

    def predict_video(
        self,
        video_path: str | Path,
        frame_extractor: Optional[VideoFrameExtractor] = None,
        feature_extractor: Optional[VideoFeatureExtractor] = None,
    ) -> VideoPredictionResult:
        """End-to-end inference on a single video file."""
        import time

        start_time = time.perf_counter()
        f_extractor = frame_extractor or VideoFrameExtractor(
            FrameExtractionConfig(
                num_frames=self.config.num_frames,
                target_width=self.config.target_width,
                target_height=self.config.target_height,
            )
        )
        feat_extractor = feature_extractor or VideoFeatureExtractor()

        payload = f_extractor.extract_frames(video_path)
        if payload is None:
            raise ValueError(f"Could not extract frames from video: {video_path}")

        feats = feat_extractor.extract_features_from_frames(payload.frames)
        X = feats.feature_vector.reshape(1, -1)

        probs = self.predict_proba(X)[0]
        prob_genuine = float(probs[0])
        prob_manipulated = float(probs[1])

        pred_class = 1 if prob_manipulated >= self.config.decision_threshold else 0
        pred_label = "manipulated" if pred_class == 1 else "genuine"

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return VideoPredictionResult(
            video_path=str(video_path),
            predicted_label=pred_label,
            predicted_class=pred_class,
            manipulated_probability=round(prob_manipulated, 5),
            genuine_probability=round(prob_genuine, 5),
            decision_threshold=self.config.decision_threshold,
            num_frames_analyzed=payload.frames.shape[0],
            execution_time_ms=round(elapsed_ms, 2),
        )

    def save(self, model_dir: str | Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
        """Serializes model weights, scaler, configuration, and metadata."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted model.")

        path = Path(model_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)

        # 1. Save weights and scaler
        weights_file = path / "model.joblib"
        bundle = {
            "classifier": self.classifier,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
        }
        joblib.dump(bundle, weights_file)

        # 2. Save configuration
        config_file = path / "config.json"
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2)

        # 3. Save label mapping
        label_map_file = path / "label_map.json"
        with open(label_map_file, "w", encoding="utf-8") as f:
            json.dump({"0": "genuine", "1": "manipulated"}, f, indent=2)

        # 4. Save metadata / model card
        meta_file = path / "metadata.json"
        meta_dict = metadata or {}
        meta_dict.update({
            "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "architecture": self.config.architecture,
            "num_features": len(self.feature_names),
            "is_synthetic": meta_dict.get("is_synthetic", False),
        })
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_dict, f, indent=2)

        logger.info("Saved VideoDeepfakeClassifier artifact to %s", path)
        return path

    @classmethod
    def load(cls, model_dir: str | Path) -> VideoDeepfakeClassifier:
        """Loads a serialized model package from disk."""
        path = Path(model_dir).resolve()
        config_file = path / "config.json"
        weights_file = path / "model.joblib"

        if not config_file.is_file() or not weights_file.is_file():
            raise FileNotFoundError(f"Missing required model files in: {path}")

        with open(config_file, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        config = ModelConfig(**cfg_data)

        instance = cls(config)
        bundle = joblib.load(weights_file)

        instance.classifier = bundle["classifier"]
        instance.scaler = bundle["scaler"]
        instance.feature_names = bundle.get("feature_names", [])
        instance.is_fitted = True

        logger.info("Loaded VideoDeepfakeClassifier [%s] from %s", config.architecture, path)
        return instance
