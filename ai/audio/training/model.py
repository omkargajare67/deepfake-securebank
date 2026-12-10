"""Modular, CPU-compatible Audio Deepfake Classifier and Safe Artifact Manager.

Supports:
- Binary classification: 0 = genuine, 1 = spoof.
- CPU-first architectures:
  - 'logistic': L2-regularized LogisticRegression (fast, interpretable baseline).
  - 'random_forest': RandomForestClassifier (bounded depth & estimators).
  - 'extra_trees': ExtraTreesClassifier (low variance ensemble).
  - 'histogram_gbm': HistGradientBoostingClassifier (fast gradient boosting).
- Training-only StandardScaler normalization.
- Safe artifact serialization and integrity-checked deserialization (SHA-256 verification
  and path containment BEFORE joblib.load).
- Strict isolation of synthetic/experimental artifacts from production approval.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ai.audio.data.constants import DEFAULT_CHUNK_SIZE
from ai.audio.data.exceptions import AudioSecurityValidationError, AudioValidationError
from ai.audio.preprocessing.feature_extractor import AudioFeatureConfig

logger = logging.getLogger("securebank.audio.model")

VALID_AUDIO_ARCHITECTURES = {"logistic", "random_forest", "extra_trees", "histogram_gbm"}


@dataclass
class AudioModelConfig:
    """Centralized configuration for AudioDeepfakeClassifier."""

    architecture: str = "logistic"  # "logistic", "random_forest", "extra_trees", "histogram_gbm"
    feature_config: Dict[str, Any] = field(default_factory=lambda: AudioFeatureConfig().to_dict())
    class_mapping: Dict[str, int] = field(default_factory=lambda: {"genuine": 0, "spoof": 1})
    random_seed: int = 42
    max_iter: int = 500
    n_estimators: int = 100
    max_depth: Optional[int] = 10
    l2_regularization: float = 1.0
    learning_rate: float = 0.05
    decision_threshold: float = 0.50
    model_version: str = "1.0.0"
    experiment_id: str = ""
    dataset_id: str = ""
    manifest_sha256: str = ""
    split_identifiers: Dict[str, int] = field(default_factory=dict)

    def validate(self) -> None:
        if self.architecture not in VALID_AUDIO_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{self.architecture}'. "
                f"Must be one of {sorted(VALID_AUDIO_ARCHITECTURES)}."
            )
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {self.max_iter}")
        if self.n_estimators <= 0:
            raise ValueError(f"n_estimators must be > 0, got {self.n_estimators}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if not (0.0 < self.decision_threshold < 1.0):
            raise ValueError(f"decision_threshold must be in (0.0, 1.0), got {self.decision_threshold}")
        if self.class_mapping != {"genuine": 0, "spoof": 1}:
            raise ValueError(f"Invalid class_mapping: {self.class_mapping}. Must be {{'genuine': 0, 'spoof': 1}}.")
        # Validate nested feature_config
        AudioFeatureConfig(**self.feature_config).validate()


def _compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(DEFAULT_CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest().lower()


def resolve_contained_audio_model_path(base_dir: str | Path, subpath: str | Path) -> Path:
    """Resolve subpath ensuring it stays strictly within base_dir (prevents directory traversal)."""
    base = Path(base_dir).resolve()
    target = (base / subpath).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise AudioSecurityValidationError(
            f"Model path traversal detected: '{subpath}' escapes trusted directory '{base}'."
        ) from exc
    return target


class AudioDeepfakeClassifier:
    """CPU-compatible binary classifier for audio spoof detection (0 = genuine, 1 = spoof)."""

    def __init__(self, config: Optional[AudioModelConfig] = None):
        self.config = config or AudioModelConfig()
        self.config.validate()
        self.scaler = StandardScaler()
        self.classifier = self._build_classifier()
        self.is_fitted: bool = False
        self.feature_names: List[str] = []

    def _build_classifier(self) -> Any:
        arch = self.config.architecture
        seed = self.config.random_seed

        if arch == "logistic":
            return LogisticRegression(
                C=1.0 / max(self.config.l2_regularization, 1e-4),
                max_iter=self.config.max_iter,
                random_state=seed,
                solver="lbfgs",
            )
        elif arch == "random_forest":
            return RandomForestClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                random_state=seed,
                n_jobs=1,  # Bounded CPU threads for 16 GB laptop safety
            )
        elif arch == "extra_trees":
            return ExtraTreesClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                random_state=seed,
                n_jobs=1,
            )
        elif arch == "histogram_gbm":
            return HistGradientBoostingClassifier(
                learning_rate=self.config.learning_rate,
                max_iter=self.config.max_iter,
                l2_regularization=self.config.l2_regularization,
                early_stopping=False,
                random_state=seed,
            )
        raise ValueError(f"Unknown architecture: {arch}")

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None) -> AudioDeepfakeClassifier:
        """Fit StandardScaler and classifier on training partition ONLY."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int32)

        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D array of shape (N, D), got {X_arr.shape}")
        if len(X_arr) == 0:
            raise ValueError("Cannot fit classifier on empty training data (0 samples).")
        if len(y_arr) != len(X_arr):
            raise ValueError(f"Sample count mismatch: X ({len(X_arr)}) != y ({len(y_arr)})")
        if np.isnan(X_arr).any() or np.isinf(X_arr).any():
            raise ValueError("Training features contain NaN or Inf values.")

        unique_labels = np.unique(y_arr)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Training requires both genuine (0) and spoof (1) samples. Got only: {unique_labels.tolist()}"
            )

        X_scaled = self.scaler.fit_transform(X_arr)
        self.classifier.fit(X_scaled, y_arr)
        self.is_fitted = True
        self.feature_names = feature_names or [f"feat_{i}" for i in range(X_arr.shape[1])]

        logger.info(
            "AudioDeepfakeClassifier [%s] fitted on %d samples (%d features).",
            self.config.architecture,
            len(X_arr),
            X_arr.shape[1],
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities of shape (N, 2): [P(genuine), P(spoof)]."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before predict_proba() is called.")
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D array of shape (N, D), got {X_arr.shape}")
        X_scaled = self.scaler.transform(X_arr)
        probs = self.classifier.predict_proba(X_scaled)
        return probs.astype(np.float32)

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary class labels (0 = genuine, 1 = spoof) using decision threshold."""
        thresh = threshold if threshold is not None else self.config.decision_threshold
        probs = self.predict_proba(X)
        return (probs[:, 1] >= thresh).astype(np.int32)

    def save(
        self,
        model_dir: str | Path,
        is_synthetic: bool,
        metadata: Optional[Dict[str, Any]] = None,
        evaluation_metrics: Optional[Dict[str, Any]] = None,
        dataset_provenance: Optional[Dict[str, Any]] = None,
        is_production_approved: bool = False,
    ) -> Path:
        """Serialize model artifact package with SHA-256 checksum and provenance metadata."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted AudioDeepfakeClassifier.")

        # Absolute rule: synthetic artifacts can NEVER be marked production-approved
        effective_prod_approved = bool(is_production_approved and not is_synthetic)

        path = Path(model_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)

        # 1. Serialize weights & scaler
        weights_file = path / "model.joblib"
        bundle = {
            "classifier": self.classifier,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
        }
        joblib.dump(bundle, weights_file)
        weights_sha256 = _compute_file_sha256(weights_file)

        # 2. Save model configuration
        with open(path / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2)

        # 3. Save feature configuration
        with open(path / "feature_config.json", "w", encoding="utf-8") as f:
            json.dump(self.config.feature_config, f, indent=2)

        # 4. Save canonical label map
        with open(path / "label_map.json", "w", encoding="utf-8") as f:
            json.dump({"0": "genuine", "1": "spoof"}, f, indent=2)

        # 5. Save comprehensive metadata
        meta_dict = dict(metadata or {})
        meta_dict.update({
            "model_name": "audio_deepfake_detector",
            "model_version": self.config.model_version,
            "architecture": self.config.architecture,
            "num_features": len(self.feature_names),
            "random_seed": self.config.random_seed,
            "decision_threshold": self.config.decision_threshold,
            "checksum_sha256": weights_sha256,
            "is_synthetic": bool(is_synthetic),
            "is_experimental": True if is_synthetic else bool(meta_dict.get("is_experimental", True)),
            "is_production_approved": effective_prod_approved,
            "dataset_provenance": dataset_provenance or {},
            "evaluation_metrics": evaluation_metrics or {},
            "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta_dict, f, indent=2)

        logger.info("Saved AudioDeepfakeClassifier artifact to %s (synthetic=%s)", path, is_synthetic)
        return path

    @classmethod
    def validate_and_load(
        cls,
        model_dir: str | Path,
        trusted_root: Optional[str | Path] = None,
    ) -> Tuple[AudioDeepfakeClassifier, Dict[str, Any]]:
        """Validate path containment, required files, metadata, feature config, and SHA-256 BEFORE loading."""
        if trusted_root is not None:
            pkg_dir = resolve_contained_audio_model_path(trusted_root, model_dir)
        else:
            pkg_dir = Path(model_dir).resolve()

        if not pkg_dir.is_dir():
            raise AudioValidationError(f"Model artifact directory does not exist: {pkg_dir}")

        required_files = [
            "model.joblib",
            "config.json",
            "feature_config.json",
            "label_map.json",
            "metadata.json",
        ]
        for fname in required_files:
            if not (pkg_dir / fname).is_file():
                raise AudioValidationError(f"Incomplete model artifact: missing '{fname}' in {pkg_dir.name}")

        # 1. Load & validate metadata JSON
        try:
            with open(pkg_dir / "metadata.json", "r", encoding="utf-8") as f:
                meta_data = json.load(f)
        except Exception as exc:
            raise AudioValidationError(f"Invalid metadata.json: {exc}") from exc

        expected_sha = meta_data.get("checksum_sha256")
        if not expected_sha or not isinstance(expected_sha, str):
            raise AudioValidationError("Model metadata missing required 'checksum_sha256' field.")

        # 2. Verify SHA-256 checksum BEFORE joblib.load
        weights_file = pkg_dir / "model.joblib"
        actual_sha = _compute_file_sha256(weights_file)
        if actual_sha != expected_sha.lower():
            raise AudioValidationError(
                f"Model weights SHA-256 mismatch for '{weights_file.name}': "
                f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
            )

        # 3. Validate config.json & feature_config.json
        try:
            with open(pkg_dir / "config.json", "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
            config = AudioModelConfig(**cfg_data)
            config.validate()

            with open(pkg_dir / "feature_config.json", "r", encoding="utf-8") as f:
                feat_cfg_data = json.load(f)
            feat_cfg = AudioFeatureConfig(**feat_cfg_data)
            feat_cfg.validate()
        except Exception as exc:
            raise AudioValidationError(f"Invalid model or feature configuration: {exc}") from exc

        # 4. Validate label_map.json
        try:
            with open(pkg_dir / "label_map.json", "r", encoding="utf-8") as f:
                label_map = json.load(f)
            if label_map != {"0": "genuine", "1": "spoof"}:
                raise AudioValidationError(f"Incompatible label_map.json: {label_map}")
        except AudioValidationError:
            raise
        except Exception as exc:
            raise AudioValidationError(f"Invalid label_map.json: {exc}") from exc

        # 5. Validate feature dimension consistency
        meta_num_feats = int(meta_data.get("num_features", -1))
        if meta_num_feats != feat_cfg.expected_feature_dim:
            raise AudioValidationError(
                f"Feature dimension mismatch: metadata specifies {meta_num_feats}, "
                f"but feature_config expects {feat_cfg.expected_feature_dim}."
            )

        # 6. Enforce synthetic artifact isolation rule
        if meta_data.get("is_synthetic", False) and meta_data.get("is_production_approved", False):
            raise AudioValidationError(
                "Security policy violation: synthetic model artifact cannot be marked production-approved."
            )

        # 7. Safe to deserialize now that integrity & config are verified
        bundle = joblib.load(weights_file)
        instance = cls(config)
        instance.classifier = bundle["classifier"]
        instance.scaler = bundle["scaler"]
        instance.feature_names = bundle.get("feature_names", [])
        instance.is_fitted = True

        if len(instance.feature_names) != feat_cfg.expected_feature_dim:
            raise AudioValidationError(
                f"Loaded model feature count ({len(instance.feature_names)}) does not match "
                f"feature_config ({feat_cfg.expected_feature_dim})."
            )

        return instance, meta_data
