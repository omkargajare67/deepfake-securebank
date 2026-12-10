"""Safe audio model artifact discovery, containment validation, caching, and loading.

Reuses Step 11's AudioDeepfakeClassifier.validate_and_load() for:
- Path traversal defenses (resolve_contained_audio_model_path).
- SHA-256 checksum verification BEFORE joblib.load().
- Feature configuration & dimension compatibility verification.
- Strict isolation of synthetic/experimental artifacts from production inference.
- Thread-safe in-memory caching with checksum-based invalidation.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai.audio.data.exceptions import AudioSecurityValidationError, AudioValidationError
from ai.audio.preprocessing.feature_extractor import AudioFeatureConfig
from ai.audio.training.model import (
    AudioDeepfakeClassifier,
    AudioModelConfig,
    _compute_file_sha256,
)
from backend.core.exceptions import (
    ExperimentalModelRejectedError,
    ModelNotAvailableError,
    ModelValidationError,
)

logger = logging.getLogger("securebank.audio.model_loader")


@dataclass
class AudioModelArtifactInfo:
    """Validated metadata summary of a discovered audio model artifact package."""

    model_dir: Path
    model_name: str
    model_version: str
    architecture: str
    is_synthetic: bool
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    num_features: int
    checksum_sha256: str
    decision_threshold: float
    feature_config: Dict[str, Any]
    saved_at_utc: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["model_dir"] = str(self.model_dir)
        return d


def inspect_audio_artifact_metadata(
    model_dir: Path | str,
    trusted_root: Path | str,
) -> AudioModelArtifactInfo:
    """Validate structural integrity, metadata, and SHA-256 of an audio model package without loading weights."""
    base = Path(trusted_root).resolve()
    pkg_dir = Path(model_dir).resolve()

    try:
        pkg_dir.relative_to(base)
    except ValueError as exc:
        raise ModelValidationError(
            "Audio model path traversal detected: artifact directory lies outside trusted root."
        ) from exc

    if not pkg_dir.is_dir():
        raise ModelValidationError(f"Audio model artifact path '{pkg_dir.name}' is not a directory.")

    required = ["model.joblib", "config.json", "feature_config.json", "label_map.json", "metadata.json"]
    for fname in required:
        if not (pkg_dir / fname).is_file():
            raise ModelValidationError(
                f"Incomplete audio model artifact package: missing '{fname}'."
            )

    try:
        with open(pkg_dir / "config.json", "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        cfg = AudioModelConfig(**cfg_data)
        cfg.validate()

        with open(pkg_dir / "feature_config.json", "r", encoding="utf-8") as f:
            feat_cfg_data = json.load(f)
        feat_cfg = AudioFeatureConfig(**feat_cfg_data)
        feat_cfg.validate()

        with open(pkg_dir / "label_map.json", "r", encoding="utf-8") as f:
            label_map = json.load(f)
        if label_map != {"0": "genuine", "1": "spoof"}:
            raise ValueError(f"Invalid label_map.json: {label_map}")

        with open(pkg_dir / "metadata.json", "r", encoding="utf-8") as f:
            meta_data = json.load(f)
    except Exception as exc:
        raise ModelValidationError(f"Invalid audio model configuration or metadata: {exc}") from exc

    expected_sha = meta_data.get("checksum_sha256")
    if not expected_sha or not isinstance(expected_sha, str):
        raise ModelValidationError("Audio model metadata missing required 'checksum_sha256'.")

    actual_sha = _compute_file_sha256(pkg_dir / "model.joblib")
    if actual_sha != expected_sha.lower():
        raise ModelValidationError(
            f"Audio model weights integrity failure: SHA-256 mismatch for '{pkg_dir.name}'."
        )

    num_features = int(meta_data.get("num_features", -1))
    if num_features != feat_cfg.expected_feature_dim:
        raise ModelValidationError(
            f"Audio model feature dimension mismatch: metadata={num_features}, "
            f"feature_config={feat_cfg.expected_feature_dim}."
        )

    is_synthetic = bool(meta_data.get("is_synthetic", False))
    is_experimental = bool(meta_data.get("is_experimental", is_synthetic))
    is_calibrated = bool(meta_data.get("is_calibrated", False))
    is_production_approved = bool(meta_data.get("is_production_approved", False) and not is_synthetic)

    return AudioModelArtifactInfo(
        model_dir=pkg_dir,
        model_name=str(meta_data.get("model_name", "audio_deepfake_detector")),
        model_version=str(meta_data.get("model_version", cfg.model_version)),
        architecture=cfg.architecture,
        is_synthetic=is_synthetic,
        is_experimental=is_experimental,
        is_calibrated=is_calibrated,
        is_production_approved=is_production_approved,
        num_features=num_features,
        checksum_sha256=actual_sha,
        decision_threshold=float(meta_data.get("decision_threshold", cfg.decision_threshold)),
        feature_config=feat_cfg_data,
        saved_at_utc=meta_data.get("saved_at_utc"),
    )


def discover_audio_model_artifacts(
    base_dir: Path | str,
    include_experimental_dir: bool = True,
) -> List[AudioModelArtifactInfo]:
    """Scan base_dir (and optionally experimental_synthetic/) for valid audio model packages."""
    base = Path(base_dir).resolve()
    if not base.exists() or not base.is_dir():
        return []

    candidate_dirs: List[Path] = []
    if (base / "model.joblib").is_file() and (base / "metadata.json").is_file():
        candidate_dirs.append(base)

    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        if child.name == "experimental_synthetic":
            if include_experimental_dir:
                for exp_child in sorted(child.iterdir()):
                    if exp_child.is_dir() and (exp_child / "model.joblib").is_file():
                        candidate_dirs.append(exp_child)
            continue
        if (child / "model.joblib").is_file():
            candidate_dirs.append(child)

    discovered: List[AudioModelArtifactInfo] = []
    for cdir in candidate_dirs:
        try:
            trusted = base.parent if cdir == base else base
            info = inspect_audio_artifact_metadata(cdir, trusted_root=trusted)
            discovered.append(info)
        except ModelValidationError as exc:
            logger.warning("Audio model directory '%s' failed validation: %s", cdir.name, exc)

    return discovered


class AudioModelManager:
    """Thread-safe registry and checksum-aware cache for audio deepfake models."""

    def __init__(self, base_dir: Path | str = "models/audio") -> None:
        self.base_dir = Path(base_dir).resolve()
        self._lock = threading.Lock()
        self._cached_instances: Dict[str, AudioDeepfakeClassifier] = {}
        self._cached_info: Dict[str, AudioModelArtifactInfo] = {}

    def clear_cache(self) -> None:
        with self._lock:
            self._cached_instances.clear()
            self._cached_info.clear()

    def _select_artifact(
        self,
        artifacts: List[AudioModelArtifactInfo],
        target_name: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> AudioModelArtifactInfo:
        if target_name:
            matches = [a for a in artifacts if a.model_name == target_name]
            if not matches:
                raise ModelNotAvailableError(f"Audio model '{target_name}' not found.")
            artifacts = matches
        if target_version:
            v_matches = [a for a in artifacts if a.model_version == target_version]
            if not v_matches:
                raise ModelNotAvailableError(
                    f"Audio model version '{target_version}' not found."
                )
            artifacts = v_matches

        # Prefer production-approved models first if multiple exist
        approved = [a for a in artifacts if a.is_production_approved]
        return approved[0] if approved else artifacts[0]

    def get_model_status(
        self,
        target_name: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return safe audio model status without leaking filesystem paths."""
        artifacts = discover_audio_model_artifacts(self.base_dir, include_experimental_dir=True)
        if not artifacts:
            return {
                "available": False,
                "model_name": None,
                "model_version": None,
                "architecture": None,
                "is_production_approved": False,
                "is_synthetic": False,
                "is_experimental": False,
                "is_calibrated": False,
                "status_message": "No validated audio model artifact found in configured model storage.",
            }

        try:
            selected = self._select_artifact(artifacts, target_name, target_version)
        except ModelNotAvailableError as exc:
            return {
                "available": False,
                "model_name": target_name,
                "model_version": target_version,
                "architecture": None,
                "is_production_approved": False,
                "is_synthetic": False,
                "is_experimental": False,
                "is_calibrated": False,
                "status_message": str(exc),
            }

        if selected.is_production_approved:
            status_msg = "Audio model is validated and approved for production inference."
        elif selected.is_synthetic:
            status_msg = (
                "Audio model is a synthetic/experimental artifact; production inference is disabled."
            )
        else:
            status_msg = "Audio model is experimental and pending production approval."

        return {
            "available": True,
            "model_name": selected.model_name,
            "model_version": selected.model_version,
            "architecture": selected.architecture,
            "is_production_approved": selected.is_production_approved,
            "is_synthetic": selected.is_synthetic,
            "is_experimental": selected.is_experimental,
            "is_calibrated": selected.is_calibrated,
            "status_message": status_msg,
        }

    def load_active_model(
        self,
        allow_experimental: bool = False,
        target_name: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> Tuple[AudioDeepfakeClassifier, AudioModelArtifactInfo]:
        """Load and cache a validated audio deepfake classifier.

        Never silently falls back to synthetic or unapproved models when allow_experimental is False.
        """
        with self._lock:
            artifacts = discover_audio_model_artifacts(
                self.base_dir, include_experimental_dir=allow_experimental
            )
            if not artifacts:
                # Check if only synthetic/experimental artifacts exist so we give a clear rejection
                exp_artifacts = discover_audio_model_artifacts(
                    self.base_dir, include_experimental_dir=True
                )
                if exp_artifacts and not allow_experimental:
                    raise ExperimentalModelRejectedError(
                        "Only synthetic/experimental audio models are available. "
                        "Production inference is disabled for non-approved models."
                    )
                raise ModelNotAvailableError(
                    "Audio deepfake detection model is not available. No valid model artifacts discovered."
                )

            selected = self._select_artifact(artifacts, target_name, target_version)

            if (selected.is_synthetic or selected.is_experimental or not selected.is_production_approved) and not allow_experimental:
                raise ExperimentalModelRejectedError(
                    f"Audio model '{selected.model_name}' (v{selected.model_version}) is not "
                    "production-approved. Set allow_experimental=true in non-production environments."
                )

            cache_key = (
                f"{selected.model_name}:{selected.model_version}:"
                f"{selected.checksum_sha256}:{allow_experimental}"
            )
            if cache_key in self._cached_instances and cache_key in self._cached_info:
                return self._cached_instances[cache_key], self._cached_info[cache_key]

            # Invalidate stale entries for the same model name/version if checksum changed
            stale_keys = [
                k for k in self._cached_instances
                if k.startswith(f"{selected.model_name}:{selected.model_version}:")
            ]
            for sk in stale_keys:
                self._cached_instances.pop(sk, None)
                self._cached_info.pop(sk, None)

            trusted = self.base_dir.parent if selected.model_dir == self.base_dir else self.base_dir
            try:
                classifier, _ = AudioDeepfakeClassifier.validate_and_load(
                    selected.model_dir, trusted_root=trusted
                )
            except (AudioValidationError, AudioSecurityValidationError) as exc:
                raise ModelValidationError(f"Failed to load audio model artifact: {exc}") from exc

            self._cached_instances[cache_key] = classifier
            self._cached_info[cache_key] = selected
            return classifier, selected


_default_audio_manager: Optional[AudioModelManager] = None
_audio_manager_lock = threading.Lock()


def get_default_audio_model_manager(base_dir: Optional[Path | str] = None) -> AudioModelManager:
    """Return singleton AudioModelManager for the application."""
    global _default_audio_manager
    with _audio_manager_lock:
        if _default_audio_manager is None or (
            base_dir is not None and Path(base_dir).resolve() != _default_audio_manager.base_dir
        ):
            from backend.core.config import get_settings
            dir_to_use = base_dir or get_settings().audio_model_dir
            _default_audio_manager = AudioModelManager(base_dir=dir_to_use)
        return _default_audio_manager
