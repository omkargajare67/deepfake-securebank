"""Safe model artifact discovery, containment validation, and loading for video deepfake detection.

Ensures:
- Strict path traversal defenses against model directory escapes.
- Cryptographic SHA-256 checksum verification on weights packages.
- Metadata and architecture compatibility validation.
- Separation of experimental / synthetic test models from production models.
- Thread-safe in-memory caching to avoid redundant disk I/O on CPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai.video.training.model import ModelConfig, VideoDeepfakeClassifier
from backend.core.exceptions import (
    ExperimentalModelRejectedError,
    ModelNotAvailableError,
    ModelValidationError,
)

logger = logging.getLogger("securebank.video.model_loader")


@dataclass
class ModelArtifactInfo:
    """Validated metadata summary of a discovered model artifact package."""
    model_dir: Path
    model_name: str
    version: str
    architecture: str
    is_synthetic: bool
    is_production_approved: bool
    num_features: int
    checksum_sha256: str
    saved_at_utc: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    lifecycle_status: str = "EXPERIMENTAL"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["model_dir"] = str(self.model_dir)
        return d


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Computes SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def resolve_contained_model_path(base_dir: Path | str, subpath: Path | str) -> Path:
    """Resolves subpath ensuring it remains strictly contained within base_dir.
    
    Prevents path traversal attacks (e.g., ../../etc/passwd or symlink escapes).
    """
    base = Path(base_dir).resolve()
    target = (base / subpath).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ModelValidationError(
            "Model path traversal detected: resolved location lies outside trusted model directory."
        ) from exc
    return target


def validate_artifact_package(model_dir: Path | str, base_dir: Optional[Path | str] = None) -> ModelArtifactInfo:
    """Validates structural integrity, metadata, and checksums of a model artifact directory.
    
    Expected files in model_dir:
    - model.joblib: weights and scaler bundle
    - config.json: architecture parameters
    - label_map.json: categorical label dictionary
    - metadata.json: model name, version, is_synthetic flag, checksum
    """
    pkg_dir = Path(model_dir).resolve()

    if base_dir is not None:
        base = Path(base_dir).resolve()
        try:
            pkg_dir.relative_to(base)
        except ValueError as exc:
            raise ModelValidationError(
                "Model path traversal detected: artifact directory lies outside trusted root."
            ) from exc

    if not pkg_dir.is_dir():
        raise ModelValidationError(f"Model artifact path '{pkg_dir.name}' is not a directory.")

    weights_file = pkg_dir / "model.joblib"
    config_file = pkg_dir / "config.json"
    label_map_file = pkg_dir / "label_map.json"
    metadata_file = pkg_dir / "metadata.json"

    required_files = [
        ("weights", weights_file),
        ("config", config_file),
        ("label_map", label_map_file),
        ("metadata", metadata_file),
    ]

    for label, fpath in required_files:
        if not fpath.is_file():
            raise ModelValidationError(
                f"Model artifact package is incomplete: missing required file '{fpath.name}' ({label})."
            )

    # 1. Parse and validate config
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        cfg = ModelConfig(**cfg_data)
        cfg.validate()
    except Exception as exc:
        raise ModelValidationError(f"Invalid model configuration in '{config_file.name}': {exc}") from exc

    # 2. Parse and validate metadata
    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            meta_data = json.load(f)
    except Exception as exc:
        raise ModelValidationError(f"Invalid metadata JSON in '{metadata_file.name}': {exc}") from exc

    model_name = meta_data.get("model_name", "video_deepfake_detector")
    version = meta_data.get("version", "1.0.0")
    is_synthetic = bool(meta_data.get("is_synthetic", False))
    saved_at_utc = meta_data.get("saved_at_utc")
    num_features = int(meta_data.get("num_features", 64))

    # 3. Calculate and verify weights checksum
    actual_sha256 = compute_file_sha256(weights_file)
    expected_sha256 = meta_data.get("checksum_sha256")
    if expected_sha256:
        if actual_sha256.lower() != expected_sha256.lower():
            raise ModelValidationError(
                f"Model weights integrity failure: SHA-256 mismatch for '{weights_file.name}'. "
                f"Expected {expected_sha256[:12]}..., got {actual_sha256[:12]}..."
            )

    # Production approval requires non-synthetic training on validated datasets
    is_production_approved = bool(meta_data.get("is_production_approved", False) and not is_synthetic)

    return ModelArtifactInfo(
        model_dir=pkg_dir,
        model_name=model_name,
        version=version,
        architecture=cfg.architecture,
        is_synthetic=is_synthetic,
        is_production_approved=is_production_approved,
        num_features=num_features,
        checksum_sha256=actual_sha256,
        saved_at_utc=saved_at_utc,
        config=cfg_data,
    )


def discover_model_artifacts(base_dir: Path | str) -> List[ModelArtifactInfo]:
    """Scans base_dir for valid model artifact packages."""
    base = Path(base_dir).resolve()
    if not base.exists() or not base.is_dir():
        return []

    discovered: List[ModelArtifactInfo] = []

    # Check if base_dir itself is a model package
    if (base / "model.joblib").is_file() and (base / "config.json").is_file():
        try:
            info = validate_artifact_package(base, base_dir=base.parent)
            discovered.append(info)
        except ModelValidationError as exc:
            logger.warning("Base model directory '%s' failed validation: %s", base.name, exc)

    # Check immediate subdirectories
    for child in base.iterdir():
        if child.is_dir() and (child / "model.joblib").is_file() and (child / "config.json").is_file():
            try:
                info = validate_artifact_package(child, base_dir=base)
                discovered.append(info)
            except ModelValidationError as exc:
                logger.warning("Subdirectory '%s' failed model validation: %s", child.name, exc)

    return discovered


class ModelManager:
    """Thread-safe registry and cache for video inference models."""

    def __init__(self, base_dir: Path | str = "models/video") -> None:
        self.base_dir = Path(base_dir).resolve()
        self._lock = threading.Lock()
        self._cached_instances: Dict[str, VideoDeepfakeClassifier] = {}
        self._cached_info: Dict[str, ModelArtifactInfo] = {}

    def clear_cache(self) -> None:
        """Clears cached model instances."""
        with self._lock:
            self._cached_instances.clear()
            self._cached_info.clear()

    def get_model_status(
        self,
        target_name: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Returns safe model status without disclosing internal filesystem paths."""
        artifacts = discover_model_artifacts(self.base_dir)

        if not artifacts:
            return {
                "available": False,
                "model_name": None,
                "model_version": None,
                "architecture": None,
                "is_production_approved": False,
                "is_synthetic": False,
                "status_message": "No model artifact found in configured model storage.",
            }

        # Filter by name/version if requested, or take first
        selected = artifacts[0]
        if target_name:
            matches = [a for a in artifacts if a.model_name == target_name]
            if matches:
                selected = matches[0]
                if target_version:
                    v_matches = [m for m in matches if m.version == target_version]
                    if v_matches:
                        selected = v_matches[0]

        status_msg = (
            "Model is validated and ready for production inference."
            if selected.is_production_approved
            else (
                "Model is a synthetic/experimental artifact; production inference is disabled."
                if selected.is_synthetic
                else "Model is pending production approval."
            )
        )

        return {
            "available": True,
            "model_name": selected.model_name,
            "model_version": selected.version,
            "architecture": selected.architecture,
            "is_production_approved": selected.is_production_approved,
            "is_synthetic": selected.is_synthetic,
            "status_message": status_msg,
        }

    def load_active_model(
        self,
        allow_experimental: bool = False,
        target_name: Optional[str] = None,
        target_version: Optional[str] = None,
    ) -> tuple[VideoDeepfakeClassifier, ModelArtifactInfo]:
        """Loads and caches the active video deepfake classifier.
        
        Raises:
            ModelNotAvailableError: If no valid model package is found.
            ExperimentalModelRejectedError: If active model is synthetic and allow_experimental is False.
        """
        cache_key = f"{target_name or 'default'}:{target_version or 'default'}:{allow_experimental}"

        with self._lock:
            if cache_key in self._cached_instances and cache_key in self._cached_info:
                return self._cached_instances[cache_key], self._cached_info[cache_key]

            artifacts = discover_model_artifacts(self.base_dir)
            if not artifacts:
                raise ModelNotAvailableError(
                    "Video deepfake detection model is not available. No valid model artifacts discovered."
                )

            selected = artifacts[0]
            if target_name:
                matches = [a for a in artifacts if a.model_name == target_name]
                if not matches:
                    raise ModelNotAvailableError(f"Model '{target_name}' not found.")
                selected = matches[0]
                if target_version:
                    v_matches = [m for m in matches if m.version == target_version]
                    if not v_matches:
                        raise ModelNotAvailableError(
                            f"Model '{target_name}' version '{target_version}' not found."
                        )
                    selected = v_matches[0]

            if selected.is_synthetic and not allow_experimental:
                raise ExperimentalModelRejectedError(
                    f"Model '{selected.model_name}' (v{selected.version}) is a synthetic/experimental artifact. "
                    "Production inference is strictly disabled for non-production weights."
                )

            classifier = VideoDeepfakeClassifier.load(selected.model_dir)

            self._cached_instances[cache_key] = classifier
            self._cached_info[cache_key] = selected

            return classifier, selected


# Default process-level model manager instance
_default_manager: Optional[ModelManager] = None
_manager_lock = threading.Lock()


def get_default_model_manager(base_dir: Optional[Path | str] = None) -> ModelManager:
    """Returns singleton ModelManager for the application."""
    global _default_manager
    with _manager_lock:
        from backend.core.config import get_settings

        target_dir = Path(base_dir or get_settings().video_model_dir).resolve()
        if _default_manager is None or target_dir != _default_manager.base_dir:
            _default_manager = ModelManager(base_dir=target_dir)
        return _default_manager

