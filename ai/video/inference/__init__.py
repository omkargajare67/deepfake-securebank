"""Video deepfake detection inference package."""

from ai.video.inference.model_loader import (
    ModelArtifactInfo,
    ModelManager,
    discover_model_artifacts,
    get_default_model_manager,
    validate_artifact_package,
)
from ai.video.inference.service import (
    VideoInferenceOutput,
    VideoInferenceService,
)

__all__ = [
    "ModelArtifactInfo",
    "ModelManager",
    "VideoInferenceOutput",
    "VideoInferenceService",
    "discover_model_artifacts",
    "get_default_model_manager",
    "validate_artifact_package",
]
