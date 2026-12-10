"""Audio deepfake inference package for DeepFake SecureBank."""

from ai.audio.inference.model_loader import (
    AudioModelArtifactInfo,
    AudioModelManager,
    discover_audio_model_artifacts,
    get_default_audio_model_manager,
    inspect_audio_artifact_metadata,
)
from ai.audio.inference.service import (
    AudioInferenceOutput,
    AudioInferenceService,
)

__all__ = [
    "AudioModelArtifactInfo",
    "AudioModelManager",
    "discover_audio_model_artifacts",
    "get_default_audio_model_manager",
    "inspect_audio_artifact_metadata",
    "AudioInferenceOutput",
    "AudioInferenceService",
]
