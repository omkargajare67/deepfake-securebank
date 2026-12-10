"""Audio deepfake model training package for DeepFake SecureBank."""

from ai.audio.training.dataset import (
    AUDIO_LABEL_TO_INT,
    INT_TO_AUDIO_LABEL,
    AudioDatasetLoader,
    AudioDatasetPartitions,
    LoadedAudioBatch,
)
from ai.audio.training.model import (
    VALID_AUDIO_ARCHITECTURES,
    AudioDeepfakeClassifier,
    AudioModelConfig,
    resolve_contained_audio_model_path,
)
from ai.audio.training.trainer import (
    AudioModelTrainer,
    AudioTrainingConfig,
    AudioTrainingRunResult,
)

__all__ = [
    "AUDIO_LABEL_TO_INT",
    "INT_TO_AUDIO_LABEL",
    "AudioDatasetLoader",
    "AudioDatasetPartitions",
    "LoadedAudioBatch",
    "VALID_AUDIO_ARCHITECTURES",
    "AudioModelConfig",
    "AudioDeepfakeClassifier",
    "resolve_contained_audio_model_path",
    "AudioTrainingConfig",
    "AudioTrainingRunResult",
    "AudioModelTrainer",
]
