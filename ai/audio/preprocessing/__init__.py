"""Audio preprocessing and forensic feature extraction package for DeepFake SecureBank."""

from ai.audio.preprocessing.feature_extractor import (
    AudioFeatureConfig,
    AudioFeatureExtractor,
    AudioFeatures,
    AudioPreprocessingError,
    decode_audio_file,
)

__all__ = [
    "AudioFeatureConfig",
    "AudioFeatureExtractor",
    "AudioFeatures",
    "AudioPreprocessingError",
    "decode_audio_file",
]
