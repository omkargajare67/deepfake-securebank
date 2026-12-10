"""Video preprocessing package for DeepFake SecureBank."""

from __future__ import annotations

from ai.video.preprocessing.frame_extractor import (
    ExtractedVideoPayload,
    FrameExtractionConfig,
    VideoFrameExtractor,
    VideoPreprocessingError,
)

__all__ = [
    "FrameExtractionConfig",
    "ExtractedVideoPayload",
    "VideoFrameExtractor",
    "VideoPreprocessingError",
]
