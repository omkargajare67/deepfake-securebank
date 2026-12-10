"""Multimodal fusion and risk engine package for DeepFake SecureBank."""

from ai.fusion.engine import MultimodalFusionEngine
from ai.fusion.normalizer import ModalityNormalizer
from ai.fusion.schemas import (
    FusionAssessment,
    FusionConfig,
    FusionSignalBand,
    FusionStatus,
    ModalityAvailability,
    ModalityContribution,
    ModalityInput,
    ModalityName,
)

__all__ = [
    "ModalityName",
    "ModalityAvailability",
    "FusionStatus",
    "FusionSignalBand",
    "FusionConfig",
    "ModalityInput",
    "ModalityContribution",
    "FusionAssessment",
    "ModalityNormalizer",
    "MultimodalFusionEngine",
]
