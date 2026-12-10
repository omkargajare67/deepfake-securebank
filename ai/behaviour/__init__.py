"""Behavioural signal analysis package for DeepFake SecureBank."""

from ai.behaviour.extractor import BehaviourFeatureExtractor
from ai.behaviour.schemas import (
    BehaviourAssessment,
    BehaviourConfig,
    BehaviourDataQualityStatus,
    BehaviourEvent,
    BehaviourFeatures,
    BehaviourSignalStatus,
    FeatureContribution,
)
from ai.behaviour.scorer import BehaviourScorer
from ai.behaviour.service import BehaviourSignalService

__all__ = [
    "BehaviourSignalStatus",
    "BehaviourDataQualityStatus",
    "BehaviourConfig",
    "BehaviourEvent",
    "BehaviourFeatures",
    "FeatureContribution",
    "BehaviourAssessment",
    "BehaviourFeatureExtractor",
    "BehaviourScorer",
    "BehaviourSignalService",
]
