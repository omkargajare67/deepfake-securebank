"""Typed schemas, configuration, and enums for multimodal fusion and risk assessment."""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class ModalityName(str, enum.Enum):
    """Supported biometric and behavioural modalities."""

    VIDEO = "video"
    AUDIO = "audio"
    LIVENESS = "liveness"
    BEHAVIOUR = "behaviour"


class ModalityAvailability(str, enum.Enum):
    """Availability and validity classification for a single modality input."""

    VALID = "valid"
    MISSING = "missing"
    FAILED = "failed"
    INVALID = "invalid"
    INCONCLUSIVE = "inconclusive"


class FusionStatus(str, enum.Enum):
    """Outcome status of multimodal fusion execution."""

    ASSESSMENT_AVAILABLE = "experimental_assessment_available"
    INCONCLUSIVE_INSUFFICIENT_EVIDENCE = "inconclusive_insufficient_evidence"
    INCONCLUSIVE_UNRELIABLE_INPUTS = "inconclusive_unreliable_inputs"
    FAILED = "failed"


class FusionSignalBand(str, enum.Enum):
    """Experimental aggregate risk signal band (not a fraud probability or auth decision)."""

    LOW = "low_risk_signal"
    MODERATE = "moderate_risk_signal"
    ELEVATED = "elevated_risk_signal"
    INCONCLUSIVE = "inconclusive"


@dataclass
class FusionConfig:
    """Configurable, bounded parameters for deterministic multimodal fusion."""

    weights: Dict[str, float] = field(
        default_factory=lambda: {
            ModalityName.VIDEO.value: 0.35,
            ModalityName.AUDIO.value: 0.35,
            ModalityName.LIVENESS.value: 0.20,
            ModalityName.BEHAVIOUR.value: 0.10,
        }
    )
    min_valid_modalities: int = 1
    min_active_weight: float = 0.20  # Prevents a single low-weight signal (e.g. behaviour=0.10) from driving fusion alone
    moderate_threshold: float = 0.35
    elevated_threshold: float = 0.65

    def validate(self) -> None:
        expected_keys = {m.value for m in ModalityName}
        if set(self.weights.keys()) != expected_keys:
            raise ValueError(f"Fusion weights must contain exactly keys {sorted(expected_keys)}.")
        for k, w in self.weights.items():
            if not isinstance(w, (int, float)) or not (0.0 <= float(w) <= 1.0):
                raise ValueError(f"Weight for '{k}' must be in [0.0, 1.0], got {w}.")
        total_w = sum(self.weights.values())
        if not (0.999 <= total_w <= 1.001):
            raise ValueError(f"Fusion weights must sum to 1.0, got {total_w:.4f}.")
        if self.min_valid_modalities < 1 or self.min_valid_modalities > 4:
            raise ValueError("min_valid_modalities must be between 1 and 4.")
        if not (0.0 < self.min_active_weight <= 1.0):
            raise ValueError("min_active_weight must be in (0.0, 1.0].")
        if not (0.0 < self.moderate_threshold < self.elevated_threshold < 1.0):
            raise ValueError("Thresholds must satisfy 0 < moderate_threshold < elevated_threshold < 1.")


@dataclass
class ModalityInput:
    """Normalized representation of a persisted modality analysis record."""

    modality: ModalityName
    present: bool = False
    analysis_id: Optional[str] = None
    execution_status: Optional[str] = None  # "completed", "failed", "pending"
    predicted_class: Optional[str] = None
    raw_score: Optional[float] = None  # Video/Audio fake_prob, Liveness liveness_score, Behaviour behaviour_score
    is_synthetic: bool = False
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False


@dataclass
class ModalityContribution:
    """Explainable per-modality inclusion/exclusion record generated during fusion."""

    modality: str
    availability: str
    contributed: bool
    exclusion_reason: Optional[str]
    raw_status: Optional[str]
    normalized_risk_indicator: Optional[float]
    configured_weight: float
    effective_weight: float
    weighted_contribution: float
    is_synthetic: bool
    is_experimental: bool
    is_calibrated: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusionAssessment:
    """Complete, explainable multimodal fusion assessment."""

    fusion_status: FusionStatus
    signal_band: FusionSignalBand
    aggregate_risk_indicator: Optional[float]  # [0.0, 1.0] uncalibrated experimental indicator (None if inconclusive)
    data_quality_status: str  # "complete", "partial", "insufficient", "unreliable"
    coverage_ratio: float
    valid_modalities_count: int
    total_modalities_count: int
    modality_breakdown: List[ModalityContribution]
    reasons: List[str]
    method_version: str
    is_synthetic: bool
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    is_multimodal_consensus: bool = False
    execution_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["fusion_status"] = self.fusion_status.value
        d["signal_band"] = self.signal_band.value
        return d
