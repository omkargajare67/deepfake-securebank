"""Configuration, enums, and typed data models for facial liveness detection."""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class LivenessStatus(str, enum.Enum):
    """Categorical facial liveness assessment."""

    LIVE = "LIVE"
    SPOOF = "SPOOF"
    INCONCLUSIVE = "INCONCLUSIVE"


class FaceQualityStatus(str, enum.Enum):
    """Face detection and frame quality diagnostic status."""

    OK = "ok"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    TINY_FACE = "tiny_face"
    BLURRY = "blurry"
    POOR_LIGHTING = "poor_lighting"
    INCONSISTENT = "inconsistent"
    DECODE_FAILED = "decode_failed"


@dataclass
class LivenessConfig:
    """Centralized, bounded configuration for CPU-compatible facial liveness analysis."""

    num_frames: int = 12
    target_width: int = 160
    target_height: int = 160
    max_frames_limit: int = 32
    max_video_duration_seconds: float = 300.0
    min_face_area_ratio: float = 0.02
    max_face_area_ratio: float = 0.90
    min_blur_variance: float = 0.0002
    min_luminance: float = 0.08
    max_luminance: float = 0.95
    min_valid_face_frame_ratio: float = 0.50
    max_box_jitter_ratio: float = 0.35
    live_threshold: float = 0.55
    spoof_threshold: float = 0.35
    require_trained_model: bool = False

    def validate(self) -> None:
        if not (2 <= self.num_frames <= self.max_frames_limit):
            raise ValueError(
                f"num_frames ({self.num_frames}) must be between 2 and {self.max_frames_limit}."
            )
        if self.target_width <= 0 or self.target_height <= 0:
            raise ValueError("Target frame dimensions must be positive.")
        if not (0.0 < self.spoof_threshold < self.live_threshold < 1.0):
            raise ValueError(
                f"Thresholds must satisfy 0 < spoof_threshold ({self.spoof_threshold}) "
                f"< live_threshold ({self.live_threshold}) < 1."
            )


@dataclass
class FaceBox:
    """Normalized bounding box and quality metrics for a detected face region (no pixels stored)."""

    x: int
    y: int
    width: int
    height: int
    area_ratio: float
    blur_score: float
    luminance: float


@dataclass
class FaceQualityReport:
    """Aggregated face detection and quality evaluation across sampled frames."""

    quality_status: FaceQualityStatus
    face_detected: bool
    frames_evaluated: int
    valid_face_frames: int
    mean_face_area_ratio: float
    mean_blur_score: float
    mean_luminance: float
    box_jitter_ratio: float
    valid_frame_indices: List[int] = field(default_factory=list)
    boxes: List[Optional[FaceBox]] = field(default_factory=list)
    reason: str = ""


@dataclass
class LivenessFeatureVector:
    """Extracted temporal and texture liveness signals."""

    temporal_consistency: float
    natural_variation: float
    motion_smoothness: float
    high_freq_texture_ratio: float
    luminance_flicker: float
    num_transitions: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LivenessAssessment:
    """Structured output of the facial liveness analysis subsystem."""

    liveness_status: LivenessStatus
    liveness_score: Optional[float]  # None when INCONCLUSIVE / quality failure
    face_detected: bool
    quality_status: FaceQualityStatus
    frames_analyzed: int
    method_version: str
    is_synthetic: bool
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    signals_summary: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    challenge_id: Optional[str] = None
    challenge_type: Optional[str] = None
    challenge_completed: Optional[bool] = None
    presentation_attack_suspected: bool = False
    presentation_attack_indicators: List[str] = field(default_factory=list)
    model_loaded: bool = False
    preprocessing_succeeded: bool = True
    inference_completed: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["liveness_status"] = self.liveness_status.value
        d["quality_status"] = self.quality_status.value
        return d
