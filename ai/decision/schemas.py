"""Typed schemas, enums, and policy configuration for the Authentication Decision Engine."""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field, field
from datetime import datetime
from typing import Any, Dict, List, Optional


class DecisionStatus(str, enum.Enum):
    """Policy decision statuses for banking authentication assessment."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    ABSTAIN = "ABSTAIN"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    STEP_UP_REQUIRED = "STEP_UP_REQUIRED"


class SafeNextAction(str, enum.Enum):
    """Recommended safe next operational action."""

    MANUAL_HUMAN_REVIEW = "manual_human_review"
    INDEPENDENT_STEP_UP_VERIFICATION = "independent_step_up_verification"
    NONE_FINALIZED = "none_finalized"


class EvidenceQuality(str, enum.Enum):
    """Overall trustworthiness and calibration quality of available evidence."""

    PRODUCTION_GRADE = "production_grade"
    PARTIAL = "partial"
    EXPERIMENTAL_ONLY = "experimental_only"
    UNTRUSTED_OR_STALE = "untrusted_or_stale"
    NONE = "none"


@dataclass
class DecisionPolicyConfig:
    """Configurable, validated policy ruleset for authentication decisions."""

    policy_version: str = "policy_abstention_v1.0"
    require_calibrated: bool = True
    require_production_approved: bool = True
    reject_synthetic: bool = True
    reject_experimental: bool = True
    require_multimodal_consensus: bool = True
    min_valid_modalities: int = 2
    min_coverage_ratio: float = 0.50
    max_evidence_age_seconds: int = 900  # 15 minutes freshness window
    approve_risk_threshold: float = 0.25
    reject_risk_threshold: float = 0.75
    step_up_available: bool = False
    prefer_review_on_elevated_experimental: bool = True

    def validate(self) -> None:
        if not self.policy_version.strip():
            raise ValueError("policy_version cannot be empty.")
        if not (1 <= self.min_valid_modalities <= 4):
            raise ValueError("min_valid_modalities must be between 1 and 4.")
        if not (0.0 < self.min_coverage_ratio <= 1.0):
            raise ValueError("min_coverage_ratio must be in (0.0, 1.0].")
        if self.max_evidence_age_seconds <= 0:
            raise ValueError("max_evidence_age_seconds must be > 0.")
        if not (0.0 < self.approve_risk_threshold < self.reject_risk_threshold < 1.0):
            raise ValueError("Thresholds must satisfy 0 < approve_risk_threshold < reject_risk_threshold < 1.")


@dataclass
class EvidenceItem:
    """Server-side analysis record evaluated as candidate decision evidence."""

    analysis_id: str
    session_id: str
    analysis_type: str  # "video", "audio", "liveness", "behaviour", "multimodal"
    status: str         # "completed", "failed", "pending"
    predicted_class: Optional[str] = None
    raw_score: Optional[float] = None
    is_synthetic: bool = False
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    data_quality_status: Optional[str] = None
    coverage_ratio: Optional[float] = None
    valid_modalities_count: Optional[int] = None
    created_at: Optional[datetime] = None


@dataclass
class EvidenceValidationResult:
    """Inclusion/exclusion record for a single candidate evidence item."""

    analysis_type: str
    analysis_id: Optional[str]
    included: bool
    availability: str  # "valid_trusted", "excluded_untrusted", "missing", "failed", "inconclusive", "stale", "invalid"
    reason_code: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuthenticationDecisionAssessment:
    """Complete, explainable authentication decision assessment."""

    decision_status: DecisionStatus
    safe_next_action: SafeNextAction
    evidence_quality: EvidenceQuality
    modality_availability: Dict[str, str]
    evidence_summary: Dict[str, Any]
    inclusion_exclusion_reasons: List[EvidenceValidationResult]
    decision_reasons: List[str]
    reason_codes: List[str]
    risk_score_100: Optional[float]  # None unless calibrated & production-approved policy succeeds
    policy_version: str
    decided_at_utc: str
    is_experimental: bool
    is_calibrated: bool
    is_production_approved: bool
    ai_fake_probability: Optional[float] = None
    ai_real_probability: Optional[float] = None
    ai_suggested_verdict: Optional[str] = None
    probability_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "real_max_fake_probability": 0.25,
            "fake_min_fake_probability": 0.75,
        }
    )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["decision_status"] = self.decision_status.value
        d["safe_next_action"] = self.safe_next_action.value
        d["evidence_quality"] = self.evidence_quality.value
        return d
