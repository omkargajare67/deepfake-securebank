"""Evidence validation for the Authentication Decision Engine."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from ai.decision.schemas import (
    DecisionPolicyConfig,
    EvidenceItem,
    EvidenceValidationResult,
)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class EvidenceValidator:
    """Validates freshness, integrity, calibration, and approval of candidate evidence."""

    def __init__(self, policy: DecisionPolicyConfig) -> None:
        self.policy = policy

    def validate_item(
        self,
        item: Optional[EvidenceItem],
        expected_session_id: str,
        analysis_type_label: str,
        reference_time: datetime,
    ) -> EvidenceValidationResult:
        """Validate a candidate modality or fusion record against strict production safety policy."""
        if item is None:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=None,
                included=False,
                availability="missing",
                reason_code=f"MISSING_{analysis_type_label.upper()}",
                reason=f"No {analysis_type_label} record exists for this session; missing evidence is never treated as fraud.",
            )

        if str(item.session_id) != str(expected_session_id):
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="invalid",
                reason_code="SESSION_MISMATCH",
                reason=f"{analysis_type_label} record does not belong to target session.",
            )

        status_lower = (item.status or "").strip().lower()
        if status_lower == "failed":
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="failed",
                reason_code=f"FAILED_{analysis_type_label.upper()}",
                reason=f"{analysis_type_label} analysis failed; failed analysis is never treated as fraud.",
            )
        if status_lower != "completed":
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="invalid",
                reason_code=f"INCOMPLETE_{analysis_type_label.upper()}",
                reason=f"{analysis_type_label} analysis is in non-completed state '{item.status}'.",
            )

        pred_upper = (item.predicted_class or "").strip().upper()
        if pred_upper == "INCONCLUSIVE":
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="inconclusive",
                reason_code=f"INCONCLUSIVE_{analysis_type_label.upper()}",
                reason=f"{analysis_type_label} returned INCONCLUSIVE; excluded without penalty.",
            )

        # Freshness check
        if item.created_at is None:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="stale",
                reason_code="MISSING_TIMESTAMP",
                reason=f"{analysis_type_label} record lacks a creation timestamp.",
            )
        ref_utc = _ensure_utc(reference_time)
        created_utc = _ensure_utc(item.created_at)
        age_seconds = (ref_utc - created_utc).total_seconds()
        if age_seconds > self.policy.max_evidence_age_seconds or age_seconds < -60.0:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="stale",
                reason_code=f"STALE_{analysis_type_label.upper()}",
                reason=(
                    f"{analysis_type_label} evidence age ({age_seconds:.1f}s) is outside the "
                    f"allowed freshness window ([0, {self.policy.max_evidence_age_seconds}s])."
                ),
            )

        # Score validity
        if item.raw_score is None or not isinstance(item.raw_score, (int, float)):
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="invalid",
                reason_code=f"MISSING_SCORE_{analysis_type_label.upper()}",
                reason=f"{analysis_type_label} record is missing a numeric score.",
            )
        val = float(item.raw_score)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="invalid",
                reason_code=f"INVALID_SCORE_{analysis_type_label.upper()}",
                reason=f"{analysis_type_label} score ({item.raw_score}) is outside [0.0, 1.0].",
            )

        # Multimodal partial-evidence guard (Audit 3: AUDIT-03-FUS-02)
        if analysis_type_label == "multimodal":
            dq = (item.data_quality_status or "").lower()
            if dq in ("insufficient", "unreliable"):
                return EvidenceValidationResult(
                    analysis_type="multimodal",
                    analysis_id=item.analysis_id,
                    included=False,
                    availability="inconclusive",
                    reason_code="MULTIMODAL_INSUFFICIENT_QUALITY",
                    reason=f"Multimodal fusion data_quality_status='{dq}' cannot support a decision.",
                )
            if self.policy.require_multimodal_consensus:
                vm = item.valid_modalities_count or 0
                cov = item.coverage_ratio or 0.0
                if vm < self.policy.min_valid_modalities or cov < self.policy.min_coverage_ratio:
                    return EvidenceValidationResult(
                        analysis_type="multimodal",
                        analysis_id=item.analysis_id,
                        included=False,
                        availability="excluded_partial",
                        reason_code="PARTIAL_MULTIMODAL_EVIDENCE",
                        reason=(
                            f"Partial fusion evidence (valid_modalities={vm} < {self.policy.min_valid_modalities} "
                            f"or coverage={cov:.2f} < {self.policy.min_coverage_ratio:.2f}) "
                            "does not satisfy multimodal consensus policy."
                        ),
                    )

        # Trust & calibration guards (Audit 3: AUDIT-03-FUS-01)
        if self.policy.reject_synthetic and item.is_synthetic:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="excluded_untrusted",
                reason_code="SYNTHETIC_EVIDENCE_REJECTED",
                reason=f"{analysis_type_label} result was generated by a synthetic model/fixture.",
            )
        if self.policy.reject_experimental and item.is_experimental:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="excluded_untrusted",
                reason_code="EXPERIMENTAL_EVIDENCE_REJECTED",
                reason=f"{analysis_type_label} result is experimental and not approved for automated decisions.",
            )
        if self.policy.require_calibrated and not item.is_calibrated:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="excluded_untrusted",
                reason_code="UNCALIBRATED_EVIDENCE_REJECTED",
                reason=f"{analysis_type_label} score is uncalibrated and cannot be treated as a probability.",
            )
        if self.policy.require_production_approved and not item.is_production_approved:
            return EvidenceValidationResult(
                analysis_type=analysis_type_label,
                analysis_id=item.analysis_id,
                included=False,
                availability="excluded_untrusted",
                reason_code="UNAPPROVED_MODEL_REJECTED",
                reason=f"{analysis_type_label} model is not production-approved.",
            )

        return EvidenceValidationResult(
            analysis_type=analysis_type_label,
            analysis_id=item.analysis_id,
            included=True,
            availability="valid_trusted",
            reason_code=f"VALID_{analysis_type_label.upper()}",
            reason=f"{analysis_type_label} passed freshness, calibration, and production-approval checks.",
        )
