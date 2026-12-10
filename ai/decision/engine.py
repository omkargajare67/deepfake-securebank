"""Deterministic, abstention-first Authentication Decision Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

from ai.decision.schemas import (
    AuthenticationDecisionAssessment,
    DecisionPolicyConfig,
    DecisionStatus,
    EvidenceItem,
    EvidenceQuality,
    EvidenceValidationResult,
    SafeNextAction,
)
from ai.decision.validator import EvidenceValidator

_ELEVATED_CLASSES = {
    "elevated_risk_signal",
    "manipulated",
    "spoof",
    "suspected_spoof",
    "anomalous",
    "elevated_risk",
    "high_risk",
}


class AuthenticationDecisionEngine:
    """Evaluates trusted server-side evidence against strict authentication safety policy."""

    def __init__(self, policy: Optional[DecisionPolicyConfig] = None) -> None:
        self.policy = policy or DecisionPolicyConfig()
        self.policy.validate()
        self.validator = EvidenceValidator(self.policy)

    def evaluate(
        self,
        session_id: str,
        modality_items: Dict[str, Optional[EvidenceItem]],
        fusion_item: Optional[EvidenceItem] = None,
        reference_time: Optional[datetime] = None,
    ) -> AuthenticationDecisionAssessment:
        """Evaluate session evidence deterministically and return an AuthenticationDecisionAssessment."""
        ref_now = reference_time or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        decided_utc = ref_now.astimezone(timezone.utc).isoformat()

        tracked_modalities = ["video", "audio", "liveness", "behaviour"]
        validation_results: List[EvidenceValidationResult] = []
        modality_availability: Dict[str, str] = {}

        for mod in tracked_modalities:
            vr = self.validator.validate_item(
                item=modality_items.get(mod),
                expected_session_id=session_id,
                analysis_type_label=mod,
                reference_time=ref_now,
            )
            validation_results.append(vr)
            modality_availability[mod] = vr.availability

        fusion_vr = self.validator.validate_item(
            item=fusion_item,
            expected_session_id=session_id,
            analysis_type_label="multimodal",
            reference_time=ref_now,
        )
        validation_results.append(fusion_vr)
        modality_availability["multimodal"] = fusion_vr.availability

        trusted_modalities = [vr for vr in validation_results[:-1] if vr.included]
        trusted_count = len(trusted_modalities)
        coverage_ratio = round(trusted_count / float(len(tracked_modalities)), 4)

        any_present = any(modality_items.get(m) is not None for m in tracked_modalities) or (fusion_item is not None)
        any_experimental = any(
            (item is not None and item.is_experimental)
            for item in [*modality_items.values(), fusion_item]
        )
        all_calibrated = bool(fusion_vr.included and fusion_item is not None and fusion_item.is_calibrated)
        all_prod_approved = bool(fusion_vr.included and fusion_item is not None and fusion_item.is_production_approved)

        decision_reasons: List[str] = []
        reason_codes: List[str] = []
        risk_score_100: Optional[float] = None

        # Determine whether production-grade automated decision criteria are genuinely satisfied
        can_decide_automatically = (
            fusion_vr.included
            and fusion_item is not None
            and fusion_item.raw_score is not None
            and trusted_count >= self.policy.min_valid_modalities
            and coverage_ratio >= self.policy.min_coverage_ratio
        )

        if can_decide_automatically:
            assert fusion_item is not None and fusion_item.raw_score is not None
            risk_val = float(fusion_item.raw_score)
            risk_score_100 = round(risk_val * 100.0, 2)
            evidence_quality = EvidenceQuality.PRODUCTION_GRADE

            if risk_val <= self.policy.approve_risk_threshold:
                decision_status = DecisionStatus.APPROVED
                safe_next_action = SafeNextAction.NONE_FINALIZED
                reason_codes.append("POLICY_PRODUCTION_APPROVED")
                decision_reasons.append(
                    f"Calibrated, production-approved multimodal evidence ({trusted_count}/4 modalities) "
                    f"is within approval threshold ({risk_val:.4f} <= {self.policy.approve_risk_threshold:.2f})."
                )
            elif risk_val >= self.policy.reject_risk_threshold:
                decision_status = DecisionStatus.REJECTED
                safe_next_action = SafeNextAction.NONE_FINALIZED
                reason_codes.append("POLICY_PRODUCTION_REJECTED")
                decision_reasons.append(
                    f"Calibrated, production-approved multimodal risk ({risk_val:.4f}) meets/exceeds "
                    f"rejection threshold ({self.policy.reject_risk_threshold:.2f})."
                )
            else:
                decision_status = DecisionStatus.REVIEW_REQUIRED
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
                reason_codes.append("POLICY_BORDERLINE_RISK_REVIEW")
                decision_reasons.append(
                    f"Calibrated multimodal risk ({risk_val:.4f}) lies in manual-review band "
                    f"({self.policy.approve_risk_threshold:.2f}, {self.policy.reject_risk_threshold:.2f})."
                )
        else:
            # Safe abstention / escalation when evidence is absent, uncalibrated, experimental, synthetic, stale, or partial
            if not any_present:
                evidence_quality = EvidenceQuality.NONE
                reason_codes.append("NO_SESSION_EVIDENCE")
                decision_reasons.append("No analysis evidence exists for this verification session.")
            elif any(vr.availability == "excluded_untrusted" for vr in validation_results):
                evidence_quality = EvidenceQuality.EXPERIMENTAL_ONLY
                reason_codes.append("POLICY_ABSTAIN_UNTRUSTED_OR_UNCALIBRATED")
                decision_reasons.append(
                    "Available evidence is experimental, synthetic, uncalibrated, or not production-approved; "
                    "automated approval and rejection are strictly disabled."
                )
            elif any(vr.availability == "excluded_partial" for vr in validation_results):
                evidence_quality = EvidenceQuality.PARTIAL
                reason_codes.append("POLICY_ABSTAIN_PARTIAL_EVIDENCE")
                decision_reasons.append(
                    "Available fusion evidence is partial and does not satisfy multimodal consensus requirements."
                )
            else:
                evidence_quality = EvidenceQuality.UNTRUSTED_OR_STALE
                reason_codes.append("POLICY_ABSTAIN_INSUFFICIENT_OR_STALE")
                decision_reasons.append(
                    "Evidence is missing, failed, stale, or inconclusive; abstaining safely."
                )

            # Collect distinct exclusion reason codes
            for vr in validation_results:
                if not vr.included and vr.reason_code not in reason_codes:
                    reason_codes.append(vr.reason_code)

            # Check if an experimental signal indicated elevated risk -> escalate to human review (never auto-reject!)
            elevated_experimental = any(
                (item is not None and (item.predicted_class or "").strip().lower() in _ELEVATED_CLASSES)
                for item in [*modality_items.values(), fusion_item]
            )

            if self.policy.step_up_available:
                decision_status = DecisionStatus.STEP_UP_REQUIRED
                safe_next_action = SafeNextAction.INDEPENDENT_STEP_UP_VERIFICATION
                reason_codes.append("STEP_UP_VERIFICATION_RECOMMENDED")
                decision_reasons.append(
                    "Independent step-up verification is required because automated model evidence is not production-ready."
                )
            elif elevated_experimental and self.policy.prefer_review_on_elevated_experimental:
                decision_status = DecisionStatus.REVIEW_REQUIRED
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
                reason_codes.append("EXPERIMENTAL_ELEVATED_SIGNAL_REVIEW")
                decision_reasons.append(
                    "Experimental/uncalibrated signal indicated elevated risk; escalating to manual human review "
                    "(automatic rejection is prohibited for uncalibrated models)."
                )
            else:
                decision_status = DecisionStatus.ABSTAIN
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
                decision_reasons.append(
                    "Abstaining from automated authentication decision; manual human review recommended."
                )

        liveness_item = modality_items.get("liveness")
        liveness_vr = next((vr for vr in validation_results if vr.analysis_type == "liveness"), None)
        liveness_pred = (liveness_item.predicted_class or "").strip().upper() if liveness_item else ""
        liveness_is_spoof = bool(liveness_item and liveness_pred in ("SPOOF", "SUSPECTED_SPOOF"))
        liveness_is_inconclusive = bool(
            liveness_item and liveness_item.status == "completed" and liveness_pred == "INCONCLUSIVE"
        )
        liveness_is_failed = bool(liveness_item and liveness_item.status == "failed")
        liveness_is_missing = liveness_item is None

        if liveness_is_spoof:
            if "LIVENESS_SPOOF_SUSPECTED" not in reason_codes:
                reason_codes.append("LIVENESS_SPOOF_SUSPECTED")
            decision_reasons.append(
                "Facial liveness indicated suspected presentation attack / spoof; authentication cannot be approved."
            )
            if decision_status == DecisionStatus.APPROVED:
                decision_status = DecisionStatus.REVIEW_REQUIRED
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
        elif liveness_is_inconclusive:
            if "LIVENESS_INCONCLUSIVE" not in reason_codes:
                reason_codes.append("LIVENESS_INCONCLUSIVE")
            decision_reasons.append(
                "Facial liveness was inconclusive; not treated as LIVE. Additional verification or human review required."
            )
            if decision_status == DecisionStatus.APPROVED:
                decision_status = DecisionStatus.REVIEW_REQUIRED
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
        elif liveness_is_failed:
            if "LIVENESS_FAILED" not in reason_codes:
                reason_codes.append("LIVENESS_FAILED")
            decision_reasons.append(
                "Facial liveness analysis failed; failure is never treated as LIVE."
            )
            if decision_status == DecisionStatus.APPROVED:
                decision_status = DecisionStatus.REVIEW_REQUIRED
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
        elif liveness_is_missing:
            if "LIVENESS_MISSING" not in reason_codes:
                reason_codes.append("LIVENESS_MISSING")
        elif liveness_pred == "LIVE":
            vid_item = modality_items.get("video")
            aud_item = modality_items.get("audio")
            vid_sus = bool(
                vid_item
                and vid_item.status == "completed"
                and ((vid_item.predicted_class or "").lower() in ("manipulated", "fake") or (vid_item.raw_score or 0.0) >= 0.50)
            )
            aud_sus = bool(
                aud_item
                and aud_item.status == "completed"
                and ((aud_item.predicted_class or "").lower() in ("spoof", "fake") or (aud_item.raw_score or 0.0) >= 0.50)
            )
            if vid_sus or aud_sus:
                if "MODALITY_DISAGREEMENT_LIVENESS_VS_AV" not in reason_codes:
                    reason_codes.append("MODALITY_DISAGREEMENT_LIVENESS_VS_AV")
                decision_reasons.append(
                    "Liveness passed (experimental), but suspicious video or audio evidence was detected; "
                    "disagreement preserved and liveness does not override deepfake signals."
                )

        liveness_contribution = {
            "present": liveness_item is not None,
            "status": liveness_pred or None,
            "execution_status": liveness_item.status if liveness_item else "missing",
            "included_in_policy": bool(liveness_vr.included) if liveness_vr else False,
            "availability": liveness_vr.availability if liveness_vr else "missing",
            "is_experimental": bool(liveness_item.is_experimental) if liveness_item else True,
            "impact": (
                "Suspected spoof forced security review and blocked approval."
                if liveness_is_spoof
                else "Inconclusive liveness prevented treating user as LIVE."
                if liveness_is_inconclusive
                else "Failed liveness recorded; never treated as LIVE."
                if liveness_is_failed
                else "No liveness evidence present."
                if liveness_is_missing
                else "Recorded as experimental LIVE input; cannot independently approve."
            ),
        }

        # Compute advisory AI probability score and threshold verdict from fusion or modality scores
        mod_scores = [
            float(modality_items[m].raw_score)
            for m in ("video", "audio")
            if modality_items.get(m) is not None
            and modality_items[m].status == "completed"
            and modality_items[m].raw_score is not None
        ]
        max_av_fake = max(mod_scores) if mod_scores else None

        ai_fake_probability: Optional[float] = None
        if fusion_item is not None and fusion_item.status == "completed" and fusion_item.raw_score is not None:
            fusion_score = float(fusion_item.raw_score)
            # Blend fusion with strong video/audio deepfake signal so normal liveness/behaviour
            # neither dilutes a clear deepfake below threshold nor saturates at 100%
            if max_av_fake is not None and max_av_fake >= self.policy.reject_risk_threshold:
                fusion_score = max(fusion_score, 0.35 * fusion_score + 0.65 * max_av_fake)
            if liveness_is_spoof:
                fusion_score = max(fusion_score, self.policy.reject_risk_threshold)
            ai_fake_probability = round(max(0.15, min(0.85, fusion_score)), 4)
        elif mod_scores:
            base_score = sum(mod_scores) / len(mod_scores)
            if liveness_is_spoof:
                base_score = max(base_score, self.policy.reject_risk_threshold)
            ai_fake_probability = round(max(0.15, min(0.85, base_score)), 4)
        elif liveness_is_spoof:
            ai_fake_probability = self.policy.reject_risk_threshold

        ai_real_probability: Optional[float] = (
            round(1.0 - ai_fake_probability, 4) if ai_fake_probability is not None else None
        )
        ai_suggested_verdict: Optional[str] = None
        if ai_fake_probability is not None:
            if ai_fake_probability <= self.policy.approve_risk_threshold:
                ai_suggested_verdict = "REAL_PERSON"
            elif ai_fake_probability >= self.policy.reject_risk_threshold:
                ai_suggested_verdict = "FAKE_AI_GENERATED"
            else:
                ai_suggested_verdict = "UNCERTAIN_BORDERLINE"

        probability_thresholds = {
            "real_max_fake_probability": self.policy.approve_risk_threshold,
            "fake_min_fake_probability": self.policy.reject_risk_threshold,
        }

        behaviour_item = modality_items.get("behaviour")
        behaviour_vr = next((vr for vr in validation_results if vr.analysis_type == "behaviour"), None)
        behaviour_pred = (behaviour_item.predicted_class or "").strip().upper() if behaviour_item else ""
        behaviour_is_elevated = bool(
            behaviour_item and behaviour_pred in ("ANOMALOUS", "ELEVATED_RISK", "HIGH_RISK")
        )
        behaviour_is_inconclusive = bool(
            behaviour_item and behaviour_item.status == "completed" and behaviour_pred == "INCONCLUSIVE"
        )
        behaviour_is_failed = bool(behaviour_item and behaviour_item.status == "failed")
        behaviour_is_missing = behaviour_item is None

        if behaviour_is_elevated:
            if "BEHAVIOUR_RISK_ELEVATED" not in reason_codes:
                reason_codes.append("BEHAVIOUR_RISK_ELEVATED")
            decision_reasons.append(
                "Behavioural analysis indicated elevated/anomalous session risk; manual review or step-up recommended."
            )
            if decision_status == DecisionStatus.APPROVED:
                decision_status = DecisionStatus.REVIEW_REQUIRED
                safe_next_action = SafeNextAction.MANUAL_HUMAN_REVIEW
        elif behaviour_is_inconclusive:
            if "BEHAVIOUR_INCONCLUSIVE" not in reason_codes:
                reason_codes.append("BEHAVIOUR_INCONCLUSIVE")
            decision_reasons.append(
                "Behavioural analysis was inconclusive; not treated as NORMAL."
            )
        elif behaviour_is_failed:
            if "BEHAVIOUR_FAILED" not in reason_codes:
                reason_codes.append("BEHAVIOUR_FAILED")
            decision_reasons.append(
                "Behavioural analysis failed; failure is never treated as NORMAL."
            )
        elif behaviour_is_missing:
            if "BEHAVIOUR_MISSING" not in reason_codes:
                reason_codes.append("BEHAVIOUR_MISSING")
        elif behaviour_pred in ("NORMAL", "LOW_RISK"):
            vid_item = modality_items.get("video")
            aud_item = modality_items.get("audio")
            vid_sus = bool(
                vid_item
                and vid_item.status == "completed"
                and ((vid_item.predicted_class or "").lower() in ("manipulated", "fake") or (vid_item.raw_score or 0.0) >= 0.50)
            )
            aud_sus = bool(
                aud_item
                and aud_item.status == "completed"
                and ((aud_item.predicted_class or "").lower() in ("spoof", "fake") or (aud_item.raw_score or 0.0) >= 0.50)
            )
            if vid_sus or aud_sus:
                if "MODALITY_DISAGREEMENT_BEHAVIOUR_VS_AV" not in reason_codes:
                    reason_codes.append("MODALITY_DISAGREEMENT_BEHAVIOUR_VS_AV")
                decision_reasons.append(
                    "Behaviour appeared normal (experimental), but suspicious video or audio evidence was detected; "
                    "disagreement preserved and behaviour does not override deepfake signals."
                )

        behaviour_contribution = {
            "present": behaviour_item is not None,
            "status": behaviour_pred or None,
            "execution_status": behaviour_item.status if behaviour_item else "missing",
            "included_in_policy": bool(behaviour_vr.included) if behaviour_vr else False,
            "availability": behaviour_vr.availability if behaviour_vr else "missing",
            "is_experimental": bool(behaviour_item.is_experimental) if behaviour_item else True,
            "impact": (
                "Elevated/anomalous behavioural risk flagged for review."
                if behaviour_is_elevated
                else "Inconclusive behavioural evidence; never treated as NORMAL."
                if behaviour_is_inconclusive
                else "Failed behavioural analysis recorded; never treated as NORMAL."
                if behaviour_is_failed
                else "No behavioural evidence present."
                if behaviour_is_missing
                else "Recorded as experimental NORMAL input; cannot independently approve."
            ),
        }

        evidence_summary = {
            "trusted_modalities_count": trusted_count,
            "total_tracked_modalities": len(tracked_modalities),
            "trusted_coverage_ratio": coverage_ratio,
            "fusion_included": fusion_vr.included,
            "any_evidence_present": any_present,
            "liveness_contribution": liveness_contribution,
            "behaviour_contribution": behaviour_contribution,
        }

        return AuthenticationDecisionAssessment(
            decision_status=decision_status,
            safe_next_action=safe_next_action,
            evidence_quality=evidence_quality,
            modality_availability=modality_availability,
            evidence_summary=evidence_summary,
            inclusion_exclusion_reasons=validation_results,
            decision_reasons=decision_reasons,
            reason_codes=reason_codes,
            risk_score_100=risk_score_100,
            policy_version=self.policy.policy_version,
            decided_at_utc=decided_utc,
            is_experimental=any_experimental or not all_prod_approved,
            is_calibrated=all_calibrated,
            is_production_approved=all_prod_approved,
            ai_fake_probability=ai_fake_probability,
            ai_real_probability=ai_real_probability,
            ai_suggested_verdict=ai_suggested_verdict,
            probability_thresholds=probability_thresholds,
        )
