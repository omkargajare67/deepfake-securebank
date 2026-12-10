"""Deterministic, transparent, and abstention-capable multimodal fusion engine."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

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


class MultimodalFusionEngine:
    """Combines Video, Audio, Facial Liveness, and Behavioural signals into an explainable assessment."""

    METHOD_VERSION = "experimental_weighted_fusion_v1"

    def __init__(self, config: Optional[FusionConfig] = None) -> None:
        self.config = config or FusionConfig()
        self.config.validate()

    def fuse(self, inputs: Dict[ModalityName, ModalityInput]) -> FusionAssessment:
        """Fuse available modality results deterministically with explicit abstention and explanations."""
        start = time.perf_counter()

        normalized: Dict[ModalityName, tuple[ModalityAvailability, Optional[float], Optional[str]]] = {}
        valid_modalities: List[ModalityName] = []
        invalid_or_failed_count = 0

        for mod in ModalityName:
            inp = inputs.get(mod, ModalityInput(modality=mod, present=False))
            avail, risk_ind, reason = ModalityNormalizer.normalize(inp)
            normalized[mod] = (avail, risk_ind, reason)
            if avail == ModalityAvailability.VALID:
                valid_modalities.append(mod)
            elif avail in (ModalityAvailability.INVALID, ModalityAvailability.FAILED):
                invalid_or_failed_count += 1

        valid_count = len(valid_modalities)
        total_count = len(ModalityName)
        coverage_ratio = round(valid_count / float(total_count), 4)
        active_weight_sum = sum(self.config.weights[m.value] for m in valid_modalities)

        # Determine data quality & abstention
        reasons: List[str] = []
        abstain_status: Optional[FusionStatus] = None

        if valid_count == 0 and invalid_or_failed_count > 0:
            abstain_status = FusionStatus.INCONCLUSIVE_UNRELIABLE_INPUTS
            data_quality = "unreliable"
            reasons.append(
                "All present modality outputs were failed or invalid/malformed; abstaining from aggregate scoring."
            )
        elif valid_count < self.config.min_valid_modalities or active_weight_sum < self.config.min_active_weight:
            abstain_status = FusionStatus.INCONCLUSIVE_INSUFFICIENT_EVIDENCE
            data_quality = "insufficient"
            reasons.append(
                f"Insufficient valid modality evidence (valid={valid_count}/{total_count}, "
                f"active_weight={active_weight_sum:.2f} < min_active_weight={self.config.min_active_weight:.2f}); "
                "missing or inconclusive modalities are never treated as fraud or normal evidence."
            )
        else:
            data_quality = "complete" if valid_count == total_count else "partial"

        breakdown: List[ModalityContribution] = []
        any_synthetic = False
        any_uncalibrated = False
        aggregate_score: Optional[float] = None

        if abstain_status is None:
            raw_agg = 0.0
            for mod in ModalityName:
                inp = inputs.get(mod, ModalityInput(modality=mod, present=False))
                avail, risk_ind, ex_reason = normalized[mod]
                cfg_w = float(self.config.weights[mod.value])

                if avail == ModalityAvailability.VALID and risk_ind is not None:
                    eff_w = cfg_w / active_weight_sum
                    contrib = risk_ind * eff_w
                    raw_agg += contrib
                    if inp.is_synthetic:
                        any_synthetic = True
                    if not inp.is_calibrated:
                        any_uncalibrated = True

                    explanation = (
                        f"{mod.value.capitalize()} contributed with normalized risk indicator {risk_ind:.4f} "
                        f"(configured_weight={cfg_w:.2f}, effective_weight={eff_w:.4f}, "
                        f"weighted_contribution={contrib:.4f})."
                    )
                    breakdown.append(
                        ModalityContribution(
                            modality=mod.value,
                            availability=avail.value,
                            contributed=True,
                            exclusion_reason=None,
                            raw_status=inp.predicted_class,
                            normalized_risk_indicator=risk_ind,
                            configured_weight=round(cfg_w, 4),
                            effective_weight=round(eff_w, 4),
                            weighted_contribution=round(contrib, 5),
                            is_synthetic=inp.is_synthetic,
                            is_experimental=inp.is_experimental,
                            is_calibrated=inp.is_calibrated,
                            explanation=explanation,
                        )
                    )
                else:
                    breakdown.append(
                        ModalityContribution(
                            modality=mod.value,
                            availability=avail.value,
                            contributed=False,
                            exclusion_reason=ex_reason,
                            raw_status=inp.predicted_class,
                            normalized_risk_indicator=None,
                            configured_weight=round(cfg_w, 4),
                            effective_weight=0.0,
                            weighted_contribution=0.0,
                            is_synthetic=inp.is_synthetic,
                            is_experimental=inp.is_experimental,
                            is_calibrated=inp.is_calibrated,
                            explanation=ex_reason or f"{mod.value.capitalize()} excluded.",
                        )
                    )

            aggregate_score = round(min(1.0, max(0.0, raw_agg)), 5)
            fusion_status = FusionStatus.ASSESSMENT_AVAILABLE
            if aggregate_score >= self.config.elevated_threshold:
                signal_band = FusionSignalBand.ELEVATED
            elif aggregate_score >= self.config.moderate_threshold:
                signal_band = FusionSignalBand.MODERATE
            else:
                signal_band = FusionSignalBand.LOW

            reasons.append(
                f"Computed experimental aggregate risk indicator ({aggregate_score:.4f}) from "
                f"{valid_count}/{total_count} valid modalities ({data_quality} coverage)."
            )
            if valid_count < 2 or coverage_ratio < 0.50:
                reasons.append(
                    "Partial/single-modality assessment only; does NOT constitute multimodal consensus."
                )
            if any_uncalibrated:
                reasons.append(
                    "One or more contributing modalities are uncalibrated/experimental; "
                    "aggregate indicator is NOT a calibrated real-world fraud probability."
                )

            # Explicit liveness contribution and modality disagreement notes
            liv_inp = inputs.get(ModalityName.LIVENESS)
            vid_inp = inputs.get(ModalityName.VIDEO)
            aud_inp = inputs.get(ModalityName.AUDIO)
            liv_status = (liv_inp.predicted_class or "").strip().upper() if liv_inp else ""
            if liv_inp and liv_inp.present:
                if liv_status in ("SPOOF", "SUSPECTED_SPOOF"):
                    reasons.append("Facial liveness indicated suspected spoof; review required.")
                elif liv_status == "INCONCLUSIVE":
                    reasons.append("Facial liveness was inconclusive and excluded from aggregate scoring.")
                elif liv_status == "LIVE":
                    vid_sus = bool(vid_inp and (vid_inp.predicted_class or "").lower() in ("manipulated", "fake"))
                    aud_sus = bool(aud_inp and (aud_inp.predicted_class or "").lower() in ("spoof", "fake"))
                    if vid_sus or aud_sus:
                        reasons.append(
                            "Modality disagreement: liveness passed (experimental) while video/audio indicated manipulation."
                        )

            beh_inp = inputs.get(ModalityName.BEHAVIOUR)
            beh_status = (beh_inp.predicted_class or "").strip().upper() if beh_inp else ""
            if beh_inp and beh_inp.present:
                if beh_status in ("ANOMALOUS", "HIGH_RISK", "ELEVATED_RISK"):
                    reasons.append("Behavioural analysis indicated elevated/anomalous session risk.")
                elif beh_status == "INCONCLUSIVE":
                    reasons.append("Behavioural analysis was inconclusive and excluded from aggregate scoring.")
                elif beh_status == "NORMAL":
                    vid_sus = bool(vid_inp and (vid_inp.predicted_class or "").lower() in ("manipulated", "fake"))
                    aud_sus = bool(aud_inp and (aud_inp.predicted_class or "").lower() in ("spoof", "fake"))
                    if vid_sus or aud_sus:
                        reasons.append(
                            "Modality disagreement: behaviour appeared normal while video/audio indicated manipulation."
                        )
        else:
            fusion_status = abstain_status
            signal_band = FusionSignalBand.INCONCLUSIVE
            for mod in ModalityName:
                inp = inputs.get(mod, ModalityInput(modality=mod, present=False))
                avail, risk_ind, ex_reason = normalized[mod]
                cfg_w = float(self.config.weights[mod.value])
                reason_text = ex_reason or f"Abstained due to {abstain_status.value}."
                breakdown.append(
                    ModalityContribution(
                        modality=mod.value,
                        availability=avail.value,
                        contributed=False,
                        exclusion_reason=reason_text,
                        raw_status=inp.predicted_class,
                        normalized_risk_indicator=risk_ind,
                        configured_weight=round(cfg_w, 4),
                        effective_weight=0.0,
                        weighted_contribution=0.0,
                        is_synthetic=inp.is_synthetic,
                        is_experimental=inp.is_experimental,
                        is_calibrated=inp.is_calibrated,
                        explanation=reason_text,
                    )
                )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        is_consensus = (
            abstain_status is None
            and valid_count >= 2
            and coverage_ratio >= 0.50
        )

        return FusionAssessment(
            fusion_status=fusion_status,
            signal_band=signal_band,
            aggregate_risk_indicator=aggregate_score,
            data_quality_status=data_quality,
            coverage_ratio=coverage_ratio,
            valid_modalities_count=valid_count,
            total_modalities_count=total_count,
            modality_breakdown=breakdown,
            reasons=reasons,
            method_version=self.METHOD_VERSION,
            is_synthetic=any_synthetic,
            is_experimental=True,
            is_calibrated=False,
            is_production_approved=False,
            is_multimodal_consensus=is_consensus,
            execution_time_ms=elapsed_ms,
        )
