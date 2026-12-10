"""Modality result validation and risk-direction normalization for multimodal fusion."""

from __future__ import annotations

import math
from typing import Optional, Tuple

from ai.fusion.schemas import (
    ModalityAvailability,
    ModalityInput,
    ModalityName,
)


class ModalityNormalizer:
    """Validates and maps heterogeneous modality outputs into uniform risk-direction indicators.

    Score interpretations:
    - VIDEO: `raw_score` is `fake_probability` in [0, 1]; higher => higher manipulation risk.
    - AUDIO: `raw_score` is `spoof_probability` in [0, 1]; higher => higher spoof risk.
    - LIVENESS: `raw_score` is `liveness_score` in [0, 1]; higher => MORE LIVE, so risk = 1.0 - liveness_score.
                If `predicted_class == 'INCONCLUSIVE'`, modality is marked INCONCLUSIVE.
    - BEHAVIOUR: `raw_score` is `behaviour_score` in [0, 1]; higher => higher anomaly signal.
                 If `predicted_class == 'INCONCLUSIVE'`, modality is marked INCONCLUSIVE.
    """

    @staticmethod
    def normalize(
        item: ModalityInput,
    ) -> Tuple[ModalityAvailability, Optional[float], Optional[str]]:
        """Return (availability, normalized_risk_indicator_or_None, exclusion_reason_or_None)."""
        if not item.present:
            return (
                ModalityAvailability.MISSING,
                None,
                f"No {item.modality.value} analysis record exists for this session.",
            )

        exec_status = (item.execution_status or "").strip().lower()
        if exec_status == "failed":
            return (
                ModalityAvailability.FAILED,
                None,
                f"{item.modality.value.capitalize()} analysis failed during execution.",
            )
        if exec_status != "completed":
            return (
                ModalityAvailability.INVALID,
                None,
                f"{item.modality.value.capitalize()} analysis is in non-completed state '{item.execution_status}'.",
            )

        pred_upper = (item.predicted_class or "").strip().upper()
        if pred_upper == "INCONCLUSIVE":
            return (
                ModalityAvailability.INCONCLUSIVE,
                None,
                f"{item.modality.value.capitalize()} analysis returned INCONCLUSIVE due to insufficient evidence or quality.",
            )

        if item.raw_score is None or not isinstance(item.raw_score, (int, float)):
            return (
                ModalityAvailability.INVALID,
                None,
                f"{item.modality.value.capitalize()} analysis is missing a numeric score.",
            )

        val = float(item.raw_score)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return (
                ModalityAvailability.INVALID,
                None,
                f"{item.modality.value.capitalize()} score ({item.raw_score}) is out of valid [0.0, 1.0] bounds.",
            )

        if item.modality in (ModalityName.VIDEO, ModalityName.AUDIO, ModalityName.BEHAVIOUR):
            risk_indicator = val
        elif item.modality == ModalityName.LIVENESS:
            # Invert liveness score: 1.0 (very live) -> 0.0 risk indicator; 0.0 (static spoof) -> 1.0 risk indicator
            risk_indicator = 1.0 - val
        else:
            return (
                ModalityAvailability.INVALID,
                None,
                f"Unsupported modality '{item.modality}'.",
            )

        return ModalityAvailability.VALID, round(risk_indicator, 5), None
