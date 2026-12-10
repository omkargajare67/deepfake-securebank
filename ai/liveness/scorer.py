"""Liveness scoring and modular integrity-checked model loading interface.

Supports:
1. Optional integrity-checked trained liveness model packages under `models/liveness/`
   (following Step 11/12 SHA-256 + path-containment conventions).
2. Experimental CPU-compatible heuristic baseline when `require_trained_model=False`,
   explicitly marked `is_experimental=True`, `is_calibrated=False`, `is_production_approved=False`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np

from ai.liveness.schemas import (
    FaceQualityReport,
    FaceQualityStatus,
    LivenessConfig,
    LivenessFeatureVector,
    LivenessStatus,
)
from backend.core.exceptions import (
    ModelNotAvailableError,
    ModelValidationError,
)

logger = logging.getLogger("securebank.liveness.scorer")


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


class LivenessModelLoader:
    """Integrity-checked loader for optional trained liveness artifacts under `models/liveness/`."""

    def __init__(self, base_dir: Path | str = "models/liveness") -> None:
        self.base_dir = Path(base_dir).resolve()

    def load_if_available(self) -> Optional[Tuple[Any, Dict[str, Any]]]:
        """Discover and load a validated liveness model package if present; returns None if none exists."""
        if not self.base_dir.is_dir():
            return None

        pkg_dirs = [
            d for d in sorted(self.base_dir.iterdir())
            if d.is_dir() and (d / "model.joblib").is_file() and (d / "metadata.json").is_file()
        ]
        if not pkg_dirs:
            return None

        pkg = pkg_dirs[0].resolve()
        try:
            pkg.relative_to(self.base_dir)
        except ValueError as exc:
            raise ModelValidationError("Liveness model path traversal detected.") from exc

        try:
            with open(pkg / "metadata.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            raise ModelValidationError(f"Invalid liveness model metadata.json: {exc}") from exc

        expected_sha = meta.get("checksum_sha256")
        if not expected_sha or not isinstance(expected_sha, str):
            raise ModelValidationError("Liveness model metadata missing 'checksum_sha256'.")

        actual_sha = _compute_sha256(pkg / "model.joblib")
        if actual_sha != expected_sha.lower():
            raise ModelValidationError("Liveness model SHA-256 checksum mismatch.")

        model_obj = joblib.load(pkg / "model.joblib")
        return model_obj, meta


class LivenessScorer:
    """Scores extracted liveness signals into LIVE, SPOOF, or INCONCLUSIVE."""

    EXPERIMENTAL_METHOD_VERSION = "experimental_heuristic_v1"

    def __init__(
        self,
        config: Optional[LivenessConfig] = None,
        model_loader: Optional[LivenessModelLoader] = None,
    ) -> None:
        self.config = config or LivenessConfig()
        self.model_loader = model_loader or LivenessModelLoader()

    def score(
        self,
        features: LivenessFeatureVector,
        quality_report: FaceQualityReport,
        allow_experimental: bool = True,
    ) -> Tuple[LivenessStatus, Optional[float], str, bool, bool, bool, bool, list[str]]:
        """Compute liveness decision and provenance metadata.

        Returns:
            (status, score, method_version, is_synthetic, is_experimental,
             is_calibrated, is_production_approved, notes)
        """
        notes: list[str] = []

        # 1. If face quality failed, return INCONCLUSIVE without fabricating a score
        if quality_report.quality_status != FaceQualityStatus.OK:
            notes.append(f"Quality check failed ({quality_report.quality_status.value}): {quality_report.reason}")
            return (
                LivenessStatus.INCONCLUSIVE,
                None,
                self.EXPERIMENTAL_METHOD_VERSION,
                False,
                True,
                False,
                False,
                notes,
            )

        # 2. Check for optional trained liveness model
        loaded = self.model_loader.load_if_available()
        if self.config.require_trained_model and loaded is None:
            raise ModelNotAvailableError(
                "No validated facial liveness model artifact is available in models/liveness/."
            )

        if loaded is not None:
            model_obj, meta = loaded
            is_syn = bool(meta.get("is_synthetic", False))
            is_exp = bool(meta.get("is_experimental", is_syn))
            is_cal = bool(meta.get("is_calibrated", False))
            is_prod = bool(meta.get("is_production_approved", False) and not is_syn)
            ver = str(meta.get("model_version", "1.0.0"))

            if (is_syn or is_exp or not is_prod) and not allow_experimental:
                raise ModelNotAvailableError(
                    "Trained liveness model is experimental/synthetic and not approved for production."
                )

            vec = np.array(
                [[
                    features.temporal_consistency,
                    features.natural_variation,
                    features.motion_smoothness,
                    features.high_freq_texture_ratio,
                    features.luminance_flicker,
                ]],
                dtype=np.float32,
            )
            prob_live = float(model_obj.predict_proba(vec)[0, 1])
            status = self._classify_score(prob_live)
            return status, round(prob_live, 4), ver, is_syn, is_exp, is_cal, is_prod, notes

        # 3. Experimental heuristic baseline (no trained model present)
        if not allow_experimental:
            raise ModelNotAvailableError(
                "No production-approved facial liveness model exists; experimental heuristic is disabled."
            )

        notes.append(
            "Experimental uncalibrated heuristic baseline; does not prove authenticity or defeat advanced presentation attacks."
        )

        # Static/frozen photo check: near-zero natural variation across frames (allowing for minor codec noise)
        if features.natural_variation < 0.006:
            score = 0.15
            notes.append("Near-zero inter-frame facial variation detected (static/photo-like signal).")
            return (
                LivenessStatus.SPOOF,
                score,
                self.EXPERIMENTAL_METHOD_VERSION,
                False,
                True,
                False,
                False,
                notes,
            )

        # Combine normalized signals into an uncalibrated heuristic score in [0.0, 1.0]
        # - Moderate variation (0.005..0.08) is rewarded; extreme variation (>0.20) is penalized
        var_score = float(np.clip(features.natural_variation / 0.03, 0.0, 1.0))
        if features.natural_variation > 0.18:
            var_score = max(0.1, 1.0 - (features.natural_variation - 0.18) * 3.0)

        # - Smooth natural motion rewarded; abrupt replay jumps penalized
        smooth_score = features.motion_smoothness

        # - Temporal consistency rewarded
        cons_score = features.temporal_consistency

        # - Excessive luminance flicker (screen refresh) penalized
        flicker_penalty = float(np.clip(features.luminance_flicker * 4.0, 0.0, 0.5))

        raw_score = (0.35 * var_score) + (0.35 * cons_score) + (0.30 * smooth_score) - flicker_penalty
        score = round(float(np.clip(raw_score, 0.0, 1.0)), 4)

        status = self._classify_score(score)
        return (
            status,
            score,
            self.EXPERIMENTAL_METHOD_VERSION,
            False,
            True,
            False,
            False,
            notes,
        )

    def _classify_score(self, score: float) -> LivenessStatus:
        if score >= self.config.live_threshold:
            return LivenessStatus.LIVE
        if score <= self.config.spoof_threshold:
            return LivenessStatus.SPOOF
        return LivenessStatus.INCONCLUSIVE
