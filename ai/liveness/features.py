"""Temporal and texture liveness signal extraction from in-memory face regions.

Computes defensible, CPU-compatible presentation-attack indicators:
1. Temporal appearance consistency across consecutive face crops.
2. Natural micro-variation (detecting static photo / frozen frame attacks).
3. Motion smoothness / abrupt replay-transition detection.
4. High-frequency 2D FFT texture ratio (screen pixel-grid / moire / blur-replay cues).
5. Face-region luminance flicker (display refresh-rate artifact indicator).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import scipy.fft
from PIL import Image

from ai.liveness.schemas import FaceQualityReport, LivenessFeatureVector


class LivenessFeatureExtractor:
    """Extracts temporal and spatial-frequency liveness cues from face-region sequences."""

    def __init__(self, crop_size: int = 64, high_freq_radius_ratio: float = 0.25) -> None:
        self.crop_size = crop_size
        self.high_freq_radius_ratio = high_freq_radius_ratio

    def _extract_resized_gray_crop(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Crop face ROI in memory and resize to standardized square grayscale array in [0, 1]."""
        roi = frame[y : y + h, x : x + w]
        if roi.size == 0:
            return np.zeros((self.crop_size, self.crop_size), dtype=np.float32)

        gray = (0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]).astype(np.float32)
        pil_img = Image.fromarray((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8))
        resized = pil_img.resize((self.crop_size, self.crop_size), Image.Resampling.BILINEAR)
        return (np.asarray(resized, dtype=np.float32) / 255.0)

    def _compute_high_freq_ratio(self, gray_crop: np.ndarray) -> float:
        """Compute ratio of high-frequency 2D FFT energy to total spectral energy."""
        f_transform = scipy.fft.fftshift(scipy.fft.fft2(gray_crop - np.mean(gray_crop)))
        mag = np.abs(f_transform) ** 2
        total_energy = float(np.sum(mag))
        if total_energy <= 1e-12:
            return 0.0

        cy, cx = self.crop_size // 2, self.crop_size // 2
        yy, xx = np.ogrid[: self.crop_size, : self.crop_size]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        cutoff = self.high_freq_radius_ratio * (self.crop_size / 2.0)
        high_energy = float(np.sum(mag[dist >= cutoff]))
        return high_energy / total_energy

    def extract(self, frames: np.ndarray, quality_report: FaceQualityReport) -> LivenessFeatureVector:
        """Extract temporal and texture liveness signals across valid face frames."""
        crops: List[np.ndarray] = []
        luminances: List[float] = []
        hf_ratios: List[float] = []

        for idx in quality_report.valid_frame_indices:
            box = quality_report.boxes[idx]
            if box is None:
                continue
            crop = self._extract_resized_gray_crop(frames[idx], box.x, box.y, box.width, box.height)
            crops.append(crop)
            luminances.append(float(np.mean(crop)))
            hf_ratios.append(self._compute_high_freq_ratio(crop))

        if len(crops) < 2:
            return LivenessFeatureVector(
                temporal_consistency=0.0,
                natural_variation=0.0,
                motion_smoothness=0.0,
                high_freq_texture_ratio=float(np.mean(hf_ratios)) if hf_ratios else 0.0,
                luminance_flicker=0.0,
                num_transitions=0,
            )

        # Consecutive frame L1/L2 differences
        diffs: List[float] = []
        corrs: List[float] = []
        for i in range(len(crops) - 1):
            a = crops[i].ravel()
            b = crops[i + 1].ravel()
            mse = float(np.mean((b - a) ** 2))
            diffs.append(mse)

            a_std = float(np.std(a))
            b_std = float(np.std(b))
            if a_std > 1e-6 and b_std > 1e-6:
                c = float(np.corrcoef(a, b)[0, 1])
                corrs.append(c if np.isfinite(c) else 0.0)
            else:
                corrs.append(1.0 if mse < 1e-6 else 0.0)

        diff_arr = np.asarray(diffs, dtype=np.float32)
        mean_diff = float(np.mean(diff_arr))
        std_diff = float(np.std(diff_arr))

        # Temporal consistency: average correlation across consecutive face crops
        temporal_consistency = float(np.clip(np.mean(corrs), 0.0, 1.0))

        # Natural variation: subtle non-zero motion (0.0 -> static photo; >0.05 -> erratic)
        natural_variation = float(np.sqrt(max(mean_diff, 0.0)))

        # Motion smoothness: inverse of abrupt jump spikes (max_diff / (mean_diff + eps))
        if mean_diff > 1e-7:
            spike_ratio = float(np.max(diff_arr) / (mean_diff + 1e-6))
            motion_smoothness = float(np.clip(1.0 / (1.0 + max(0.0, spike_ratio - 1.5)), 0.0, 1.0))
        else:
            motion_smoothness = 0.0

        high_freq_texture_ratio = float(np.mean(hf_ratios))
        luminance_flicker = float(np.std(luminances))

        return LivenessFeatureVector(
            temporal_consistency=round(temporal_consistency, 5),
            natural_variation=round(natural_variation, 5),
            motion_smoothness=round(motion_smoothness, 5),
            high_freq_texture_ratio=round(high_freq_texture_ratio, 5),
            luminance_flicker=round(luminance_flicker, 5),
            num_transitions=len(diffs),
        )
