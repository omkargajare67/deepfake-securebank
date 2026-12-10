"""Forensic feature extraction pipeline for video deepfake detection.

Extracts multi-domain forensic cues capturing:
1. Spatial gradient & boundary blending inconsistencies (Sobel / Laplacian edge stats).
2. Frequency spectrum artifacts (2D FFT high-frequency energy ratio & decay slope).
3. Chromatic & color space distribution discrepancies (RGB/HSV channel moments).
4. Inter-frame temporal jitter and inconsistency across sampled frame sequences.

Aggregates frame-level descriptors into a robust, fixed-length video representation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.fft
from scipy import ndimage

logger = logging.getLogger("securebank.video.features")


@dataclass
class VideoFeatures:
    """Extracted feature vector and diagnostic descriptors for a video."""
    feature_vector: np.ndarray  # 1D array of shape (D,)
    feature_names: List[str]
    num_frames: int
    temporal_variance: float


class VideoFeatureExtractor:
    """Extracts forensic spatial, frequency, chromatic, and temporal features from sampled video frames."""

    def __init__(self, high_freq_radius_ratio: float = 0.25):
        self.high_freq_radius_ratio = high_freq_radius_ratio

    def extract_features_from_frames(self, frames: np.ndarray) -> VideoFeatures:
        """Extracts aggregated video-level feature vector from (N, H, W, 3) normalized frames in [0, 1]."""
        if frames.ndim != 4 or frames.shape[3] != 3:
            raise ValueError(f"Expected frames array of shape (N, H, W, 3), got {frames.shape}")

        num_frames = frames.shape[0]
        if num_frames == 0:
            raise ValueError("Cannot extract features from empty frames array.")

        frame_vectors: List[np.ndarray] = []
        feature_names: List[str] = []

        for i in range(num_frames):
            frame = frames[i]  # (H, W, 3) in [0, 1]
            vec, names = self._extract_single_frame_features(frame)
            frame_vectors.append(vec)
            if not feature_names:
                feature_names = names

        frame_matrix = np.stack(frame_vectors, axis=0)  # Shape: (N, D_frame)

        # Temporal features across consecutive frames
        temporal_diffs = []
        if num_frames > 1:
            for i in range(num_frames - 1):
                diff = np.mean((frames[i + 1] - frames[i]) ** 2)
                temporal_diffs.append(diff)
            temp_mean = float(np.mean(temporal_diffs))
            temp_std = float(np.std(temporal_diffs))
            temp_max = float(np.max(temporal_diffs))
        else:
            temp_mean = 0.0
            temp_std = 0.0
            temp_max = 0.0

        # Aggregation across frames: mean pooling, max pooling, std pooling
        mean_pooled = np.mean(frame_matrix, axis=0)
        max_pooled = np.max(frame_matrix, axis=0)
        std_pooled = np.std(frame_matrix, axis=0)

        # Video-level representation combines pooled frame stats and temporal descriptors
        temporal_descriptors = np.array([temp_mean, temp_std, temp_max], dtype=np.float32)

        video_vector = np.concatenate([mean_pooled, max_pooled, std_pooled, temporal_descriptors], axis=0)

        # Build combined feature names
        full_names = (
            [f"mean_{n}" for n in feature_names]
            + [f"max_{n}" for n in feature_names]
            + [f"std_{n}" for n in feature_names]
            + ["temporal_diff_mean", "temporal_diff_std", "temporal_diff_max"]
        )

        return VideoFeatures(
            feature_vector=video_vector.astype(np.float32),
            feature_names=full_names,
            num_frames=num_frames,
            temporal_variance=temp_mean,
        )

    def _extract_single_frame_features(self, frame: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Extracts spatial, frequency, and chromatic features from a single RGB frame."""
        h, w, _ = frame.shape

        # Luminance conversion (Rec.601)
        gray = 0.2989 * frame[:, :, 0] + 0.5870 * frame[:, :, 1] + 0.1140 * frame[:, :, 2]

        features: List[float] = []
        names: List[str] = []

        # ------------------------------------------------------------------
        # 1. Spatial Gradient & Edge Discontinuity Cues
        # ------------------------------------------------------------------
        # Horizontal and vertical finite differences
        diff_x = np.diff(gray, axis=1)
        diff_y = np.diff(gray, axis=0)
        grad_mag_mean = float(np.mean(np.abs(diff_x)) + np.mean(np.abs(diff_y)))
        grad_mag_std = float(np.std(diff_x) + np.std(diff_y))

        # Discrete Laplacian operator (3x3 kernel)
        laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
        laplacian = ndimage.convolve(gray, laplacian_kernel, mode="reflect")
        laplacian_var = float(np.var(laplacian))
        laplacian_mean = float(np.mean(np.abs(laplacian)))

        features.extend([grad_mag_mean, grad_mag_std, laplacian_var, laplacian_mean])
        names.extend(["spatial_grad_mean", "spatial_grad_std", "laplacian_var", "laplacian_mean"])

        # ------------------------------------------------------------------
        # 2. 2D Frequency Domain (FFT Spectrum Cues)
        # ------------------------------------------------------------------
        # Fast Fourier Transform on centered luminance
        fft_raw = scipy.fft.fft2(gray)
        fft_shifted = scipy.fft.fftshift(fft_raw)
        magnitude_spectrum = np.abs(fft_shifted)
        total_energy = float(np.sum(magnitude_spectrum)) + 1e-8

        # Create radial frequency masks
        cy, cx = h // 2, w // 2
        radius_cutoff = int(min(cy, cx) * self.high_freq_radius_ratio)
        y_grid, x_grid = np.ogrid[:h, :w]
        dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2

        high_freq_mask = dist_sq >= (radius_cutoff ** 2)
        low_freq_mask = ~high_freq_mask

        high_freq_energy = float(np.sum(magnitude_spectrum[high_freq_mask]))
        low_freq_energy = float(np.sum(magnitude_spectrum[low_freq_mask]))

        high_low_ratio = float(high_freq_energy / (low_freq_energy + 1e-8))
        high_freq_fraction = float(high_freq_energy / total_energy)
        spec_entropy = float(-np.sum((magnitude_spectrum / total_energy) * np.log(magnitude_spectrum / total_energy + 1e-12)))

        features.extend([high_low_ratio, high_freq_fraction, spec_entropy])
        names.extend(["fft_high_low_ratio", "fft_high_fraction", "fft_spectral_entropy"])

        # ------------------------------------------------------------------
        # 3. Chromatic & Color Distribution Moments
        # ------------------------------------------------------------------
        for c_idx, c_name in enumerate(["r", "g", "b"]):
            channel = frame[:, :, c_idx]
            c_mean = float(np.mean(channel))
            c_std = float(np.std(channel))
            # Skewness: E[(X - mu)^3] / sigma^3
            normed = (channel - c_mean) / (c_std + 1e-8)
            c_skew = float(np.mean(normed ** 3))

            features.extend([c_mean, c_std, c_skew])
            names.extend([f"color_{c_name}_mean", f"color_{c_name}_std", f"color_{c_name}_skew"])

        # Channel cross-correlations
        r_flat = frame[:, :, 0].flatten()
        g_flat = frame[:, :, 1].flatten()
        b_flat = frame[:, :, 2].flatten()

        rg_corr = float(np.corrcoef(r_flat, g_flat)[0, 1]) if np.std(r_flat) > 1e-6 and np.std(g_flat) > 1e-6 else 0.0
        rb_corr = float(np.corrcoef(r_flat, b_flat)[0, 1]) if np.std(r_flat) > 1e-6 and np.std(b_flat) > 1e-6 else 0.0
        gb_corr = float(np.corrcoef(g_flat, b_flat)[0, 1]) if np.std(g_flat) > 1e-6 and np.std(b_flat) > 1e-6 else 0.0

        features.extend([rg_corr, rb_corr, gb_corr])
        names.extend(["color_rg_corr", "color_rb_corr", "color_gb_corr"])

        return np.array(features, dtype=np.float32), names

