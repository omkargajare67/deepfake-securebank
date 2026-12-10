"""CPU-compatible face-region detection and quality verification for liveness analysis.

Uses NumPy and SciPy (`scipy.ndimage`) to detect candidate face regions via YCbCr
chrominance + structural connected components without requiring OpenCV or MediaPipe.
Detects:
- No face present (`NO_FACE`)
- Multiple faces (`MULTIPLE_FACES`)
- Undersized/tiny face (`TINY_FACE`)
- Excessive blur (`BLURRY`)
- Under/over-exposed lighting (`POOR_LIGHTING`)
- Unstable / jumping face region across frames (`INCONSISTENT`)

Never persists face crops or biometric identity embeddings.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage

from ai.liveness.schemas import (
    FaceBox,
    FaceQualityReport,
    FaceQualityStatus,
    LivenessConfig,
)

logger = logging.getLogger("securebank.liveness.face_quality")


def _rgb_to_ycbcr(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert normalized RGB float32 frame [0, 1] to Y, Cb, Cr in [0, 255] scale."""
    r = frame[:, :, 0] * 255.0
    g = frame[:, :, 1] * 255.0
    b = frame[:, :, 2] * 255.0

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


class FaceQualityAnalyzer:
    """Detects candidate face regions and validates visual quality for liveness scoring."""

    def __init__(self, config: Optional[LivenessConfig] = None) -> None:
        self.config = config or LivenessConfig()

    def _detect_components_in_frame(self, frame: np.ndarray) -> List[FaceBox]:
        """Detect candidate face-like connected components in a single (H, W, 3) float32 frame."""
        h, w, _ = frame.shape
        total_pixels = float(h * w)

        y_chan, cb, cr = _rgb_to_ycbcr(frame)
        # Standard skin-chrominance bounds in YCbCr
        mask = (y_chan > 20.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)

        # Morphological cleanup to merge small gaps and remove pixel noise
        mask = ndimage.binary_opening(mask, iterations=1)
        mask = ndimage.binary_closing(mask, iterations=2)

        labeled, num_features = ndimage.label(mask)
        if num_features == 0:
            return []

        slices = ndimage.find_objects(labeled)
        boxes: List[FaceBox] = []
        gray = (0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]).astype(np.float32)

        # Ignore tiny background specks (< 0.3% of frame) when counting candidate faces
        noise_min_pixels = max(16, int(0.003 * total_pixels))

        for idx, sl in enumerate(slices[:50], start=1):
            if sl is None:
                continue
            comp_pixels = int(np.sum(labeled[sl] == idx))
            if comp_pixels < noise_min_pixels:
                continue

            y_start, y_stop = sl[0].start, sl[0].stop
            x_start, x_stop = sl[1].start, sl[1].stop
            bw = x_stop - x_start
            bh = y_stop - y_start
            area_ratio = float(bw * bh) / total_pixels

            roi = gray[y_start:y_stop, x_start:x_stop]
            lap = ndimage.laplace(roi)
            blur_score = float(np.var(lap))
            luminance = float(np.mean(roi))

            boxes.append(
                FaceBox(
                    x=int(x_start),
                    y=int(y_start),
                    width=int(bw),
                    height=int(bh),
                    area_ratio=round(area_ratio, 5),
                    blur_score=round(blur_score, 6),
                    luminance=round(luminance, 4),
                )
            )

        # Sort largest first
        boxes.sort(key=lambda b: b.area_ratio, reverse=True)
        return boxes

    def analyze_frames(self, frames: np.ndarray) -> FaceQualityReport:
        """Analyze a sequence of (N, H, W, 3) normalized frames for face presence and quality.

        Note (AUDIT-03-LIV-01): Uses YCbCr skin-chrominance heuristics, which are sensitive
        to lighting, warm-toned backgrounds, and skin-tone variation. Detection failures
        must resolve to unavailable/inconclusive states, never as evidence of fraud.
        """
        if (
            not isinstance(frames, np.ndarray)
            or frames.ndim != 4
            or frames.shape[0] == 0
            or frames.shape[1] < 8
            or frames.shape[2] < 8
            or frames.shape[3] != 3
            or not np.isfinite(frames).all()
        ):
            return FaceQualityReport(
                quality_status=FaceQualityStatus.DECODE_FAILED,
                face_detected=False,
                frames_evaluated=0,
                valid_face_frames=0,
                mean_face_area_ratio=0.0,
                mean_blur_score=0.0,
                mean_luminance=0.0,
                box_jitter_ratio=0.0,
                reason="Invalid, non-finite, or undersized frames for face quality analysis.",
            )

        max_eval_frames = min(int(frames.shape[0]), 64)
        frames = frames[:max_eval_frames]
        n_frames, h, w, _ = frames.shape
        selected_boxes: List[Optional[FaceBox]] = []
        valid_indices: List[int] = []
        multi_face_frames = 0

        for i in range(n_frames):
            candidates = self._detect_components_in_frame(frames[i])
            if not candidates:
                selected_boxes.append(None)
                continue

            # Count significant faces (at least min_face_area_ratio)
            significant = [c for c in candidates if c.area_ratio >= self.config.min_face_area_ratio]
            if len(significant) > 1:
                multi_face_frames += 1

            primary = candidates[0]
            selected_boxes.append(primary)
            valid_indices.append(i)

        if not valid_indices:
            return FaceQualityReport(
                quality_status=FaceQualityStatus.NO_FACE,
                face_detected=False,
                frames_evaluated=n_frames,
                valid_face_frames=0,
                mean_face_area_ratio=0.0,
                mean_blur_score=0.0,
                mean_luminance=0.0,
                box_jitter_ratio=0.0,
                boxes=selected_boxes,
                reason="No usable face region detected in sampled video frames.",
            )

        # Multiple-face check
        if multi_face_frames > max(1, int(0.3 * n_frames)):
            return FaceQualityReport(
                quality_status=FaceQualityStatus.MULTIPLE_FACES,
                face_detected=True,
                frames_evaluated=n_frames,
                valid_face_frames=len(valid_indices),
                mean_face_area_ratio=float(np.mean([selected_boxes[i].area_ratio for i in valid_indices])),  # type: ignore[union-attr]
                mean_blur_score=float(np.mean([selected_boxes[i].blur_score for i in valid_indices])),  # type: ignore[union-attr]
                mean_luminance=float(np.mean([selected_boxes[i].luminance for i in valid_indices])),  # type: ignore[union-attr]
                box_jitter_ratio=0.0,
                valid_frame_indices=valid_indices,
                boxes=selected_boxes,
                reason="Multiple prominent face regions detected; single-subject capture required.",
            )

        # Consistency of face presence ratio
        presence_ratio = len(valid_indices) / float(n_frames)
        if presence_ratio < self.config.min_valid_face_frame_ratio:
            return FaceQualityReport(
                quality_status=FaceQualityStatus.INCONSISTENT,
                face_detected=True,
                frames_evaluated=n_frames,
                valid_face_frames=len(valid_indices),
                mean_face_area_ratio=float(np.mean([selected_boxes[i].area_ratio for i in valid_indices])),  # type: ignore[union-attr]
                mean_blur_score=float(np.mean([selected_boxes[i].blur_score for i in valid_indices])),  # type: ignore[union-attr]
                mean_luminance=float(np.mean([selected_boxes[i].luminance for i in valid_indices])),  # type: ignore[union-attr]
                box_jitter_ratio=1.0,
                valid_frame_indices=valid_indices,
                boxes=selected_boxes,
                reason="Face region missing in too many sampled frames.",
            )

        valid_boxes = [selected_boxes[i] for i in valid_indices if selected_boxes[i] is not None]
        mean_area = float(np.mean([b.area_ratio for b in valid_boxes]))
        mean_blur = float(np.mean([b.blur_score for b in valid_boxes]))
        mean_lum = float(np.mean([b.luminance for b in valid_boxes]))

        # Bounding-box center jitter normalized by frame diagonal
        diag = float(np.hypot(w, h))
        centers = np.array([[b.x + b.width / 2.0, b.y + b.height / 2.0] for b in valid_boxes], dtype=np.float32)
        if len(centers) > 1:
            dists = np.linalg.norm(np.diff(centers, axis=0), axis=1) / max(diag, 1.0)
            jitter = float(np.max(dists))
        else:
            jitter = 0.0

        # Quality thresholds
        if mean_area < self.config.min_face_area_ratio:
            status = FaceQualityStatus.TINY_FACE
            reason = f"Detected face region is too small (area_ratio={mean_area:.4f})."
        elif mean_lum < self.config.min_luminance or mean_lum > self.config.max_luminance:
            status = FaceQualityStatus.POOR_LIGHTING
            reason = f"Face illumination outside acceptable bounds (luminance={mean_lum:.3f})."
        elif mean_blur < self.config.min_blur_variance:
            status = FaceQualityStatus.BLURRY
            reason = f"Face region appears overly blurred (blur_score={mean_blur:.6f})."
        elif jitter > self.config.max_box_jitter_ratio:
            status = FaceQualityStatus.INCONSISTENT
            reason = f"Face position jumped inconsistently across frames (jitter={jitter:.3f})."
        else:
            status = FaceQualityStatus.OK
            reason = "Face region quality passed."

        return FaceQualityReport(
            quality_status=status,
            face_detected=True,
            frames_evaluated=n_frames,
            valid_face_frames=len(valid_indices),
            mean_face_area_ratio=round(mean_area, 5),
            mean_blur_score=round(mean_blur, 6),
            mean_luminance=round(mean_lum, 4),
            box_jitter_ratio=round(jitter, 4),
            valid_frame_indices=valid_indices,
            boxes=selected_boxes,
            reason=reason,
        )
