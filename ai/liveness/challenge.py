"""Server-side active liveness challenge generation and heuristic verification.

Supports randomized challenge-response prompts (blink naturally, turn head left,
turn head right, move head slightly and return to center) bound to a specific
verification session with expiration and single-use enforcement.

Limitation:
    When operating on pre-recorded uploaded video files rather than a real-time
    WebRTC stream, challenge verification relies on CPU frame heuristics and
    cannot cryptographically guarantee that the capture occurred after the
    challenge was issued.
"""

from __future__ import annotations

import enum
import secrets
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from ai.liveness.schemas import FaceQualityReport, FaceQualityStatus


class LivenessChallengeType(str, enum.Enum):
    """Supported randomized active liveness challenges."""

    BLINK_NATURALLY = "blink_naturally"
    TURN_HEAD_LEFT = "turn_head_left"
    TURN_HEAD_RIGHT = "turn_head_right"
    MOVE_HEAD_SLIGHTLY = "move_head_slightly"


CHALLENGE_INSTRUCTIONS: Dict[LivenessChallengeType, str] = {
    LivenessChallengeType.BLINK_NATURALLY: "Blink naturally once or twice while facing the camera.",
    LivenessChallengeType.TURN_HEAD_LEFT: "Turn your head slightly to the left and hold briefly.",
    LivenessChallengeType.TURN_HEAD_RIGHT: "Turn your head slightly to the right and hold briefly.",
    LivenessChallengeType.MOVE_HEAD_SLIGHTLY: "Move your head slightly and return to the original position.",
}


@dataclass(frozen=True)
class GeneratedChallengeSpec:
    """Server-generated challenge specification."""

    challenge_type: LivenessChallengeType
    instruction: str


def generate_random_challenge() -> GeneratedChallengeSpec:
    """Select an unpredictable active liveness challenge using CSPRNG."""
    c_type = secrets.choice(list(LivenessChallengeType))
    return GeneratedChallengeSpec(
        challenge_type=c_type,
        instruction=CHALLENGE_INSTRUCTIONS[c_type],
    )


def verify_challenge_response(
    challenge_type: str,
    frames: np.ndarray,
    quality_report: FaceQualityReport,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify whether the sampled face-region sequence exhibits the requested challenge cue.

    Returns:
        (challenge_completed, reason, metrics)
    """
    if quality_report.quality_status != FaceQualityStatus.OK or len(quality_report.valid_frame_indices) < 3:
        return (
            False,
            "Insufficient valid face frames to verify active liveness challenge.",
            {"valid_frames": len(quality_report.valid_frame_indices)},
        )

    try:
        c_enum = LivenessChallengeType(challenge_type)
    except ValueError:
        return False, f"Unsupported challenge_type '{challenge_type}'.", {}

    n_frames, h, w, _ = frames.shape
    cx_series = []
    cy_series = []
    eye_band_means = []

    for idx in quality_report.valid_frame_indices:
        if idx >= n_frames:
            continue
        box = quality_report.boxes[idx]
        if box is None:
            continue
        cx_series.append((box.x + box.width / 2.0) / float(w))
        cy_series.append((box.y + box.height / 2.0) / float(h))

        # Upper-middle eye band inside detected face box (22%..48% height, 20%..80% width)
        y1 = max(0, box.y + int(0.22 * box.height))
        y2 = min(h, box.y + int(0.48 * box.height))
        x1 = max(0, box.x + int(0.20 * box.width))
        x2 = min(w, box.x + int(0.80 * box.width))
        if y2 > y1 and x2 > x1:
            roi = frames[idx, y1:y2, x1:x2]
            gray = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
            eye_band_means.append(float(np.mean(gray)))

    if len(cx_series) < 3:
        return False, "Fewer than 3 usable face frames for challenge verification.", {}

    if c_enum == LivenessChallengeType.BLINK_NATURALLY:
        if len(eye_band_means) < 3:
            return False, "Eye-region telemetry unavailable for blink verification.", {}
        arr = np.asarray(eye_band_means, dtype=np.float32)
        baseline = float(np.median(arr))
        max_dev = float(np.max(np.abs(arr - baseline)))
        peak_to_peak = float(np.max(arr) - np.min(arr))
        passed = peak_to_peak >= 0.015 or max_dev >= 0.010
        reason = (
            f"Eye-region temporal variation detected (delta={peak_to_peak:.4f})."
            if passed
            else f"No measurable blink/eye-region variation detected (delta={peak_to_peak:.4f})."
        )
        return passed, reason, {"eye_band_delta": round(peak_to_peak, 5)}

    cx_arr = np.asarray(cx_series, dtype=np.float32)
    cy_arr = np.asarray(cy_series, dtype=np.float32)
    start_x = float(cx_arr[0])
    dx_min = float(np.min(cx_arr) - start_x)
    dx_max = float(np.max(cx_arr) - start_x)
    span_x = float(np.max(cx_arr) - np.min(cx_arr))
    span_y = float(np.max(cy_arr) - np.min(cy_arr))

    if c_enum == LivenessChallengeType.TURN_HEAD_LEFT:
        passed = dx_min <= -0.025 or span_x >= 0.04
        reason = (
            f"Leftward head movement detected (min_dx={dx_min:.4f}, span_x={span_x:.4f})."
            if passed
            else f"Insufficient leftward head movement detected (min_dx={dx_min:.4f}, span_x={span_x:.4f})."
        )
        return passed, reason, {"min_dx": round(dx_min, 5), "span_x": round(span_x, 5)}

    if c_enum == LivenessChallengeType.TURN_HEAD_RIGHT:
        passed = dx_max >= 0.025 or span_x >= 0.04
        reason = (
            f"Rightward head movement detected (max_dx={dx_max:.4f}, span_x={span_x:.4f})."
            if passed
            else f"Insufficient rightward head movement detected (max_dx={dx_max:.4f}, span_x={span_x:.4f})."
        )
        return passed, reason, {"max_dx": round(dx_max, 5), "span_x": round(span_x, 5)}

    # MOVE_HEAD_SLIGHTLY: noticeable motion and return near starting position
    total_span = span_x + span_y
    end_return_dist = float(abs(cx_arr[-1] - cx_arr[0]) + abs(cy_arr[-1] - cy_arr[0]))
    passed = total_span >= 0.03 and end_return_dist <= max(0.08, total_span * 0.85)
    reason = (
        f"Head movement and return detected (span={total_span:.4f}, return_dist={end_return_dist:.4f})."
        if passed
        else f"Head movement/return challenge incomplete (span={total_span:.4f}, return_dist={end_return_dist:.4f})."
    )
    return passed, reason, {"total_span": round(total_span, 5), "return_dist": round(end_return_dist, 5)}
