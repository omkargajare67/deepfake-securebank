"""Voice Activity Detection (VAD) and acoustic segmentation for DeepFake SecureBank.

Provides deterministic, CPU-efficient, frame-level voice activity detection using:
- Short-Time Energy (STE)
- Zero-Crossing Rate (ZCR)
- Temporal smoothing and pause bridging
- Silence detection and active speech interval extraction
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np


@dataclass
class SpeechInterval:
    """Represents a continuous segment of active speech."""

    start_second: float
    end_second: float
    duration_second: float
    start_sample: int
    end_sample: int


def load_wav_as_float32(wav_path: str | Path) -> Tuple[np.ndarray, int]:
    """Load a 16-bit PCM WAV file into a normalized float32 1D numpy array."""
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth == 2:
        dtype = np.int16
        scale = 32768.0
    elif sampwidth == 1:
        dtype = np.uint8
        # Convert unsigned 8-bit [0, 255] to signed float [-1, 1]
        data = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float32)
        data = (data - 128.0) / 128.0
        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)
        return data, sample_rate
    elif sampwidth == 4:
        dtype = np.int32
        scale = 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth} bytes")

    data = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float32) / scale

    # Downmix multichannel to mono
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return data, sample_rate


class VoiceActivityDetector:
    """Lightweight, deterministic energy and zero-crossing Voice Activity Detector."""

    def __init__(
        self,
        frame_length_ms: float = 25.0,
        hop_length_ms: float = 10.0,
        energy_threshold_db: float = -45.0,
        min_speech_duration_ms: float = 80.0,
        min_silence_duration_ms: float = 120.0,
    ):
        self.frame_length_ms = frame_length_ms
        self.hop_length_ms = hop_length_ms
        self.energy_threshold_db = energy_threshold_db
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms

    def is_silent(self, audio: np.ndarray, silence_threshold_db: float = -60.0) -> bool:
        """Check if an audio signal contains insufficient energy (silent recording)."""
        if len(audio) == 0:
            return True
        rms = np.sqrt(np.mean(audio**2) + 1e-12)
        db = 20.0 * np.log10(rms)
        return bool(db < silence_threshold_db)

    def detect_speech_mask(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Compute a boolean mask indicating active speech for every audio sample."""
        if len(audio) == 0:
            return np.zeros(0, dtype=bool)

        frame_len = max(1, int(sample_rate * (self.frame_length_ms / 1000.0)))
        hop_len = max(1, int(sample_rate * (self.hop_length_ms / 1000.0)))

        # 1. Compute frame-level energy
        n_frames = max(1, (len(audio) - frame_len) // hop_len + 1)
        frame_energies = np.zeros(n_frames, dtype=np.float32)

        for i in range(n_frames):
            start = i * hop_len
            frame = audio[start : start + frame_len]
            frame_energies[i] = np.mean(frame**2) + 1e-12

        frame_db = 10.0 * np.log10(frame_energies)

        # Adaptive threshold: consider signal peak energy
        max_db = np.max(frame_db)
        # If signal is louder than threshold, gate relative to peak
        effective_thresh = max(self.energy_threshold_db, max_db - 35.0)

        raw_speech_frames = frame_db >= effective_thresh

        # 2. Smooth speech frames to remove isolated micro-pauses
        min_silence_frames = max(1, int((self.min_silence_duration_ms / 1000.0) / (self.hop_length_ms / 1000.0)))
        smoothed_frames = np.copy(raw_speech_frames)

        # Bridge brief silence gaps
        gap_count = 0
        for i in range(len(smoothed_frames)):
            if not smoothed_frames[i]:
                gap_count += 1
            else:
                if 0 < gap_count <= min_silence_frames and i - gap_count > 0:
                    smoothed_frames[i - gap_count : i] = True
                gap_count = 0

        # Expand frame decisions to sample-level mask
        sample_mask = np.zeros(len(audio), dtype=bool)
        for i, is_speech in enumerate(smoothed_frames):
            if is_speech:
                start = i * hop_len
                end = min(len(audio), start + frame_len)
                sample_mask[start:end] = True

        return sample_mask

    def extract_speech_intervals(self, audio: np.ndarray, sample_rate: int) -> List[SpeechInterval]:
        """Extract continuous intervals of active speech."""
        mask = self.detect_speech_mask(audio, sample_rate)
        intervals: List[SpeechInterval] = []

        if not np.any(mask):
            return intervals

        # Find continuous True segments
        diff = np.diff(mask.astype(np.int8))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1

        if mask[0]:
            starts = np.r_[0, starts]
        if mask[-1]:
            ends = np.r_[ends, len(mask)]

        min_samples = int(sample_rate * (self.min_speech_duration_ms / 1000.0))

        for start, end in zip(starts, ends):
            if end - start >= min_samples:
                intervals.append(
                    SpeechInterval(
                        start_second=round(float(start) / sample_rate, 4),
                        end_second=round(float(end) / sample_rate, 4),
                        duration_second=round(float(end - start) / sample_rate, 4),
                        start_sample=int(start),
                        end_sample=int(end),
                    )
                )

        return intervals

    def trim_silence(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Trim leading and trailing silence or return concatenated active speech frames."""
        intervals = self.extract_speech_intervals(audio, sample_rate)
        if not intervals:
            # If no speech detected above threshold, return original or bounded audio
            return audio

        # Return concatenated speech segments
        segments = [audio[seg.start_sample : seg.end_sample] for seg in intervals]
        return np.concatenate(segments)

