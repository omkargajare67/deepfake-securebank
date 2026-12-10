"""Reproducible audio preprocessing and forensic feature extraction for DeepFake SecureBank.

Implements:
- Audio decoding (.wav, .flac, .mp3, .ogg, .m4a) without modifying source files.
- Deterministic sample-rate normalization (16 kHz canonical), mono downmixing, and amplitude normalization.
- Primary representation: Linear Frequency Cepstral Coefficients (LFCC) with optional delta/delta-delta.
- Secondary representation: Log-Mel Spectrogram statistics.
- Safe handling of silent audio, very short clips, clipping, and corrupt/empty payloads.
"""

from __future__ import annotations

import logging
import math
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.fft
import scipy.signal
import soundfile as sf

from ai.audio.data.constants import CANONICAL_SAMPLE_RATE, MAX_AUDIO_DURATION_SECONDS
from ai.audio.data.exceptions import AudioValidationError
from ai.audio.data.vad import VoiceActivityDetector

logger = logging.getLogger("securebank.audio.preprocessing")


class AudioPreprocessingError(AudioValidationError):
    """Raised when audio decoding or feature extraction fails safely."""
    pass


@dataclass
class AudioFeatureConfig:
    """Configuration for deterministic audio preprocessing and feature extraction."""

    feature_type: str = "lfcc"  # "lfcc" (primary) or "log_mel" (secondary)
    sample_rate: int = CANONICAL_SAMPLE_RATE  # 16000 Hz
    frame_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    n_fft: int = 512
    n_filters: int = 40
    n_ceps: int = 20
    f_min: float = 0.0
    f_max: float = 8000.0
    pre_emphasis: float = 0.97
    use_deltas: bool = True
    normalize_amplitude: bool = True
    normalize_features: bool = False  # Utterance-level CMVN (optional; dataset scaling is fit on train only)
    use_vad: bool = False
    reject_silent: bool = False
    max_duration_seconds: float = MAX_AUDIO_DURATION_SECONDS
    random_seed: int = 42

    def validate(self) -> None:
        if self.feature_type not in ("lfcc", "log_mel"):
            raise ValueError(f"Unsupported feature_type '{self.feature_type}'. Must be 'lfcc' or 'log_mel'.")
        if self.sample_rate <= 0 or self.sample_rate > 384000:
            raise ValueError(f"Invalid sample_rate: {self.sample_rate}")
        if self.frame_length_ms <= 0 or self.hop_length_ms <= 0:
            raise ValueError("frame_length_ms and hop_length_ms must be > 0")
        if self.n_fft < 16:
            raise ValueError(f"n_fft must be >= 16, got {self.n_fft}")
        if self.n_filters < 4:
            raise ValueError(f"n_filters must be >= 4, got {self.n_filters}")
        if self.n_ceps < 1 or self.n_ceps > self.n_filters:
            raise ValueError(f"n_ceps ({self.n_ceps}) must be between 1 and n_filters ({self.n_filters})")
        if self.f_min < 0 or self.f_max <= self.f_min:
            raise ValueError(f"Invalid frequency bounds: f_min={self.f_min}, f_max={self.f_max}")
        if not (0.0 <= self.pre_emphasis < 1.0):
            raise ValueError(f"pre_emphasis must be in [0.0, 1.0), got {self.pre_emphasis}")
        if self.max_duration_seconds <= 0:
            raise ValueError(f"max_duration_seconds must be > 0, got {self.max_duration_seconds}")

    @property
    def expected_feature_dim(self) -> int:
        if self.feature_type == "lfcc":
            per_frame = self.n_ceps * (3 if self.use_deltas else 1)
            return per_frame * 2  # mean + std pooling across time
        else:
            per_frame = self.n_filters * (3 if self.use_deltas else 1)
            return per_frame * 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AudioFeatures:
    """Extracted fixed-length forensic feature vector and metadata."""

    feature_vector: np.ndarray  # 1D float32 array of shape (D,)
    feature_names: List[str]
    feature_type: str
    sample_rate: int
    duration_seconds: float
    num_frames: int
    is_silent: bool = False


def decode_audio_file(audio_path: str | Path) -> Tuple[np.ndarray, int]:
    """Decode an audio file into a float32 numpy array and sample rate without modifying source.

    Uses soundfile as primary decoder with standard-library wave fallback for PCM WAV.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise AudioPreprocessingError(f"Audio file does not exist: {path}")
    if path.stat().st_size == 0:
        raise AudioPreprocessingError(f"Audio file is empty (0 bytes): {path.name}")

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data is None or data.size == 0:
            raise AudioPreprocessingError(f"Decoded audio contains 0 samples: {path.name}")
        return np.asarray(data, dtype=np.float32), int(sr)
    except AudioPreprocessingError:
        raise
    except Exception as sf_exc:
        # Fallback to wave for standard PCM WAV if soundfile fails
        if path.suffix.lower() == ".wav":
            try:
                from ai.audio.data.vad import load_wav_as_float32
                data, sr = load_wav_as_float32(path)
                if data.size == 0:
                    raise AudioPreprocessingError(f"Decoded WAV contains 0 samples: {path.name}")
                return data.astype(np.float32), int(sr)
            except Exception as wav_exc:
                raise AudioPreprocessingError(
                    f"Corrupt or unreadable WAV file '{path.name}': {wav_exc}"
                ) from wav_exc

        # Fallback to FFmpeg for compressed formats (e.g., mp3, m4a, ogg, flac)
        import io
        import shutil
        import subprocess
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            try:
                cmd = [
                    ffmpeg_bin,
                    "-v", "error",
                    "-i", str(path),
                    "-f", "wav",
                    "-acodec", "pcm_s16le",
                    "-ac", "1",
                    "-ar", "16000",
                    "pipe:1",
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=15, check=True)
                if proc.stdout:
                    with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
                        n_frames = wf.getnframes()
                        sr_out = wf.getframerate()
                        raw_pcm = wf.readframes(n_frames)
                    pcm_i16 = np.frombuffer(raw_pcm, dtype=np.int16)
                    if pcm_i16.size > 0:
                        return (pcm_i16.astype(np.float32) / 32768.0), int(sr_out)
            except Exception as ff_exc:
                raise AudioPreprocessingError(
                    f"Failed to decode audio file '{path.name}' via soundfile and FFmpeg: {ff_exc}"
                ) from ff_exc

        raise AudioPreprocessingError(
            f"Failed to decode audio file '{path.name}': {sf_exc}"
        ) from sf_exc


def _build_linear_filterbank(
    sample_rate: int,
    n_fft: int,
    n_filters: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Construct a triangular linear-frequency filter bank matrix of shape (n_filters, n_fft // 2 + 1)."""
    nyquist = sample_rate / 2.0
    effective_fmax = min(f_max, nyquist)
    if effective_fmax <= f_min:
        effective_fmax = nyquist

    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, nyquist, n_bins, dtype=np.float64)
    center_freqs = np.linspace(f_min, effective_fmax, n_filters + 2, dtype=np.float64)

    fb = np.zeros((n_filters, n_bins), dtype=np.float64)
    for i in range(n_filters):
        f_left = center_freqs[i]
        f_center = center_freqs[i + 1]
        f_right = center_freqs[i + 2]

        if f_center > f_left:
            left_slope = (fft_freqs - f_left) / (f_center - f_left)
        else:
            left_slope = np.zeros_like(fft_freqs)

        if f_right > f_center:
            right_slope = (f_right - fft_freqs) / (f_right - f_center)
        else:
            right_slope = np.zeros_like(fft_freqs)

        fb[i] = np.maximum(0.0, np.minimum(left_slope, right_slope))

    return fb.astype(np.float32)


def _compute_deltas(feat_matrix: np.ndarray, width: int = 2) -> np.ndarray:
    """Compute finite-difference delta coefficients across time axis (axis=0).

    feat_matrix has shape (T, C). Returns shape (T, C).
    """
    t_steps, n_channels = feat_matrix.shape
    if t_steps <= 1:
        return np.zeros_like(feat_matrix, dtype=np.float32)

    # Pad edge frames deterministically
    padded = np.pad(feat_matrix, ((width, width), (0, 0)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    deltas = np.zeros_like(feat_matrix, dtype=np.float64)
    for n in range(1, width + 1):
        deltas += n * (padded[width + n : width + n + t_steps] - padded[width - n : width - n + t_steps])
    deltas /= max(denom, 1e-12)
    return deltas.astype(np.float32)


class AudioFeatureExtractor:
    """Deterministic, CPU-efficient forensic audio feature extractor."""

    def __init__(self, config: Optional[AudioFeatureConfig] = None):
        self.config = config or AudioFeatureConfig()
        self.config.validate()
        self._vad = VoiceActivityDetector() if self.config.use_vad else None
        self._linear_fb = _build_linear_filterbank(
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            n_filters=self.config.n_filters,
            f_min=self.config.f_min,
            f_max=self.config.f_max,
        )

    def preprocess_waveform(self, waveform: np.ndarray, orig_sample_rate: int) -> Tuple[np.ndarray, bool]:
        """Standardize waveform: validate, mono downmix, resample, clip, VAD, peak normalize.

        Returns (standardized_float32_1d_array, is_silent).
        """
        if orig_sample_rate <= 0 or orig_sample_rate > 384000:
            raise AudioPreprocessingError(f"Invalid source sample rate: {orig_sample_rate}")

        arr = np.asarray(waveform, dtype=np.float32)
        if arr.size == 0:
            raise AudioPreprocessingError("Cannot preprocess empty audio array (0 samples).")

        if np.isnan(arr).any() or np.isinf(arr).any():
            raise AudioPreprocessingError("Audio waveform contains NaN or Inf values.")

        # 1. Mono conversion
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim > 2:
            raise AudioPreprocessingError(f"Unsupported audio tensor shape: {arr.shape}")

        # 2. Truncate to max_duration_seconds before resampling to bound RAM
        max_orig_samples = int(self.config.max_duration_seconds * orig_sample_rate)
        if len(arr) > max_orig_samples:
            arr = arr[:max_orig_samples]

        # 3. Resample deterministically if needed
        target_sr = self.config.sample_rate
        if orig_sample_rate != target_sr:
            gcd = math.gcd(int(orig_sample_rate), int(target_sr))
            up = int(target_sr) // gcd
            down = int(orig_sample_rate) // gcd
            arr = scipy.signal.resample_poly(arr, up, down).astype(np.float32)

        # 4. Clip to [-1.0, 1.0]
        arr = np.clip(arr, -1.0, 1.0)

        # 5. Silence check
        rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
        is_silent = rms < 1e-3  # -60 dBFS
        if is_silent and self.config.reject_silent:
            raise AudioPreprocessingError("Audio signal contains insufficient acoustic energy (silent recording).")

        # 6. Optional VAD trimming
        if self._vad is not None and not is_silent:
            trimmed = self._vad.trim_silence(arr, target_sr)
            if trimmed.size > 0:
                arr = trimmed

        # 7. Peak normalization (with 0.95 headroom)
        if self.config.normalize_amplitude and not is_silent:
            peak = float(np.max(np.abs(arr)))
            if peak > 1e-6:
                arr = (arr / peak) * 0.95

        return arr.astype(np.float32), is_silent

    def extract_features_from_waveform(
        self, waveform: np.ndarray, orig_sample_rate: int
    ) -> AudioFeatures:
        """Extract fixed-length forensic feature vector from an in-memory waveform."""
        arr, is_silent = self.preprocess_waveform(waveform, orig_sample_rate)
        sr = self.config.sample_rate
        duration_s = float(len(arr)) / float(sr)

        # Apply pre-emphasis filter: y[t] = x[t] - alpha * x[t-1]
        if self.config.pre_emphasis > 0.0 and len(arr) > 1:
            emphasized = np.empty_like(arr)
            emphasized[0] = arr[0]
            emphasized[1:] = arr[1:] - self.config.pre_emphasis * arr[:-1]
        else:
            emphasized = arr

        frame_len = max(16, int(sr * (self.config.frame_length_ms / 1000.0)))
        hop_len = max(8, int(sr * (self.config.hop_length_ms / 1000.0)))
        n_fft = max(self.config.n_fft, frame_len)

        # Zero-pad very short clips so at least 1 complete frame exists
        if len(emphasized) < frame_len:
            emphasized = np.pad(emphasized, (0, frame_len - len(emphasized)), mode="constant")

        # Framing
        n_frames = 1 + (len(emphasized) - frame_len) // hop_len
        window = np.hanning(frame_len).astype(np.float32)

        # Strided frame matrix: (n_frames, frame_len)
        frames = np.zeros((n_frames, frame_len), dtype=np.float32)
        for i in range(n_frames):
            start = i * hop_len
            frames[i] = emphasized[start : start + frame_len] * window

        # Power spectrum: (n_frames, n_fft // 2 + 1)
        spec = np.fft.rfft(frames, n=n_fft, axis=1)
        power_spec = (np.abs(spec) ** 2).astype(np.float32)

        if self.config.feature_type == "lfcc":
            frame_feats, base_names = self._extract_lfcc(power_spec, n_fft)
        else:
            frame_feats, base_names = self._extract_log_mel(power_spec, n_fft)

        # Optional Delta & Delta-Delta
        if self.config.use_deltas:
            delta1 = _compute_deltas(frame_feats, width=2)
            delta2 = _compute_deltas(delta1, width=2)
            full_frames = np.concatenate([frame_feats, delta1, delta2], axis=1)
            full_names = (
                base_names
                + [f"{n}_d1" for n in base_names]
                + [f"{n}_d2" for n in base_names]
            )
        else:
            full_frames = frame_feats
            full_names = base_names

        # Optional per-utterance CMVN
        if self.config.normalize_features and n_frames > 1:
            mean = np.mean(full_frames, axis=0, keepdims=True)
            std = np.std(full_frames, axis=0, keepdims=True) + 1e-8
            full_frames = (full_frames - mean) / std

        # Fixed-length statistical pooling: mean + std across time
        feat_mean = np.mean(full_frames, axis=0)
        feat_std = np.std(full_frames, axis=0)
        pooled = np.concatenate([feat_mean, feat_std], axis=0).astype(np.float32)

        # Final numerical safety guard
        pooled = np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
        pooled_names = [f"{n}_mean" for n in full_names] + [f"{n}_std" for n in full_names]

        return AudioFeatures(
            feature_vector=pooled,
            feature_names=pooled_names,
            feature_type=self.config.feature_type,
            sample_rate=sr,
            duration_seconds=round(duration_s, 4),
            num_frames=n_frames,
            is_silent=is_silent,
        )

    def _extract_lfcc(self, power_spec: np.ndarray, n_fft: int) -> Tuple[np.ndarray, List[str]]:
        """Compute Linear Frequency Cepstral Coefficients from power spectrum."""
        if n_fft != self.config.n_fft or self._linear_fb.shape[1] != power_spec.shape[1]:
            fb = _build_linear_filterbank(
                sample_rate=self.config.sample_rate,
                n_fft=n_fft,
                n_filters=self.config.n_filters,
                f_min=self.config.f_min,
                f_max=self.config.f_max,
            )
        else:
            fb = self._linear_fb

        filter_energies = np.dot(power_spec, fb.T)
        log_energies = np.log(np.maximum(filter_energies, 1e-10))

        # DCT-II along filter axis
        cepstra = scipy.fft.dct(log_energies, type=2, axis=1, norm="ortho")
        lfcc = cepstra[:, : self.config.n_ceps].astype(np.float32)
        names = [f"lfcc_{i}" for i in range(self.config.n_ceps)]
        return lfcc, names

    def _extract_log_mel(self, power_spec: np.ndarray, n_fft: int) -> Tuple[np.ndarray, List[str]]:
        """Compute Log-Mel filterbank energies using librosa."""
        import librosa

        mel_fb = librosa.filters.mel(
            sr=self.config.sample_rate,
            n_fft=n_fft,
            n_mels=self.config.n_filters,
            fmin=self.config.f_min,
            fmax=min(self.config.f_max, self.config.sample_rate / 2.0),
        )
        mel_energies = np.dot(power_spec, mel_fb.T)
        log_mel = np.log(np.maximum(mel_energies, 1e-10)).astype(np.float32)
        names = [f"log_mel_{i}" for i in range(self.config.n_filters)]
        return log_mel, names

    def extract_features_from_file(self, audio_path: str | Path) -> AudioFeatures:
        """Decode an audio file and extract forensic features without modifying the source."""
        waveform, sr = decode_audio_file(audio_path)
        return self.extract_features_from_waveform(waveform, sr)
