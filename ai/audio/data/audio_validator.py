"""Audio file and container validator for DeepFake SecureBank.

Provides non-destructive inspection of audio containers (.wav, .flac, .mp3),
verifying:
- Magic bytes and container structure.
- Audio header integrity (sample rate, channels, frame count, duration).
- Prevention of corrupted, empty, or truncated audio payloads.
- Single-file size thresholds.
- Memory-safe streaming SHA-256 calculation.
"""

from __future__ import annotations

import hashlib
import logging
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from ai.audio.data.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    CANONICAL_SAMPLE_RATE,
    DEFAULT_CHUNK_SIZE,
    MAX_AUDIO_DURATION_SECONDS,
    MAX_SINGLE_AUDIO_FILE_BYTES,
    MIN_AUDIO_DURATION_SECONDS,
)
from ai.audio.data.exceptions import AudioValidationError

logger = logging.getLogger("securebank.audio.validator")


@dataclass
class AudioValidationResult:
    """Result of an individual audio file validation."""

    file_path: Path
    is_valid: bool
    error_message: Optional[str] = None
    file_size_bytes: int = 0
    sha256_hash: str = ""
    sample_rate: int = 0
    num_channels: int = 0
    duration_seconds: float = 0.0
    codec: str = ""
    audio_format: str = ""
    probe_metadata: Dict[str, Any] = field(default_factory=dict)


def compute_audio_sha256(file_path: str | Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Streaming SHA-256 computation to avoid memory exhaustion."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


class AudioDatasetValidator:
    """Validates audio files against forensic standards and security boundaries."""

    def __init__(
        self,
        min_duration_seconds: float = MIN_AUDIO_DURATION_SECONDS,
        max_duration_seconds: float = MAX_AUDIO_DURATION_SECONDS,
        max_file_size_bytes: int = MAX_SINGLE_AUDIO_FILE_BYTES,
        require_canonical_sample_rate: bool = False,
    ):
        self.min_duration = min_duration_seconds
        self.max_duration = max_duration_seconds
        self.max_file_size = max_file_size_bytes
        self.require_canonical_sample_rate = require_canonical_sample_rate

    def validate_file(self, file_path: str | Path) -> AudioValidationResult:
        """Inspect an individual audio file without modifying it."""
        path = Path(file_path)

        if not path.exists():
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"File does not exist: {path}",
            )

        if not path.is_file():
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"Path is not a regular file: {path}",
            )

        try:
            size = path.stat().st_size
        except OSError as exc:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"Failed to read file status: {exc}",
            )

        if size == 0:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message="Audio file is empty (0 bytes)",
            )

        if size > self.max_file_size:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"File size ({size} bytes) exceeds maximum limit ({self.max_file_size} bytes)",
            )

        ext = path.suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"Unsupported audio extension '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
            )

        # Inspect header magic bytes
        try:
            with open(path, "rb") as f:
                header = f.read(128)
        except OSError as exc:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"Failed to read audio file header: {exc}",
            )

        # Compute checksum
        try:
            sha256_hash = compute_audio_sha256(path)
        except OSError as exc:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"Failed to compute file hash: {exc}",
            )

        # Validate by container format
        if ext == ".wav":
            return self._validate_wav(path, size, sha256_hash, header)
        elif ext == ".flac":
            return self._validate_flac(path, size, sha256_hash, header)
        elif ext in (".mp3", ".ogg", ".m4a"):
            return self._validate_generic_audio(path, size, sha256_hash, header, ext)
        else:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                error_message=f"Unsupported format '{ext}'",
            )

    def _validate_wav(
        self, path: Path, file_size: int, sha256_hash: str, header: bytes
    ) -> AudioValidationResult:
        """Validate WAV container using standard library wave module."""
        # Magic bytes check: RIFF....WAVE
        if len(header) < 12 or not (header.startswith(b"RIFF") and header[8:12] == b"WAVE"):
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                error_message="Invalid WAV header: missing RIFF/WAVE magic signature",
            )

        try:
            with wave.open(str(path), "rb") as wf:
                nchannels = wf.getnchannels()
                sample_rate = wf.getframerate()
                nframes = wf.getnframes()
                sampwidth = wf.getsampwidth()

                if nchannels <= 0 or nchannels > 32:
                    return AudioValidationResult(
                        file_path=path,
                        is_valid=False,
                        file_size_bytes=file_size,
                        sha256_hash=sha256_hash,
                        error_message=f"Invalid channel count ({nchannels})",
                    )

                if sample_rate <= 0 or sample_rate > 384000:
                    return AudioValidationResult(
                        file_path=path,
                        is_valid=False,
                        file_size_bytes=file_size,
                        sha256_hash=sha256_hash,
                        error_message=f"Invalid or unsupported sample rate ({sample_rate} Hz)",
                    )

                if self.require_canonical_sample_rate and sample_rate != CANONICAL_SAMPLE_RATE:
                    return AudioValidationResult(
                        file_path=path,
                        is_valid=False,
                        file_size_bytes=file_size,
                        sha256_hash=sha256_hash,
                        error_message=(
                            f"Sample rate {sample_rate} Hz does not match required canonical {CANONICAL_SAMPLE_RATE} Hz"
                        ),
                    )

                duration = nframes / float(sample_rate) if sample_rate > 0 else 0.0

                if duration < self.min_duration:
                    return AudioValidationResult(
                        file_path=path,
                        is_valid=False,
                        file_size_bytes=file_size,
                        sha256_hash=sha256_hash,
                        sample_rate=sample_rate,
                        num_channels=nchannels,
                        duration_seconds=duration,
                        error_message=f"Audio duration ({duration:.2f}s) is below minimum threshold ({self.min_duration}s)",
                    )

                if duration > self.max_duration:
                    return AudioValidationResult(
                        file_path=path,
                        is_valid=False,
                        file_size_bytes=file_size,
                        sha256_hash=sha256_hash,
                        sample_rate=sample_rate,
                        num_channels=nchannels,
                        duration_seconds=duration,
                        error_message=f"Audio duration ({duration:.2f}s) exceeds maximum threshold ({self.max_duration}s)",
                    )

                codec = f"pcm_s{sampwidth * 8}le"

                return AudioValidationResult(
                    file_path=path,
                    is_valid=True,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    sample_rate=sample_rate,
                    num_channels=nchannels,
                    duration_seconds=round(duration, 4),
                    codec=codec,
                    audio_format="wav",
                    probe_metadata={"sampwidth": sampwidth, "nframes": nframes},
                )
        except (wave.Error, EOFError, OSError) as exc:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                error_message=f"Corrupt WAV container or truncated frames: {exc}",
            )

    def _probe_audio_metadata(self, path: Path, file_size: int, sha256_hash: str):
        """Probe audio container and validate structural metadata via backend media_probe."""
        from backend.services.media_probe import (
            execute_ffprobe_probe,
            validate_and_extract_audio_metadata,
        )

        probe_data = execute_ffprobe_probe(path)
        return validate_and_extract_audio_metadata(
            probe_data=probe_data,
            file_size_bytes=file_size,
            sha256_checksum=sha256_hash,
        )

    def _validate_flac(
        self, path: Path, file_size: int, sha256_hash: str, header: bytes
    ) -> AudioValidationResult:
        """Validate FLAC container header and properties."""
        if not header.startswith(b"fLaC"):
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                error_message="Invalid FLAC header: missing 'fLaC' magic signature",
            )

        # Attempt extraction via backend media probe if available
        try:
            meta = self._probe_audio_metadata(path, file_size, sha256_hash)
            duration = meta.duration_seconds
            sample_rate = meta.sample_rate
            channels = meta.channels
            codec = meta.audio_codec

            if duration < self.min_duration:
                return AudioValidationResult(
                    file_path=path,
                    is_valid=False,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    error_message=f"Duration ({duration:.2f}s) is below minimum threshold ({self.min_duration}s)",
                )
            if duration > self.max_duration:
                return AudioValidationResult(
                    file_path=path,
                    is_valid=False,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    error_message=f"Duration ({duration:.2f}s) exceeds maximum threshold ({self.max_duration}s)",
                )

            return AudioValidationResult(
                file_path=path,
                is_valid=True,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                sample_rate=sample_rate,
                num_channels=channels,
                duration_seconds=duration,
                codec=codec,
                audio_format="flac",
            )
        except Exception as exc:
            # Fallback parsing of FLAC STREAMINFO block (first metadata block after fLaC magic)
            if len(header) >= 26:
                # Byte 4 is block header (0x00 = STREAMINFO)
                # STREAMINFO has min/max blocksize, sample rate (20 bits), channels (3 bits), bits/sample (5 bits), total samples (36 bits)
                try:
                    sr_ch_bits = int.from_bytes(header[18:22], byteorder="big")
                    sample_rate = sr_ch_bits >> 12
                    channels = ((sr_ch_bits >> 9) & 0x07) + 1
                    total_samples = int.from_bytes(header[21:26], byteorder="big") & 0x0FFFFFFFFF
                    duration = total_samples / sample_rate if sample_rate > 0 else 0.0

                    if sample_rate > 0 and 0.0 < duration <= self.max_duration:
                        return AudioValidationResult(
                            file_path=path,
                            is_valid=True,
                            file_size_bytes=file_size,
                            sha256_hash=sha256_hash,
                            sample_rate=sample_rate,
                            num_channels=channels,
                            duration_seconds=round(duration, 4),
                            codec="flac",
                            audio_format="flac",
                        )
                except Exception:
                    pass

            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                error_message=f"Failed to parse FLAC audio stream: {exc}",
            )

    def _validate_generic_audio(
        self, path: Path, file_size: int, sha256_hash: str, header: bytes, ext: str
    ) -> AudioValidationResult:
        """Validate generic audio formats (mp3, ogg, m4a)."""
        # Validate magic bytes
        if ext == ".mp3":
            is_mp3 = header.startswith(b"ID3") or (
                len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
            )
            if not is_mp3:
                return AudioValidationResult(
                    file_path=path,
                    is_valid=False,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    error_message="Invalid MP3 header: missing ID3 or MPEG sync signature",
                )
        elif ext == ".ogg":
            if not header.startswith(b"OggS"):
                return AudioValidationResult(
                    file_path=path,
                    is_valid=False,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    error_message="Invalid OGG header: missing 'OggS' signature",
                )

        try:
            meta = self._probe_audio_metadata(path, file_size, sha256_hash)
            duration = meta.duration_seconds
            if duration < self.min_duration:
                return AudioValidationResult(
                    file_path=path,
                    is_valid=False,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    error_message=f"Duration ({duration:.2f}s) is below minimum threshold ({self.min_duration}s)",
                )
            if duration > self.max_duration:
                return AudioValidationResult(
                    file_path=path,
                    is_valid=False,
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    error_message=f"Duration ({duration:.2f}s) exceeds maximum threshold ({self.max_duration}s)",
                )
            return AudioValidationResult(
                file_path=path,
                is_valid=True,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                sample_rate=meta.sample_rate,
                num_channels=meta.channels,
                duration_seconds=meta.duration_seconds,
                codec=meta.audio_codec,
                audio_format=ext.lstrip("."),
            )
        except Exception as exc:
            return AudioValidationResult(
                file_path=path,
                is_valid=False,
                file_size_bytes=file_size,
                sha256_hash=sha256_hash,
                error_message=f"Failed to probe {ext} audio stream: {exc}",
            )

