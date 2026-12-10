"""Media probing, magic-byte inspection, and normalized metadata extraction for DeepFake SecureBank.

Provides:
- Magic-byte container signature verification.
- Sandboxed, bounded FFprobe execution with subprocess controls.
- Structural validation for video and audio streams (resolutions, durations, fps, codecs).
- Normalized metadata schemas for downstream biometric AI models.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.core.config import SecuritySettings, get_settings
from backend.core.exceptions import (
    MediaProbeDependencyError,
    MediaProbeError,
    MediaProbeTimeoutError,
    MediaValidationError,
)

logger = logging.getLogger("securebank.media.probe")


# ==============================================================================
# Magic Byte Signatures for Allowlisted Formats
# ==============================================================================
def check_magic_bytes(header: bytes, ext: str) -> bool:
    """Verifies initial byte signatures against the claimed container extension.
    
    Acts as early defense against disguised non-media payloads before parser invocation.
    """
    clean_ext = ext.strip().lstrip(".").lower()

    if clean_ext in ("mp4", "m4a", "mov"):
        # ISO Base Media File Format (ISOBMFF) boxes:
        # Offset 4 usually contains 'ftyp', 'moov', 'wide', or 'free'
        if len(header) >= 8 and header[4:8] in (b"ftyp", b"moov", b"wide", b"free", b"skip"):
            return True
        return False

    if clean_ext == "webm":
        # EBML Header: \x1a\x45\xdf\xa3
        return header.startswith(b"\x1a\x45\xdf\xa3")

    if clean_ext == "avi":
        # RIFF header with AVI form type: RIFF....AVI 
        return len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"AVI "

    if clean_ext == "wav":
        # RIFF header with WAVE form type: RIFF....WAVE
        return len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WAVE"

    if clean_ext == "mp3":
        # ID3v2 tag (ID3) or MPEG sync frame (\xff\xfb, \xff\xf3, \xff\xf2, \xff\xfa, \xff\xe3)
        if header.startswith(b"ID3"):
            return True
        if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
            return True
        return False

    if clean_ext == "flac":
        # Free Lossless Audio Codec: 'fLaC'
        return header.startswith(b"fLaC")

    if clean_ext == "ogg":
        # Ogg Container: 'OggS'
        return header.startswith(b"OggS")

    # If extension is not in the explicit magic byte registry, require probing
    return False


def verify_file_signature(file_path: Path, expected_ext: str) -> None:
    """Reads first 64 bytes and validates container signature."""
    try:
        with open(file_path, "rb") as f:
            header = f.read(64)
    except OSError as exc:
        raise MediaValidationError(f"Could not read uploaded file signature: {str(exc)}") from exc

    if not header:
        raise MediaValidationError("File is empty or truncated.")

    if not check_magic_bytes(header, expected_ext):
        raise MediaValidationError(
            f"File content does not match expected container format for .{expected_ext} extension."
        )


# ==============================================================================
# FFprobe / FFmpeg Resolution and Probe Execution
# ==============================================================================
def find_probe_executable(settings: Optional[SecuritySettings] = None) -> Optional[str]:
    """Finds ffprobe binary location via configuration or system PATH."""
    active_settings = settings or get_settings()
    if active_settings.ffprobe_path:
        p = Path(active_settings.ffprobe_path)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    return shutil.which("ffprobe")


def find_ffmpeg_executable(settings: Optional[SecuritySettings] = None) -> Optional[str]:
    """Finds ffmpeg binary location via configuration or system PATH."""
    active_settings = settings or get_settings()
    if active_settings.ffmpeg_path:
        p = Path(active_settings.ffmpeg_path)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    return shutil.which("ffmpeg")


def is_probe_available(settings: Optional[SecuritySettings] = None) -> bool:
    """Returns True if ffprobe executable is located and runnable."""
    return find_probe_executable(settings) is not None


def get_probe_version(probe_bin: Optional[str] = None) -> Optional[str]:
    """Retrieves short version banner from ffprobe without leaking system details."""
    binary = probe_bin or find_probe_executable()
    if not binary:
        return None
    try:
        proc = subprocess.run(
            [binary, "-version"],
            capture_output=True,
            text=True,
            timeout=2.0,
            shell=False,
        )
        if proc.returncode == 0 and proc.stdout:
            first_line = proc.stdout.splitlines()[0]
            # e.g. "ffprobe version 9.0.2..."
            return first_line.strip()
    except Exception:
        pass
    return "available"


def execute_ffprobe_probe(file_path: Path, settings: Optional[SecuritySettings] = None) -> Dict[str, Any]:
    """Executes sandboxed ffprobe command to extract container and stream descriptors."""
    active_settings = settings or get_settings()
    probe_bin = find_probe_executable(active_settings)

    if not probe_bin:
        logger.error("FFprobe binary not found. Media validation rejected.")
        raise MediaProbeDependencyError("Media inspection utility is unavailable on the host system.")

    cmd = [
        probe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=format_name,duration,size,bit_rate:stream=codec_name,codec_type,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels",
        "-of",
        "json",
        str(file_path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=active_settings.media_probe_timeout_seconds,
            cwd=str(file_path.parent),
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        logger.warning("FFprobe probe timed out for temporary file %s", file_path.name)
        raise MediaProbeTimeoutError("Media probe analysis timed out.") from exc
    except FileNotFoundError as exc:
        raise MediaProbeDependencyError("Media inspection utility could not be executed.") from exc
    except Exception as exc:
        raise MediaProbeError(f"Unexpected probe invocation error: {str(exc)}") from exc

    if len(proc.stdout) > active_settings.max_probe_output_bytes:
        raise MediaProbeError("Media parser output exceeded maximum allowed size.")

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        logger.warning("FFprobe inspection failed [code=%d]: %s", proc.returncode, err_msg)
        raise MediaValidationError("Uploaded file is corrupted, malformed, or an unreadable media container.")

    try:
        raw_json = proc.stdout.decode("utf-8", errors="replace")
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise MediaProbeError("Invalid JSON returned by media inspection utility.") from exc

    return data


# ==============================================================================
# Normalized Metadata Dataclasses
# ==============================================================================
@dataclass
class VideoMetadata:
    """Normalized structural metadata for biometric video assets."""
    container_format: str
    duration_seconds: float
    width: int
    height: int
    fps: float
    video_codec: str
    has_audio: bool
    audio_codec: Optional[str]
    file_size_bytes: int
    sha256_checksum: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AudioMetadata:
    """Normalized structural metadata for biometric audio assets."""
    container_format: str
    duration_seconds: float
    sample_rate: int
    channels: int
    audio_codec: str
    bit_rate: Optional[int]
    file_size_bytes: int
    sha256_checksum: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==============================================================================
# Format & Metadata Validation Logic
# ==============================================================================
def parse_fps(rate_str: Optional[str]) -> float:
    """Parses fractional frame rate strings (e.g. '30/1', '24000/1001', '25/1')."""
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, denom = rate_str.split("/", 1)
        try:
            n = float(num)
            d = float(denom)
            return round(n / d, 2) if d != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 2)
    except ValueError:
        return 0.0


def validate_and_extract_video_metadata(
    probe_data: Dict[str, Any],
    file_size_bytes: int,
    sha256_checksum: str,
    settings: Optional[SecuritySettings] = None,
) -> VideoMetadata:
    """Validates structural video characteristics against security bounds and returns VideoMetadata."""
    active_settings = settings or get_settings()

    format_info = probe_data.get("format", {})
    streams = probe_data.get("streams", [])

    # Find video stream
    video_stream: Optional[Dict[str, Any]] = None
    audio_stream: Optional[Dict[str, Any]] = None

    for s in streams:
        c_type = s.get("codec_type")
        if c_type == "video" and video_stream is None:
            video_stream = s
        elif c_type == "audio" and audio_stream is None:
            audio_stream = s

    if not video_stream:
        raise MediaValidationError("Validation error: No valid video stream found in uploaded file.")

    # 1. Container format
    container = format_info.get("format_name", "unknown")

    # 2. Duration check
    raw_duration = video_stream.get("duration") or format_info.get("duration")
    if raw_duration is None:
        raise MediaValidationError("Validation error: Media duration could not be determined.")
    try:
        duration_s = float(raw_duration)
    except ValueError as exc:
        raise MediaValidationError("Validation error: Invalid duration format.") from exc

    if duration_s <= 0.0:
        raise MediaValidationError("Validation error: Media duration must be greater than zero.")
    if duration_s > active_settings.max_video_duration_seconds:
        raise MediaValidationError(
            f"Validation error: Video duration ({duration_s:.1f}s) exceeds maximum limit "
            f"({active_settings.max_video_duration_seconds:.1f}s)."
        )

    # 3. Dimensions & Resolution
    width = video_stream.get("width")
    height = video_stream.get("height")
    if not width or not height or width <= 0 or height <= 0:
        raise MediaValidationError("Validation error: Invalid video resolution dimensions.")

    if width > active_settings.max_video_width or height > active_settings.max_video_height:
        raise MediaValidationError(
            f"Validation error: Video dimensions ({width}x{height}) exceed maximum allowed "
            f"({active_settings.max_video_width}x{active_settings.max_video_height})."
        )

    # 4. Frame rate
    fps = parse_fps(video_stream.get("avg_frame_rate")) or parse_fps(video_stream.get("r_frame_rate"))
    if fps > active_settings.max_video_fps:
        raise MediaValidationError(
            f"Validation error: Video frame rate ({fps:.1f} fps) exceeds maximum limit "
            f"({active_settings.max_video_fps:.1f} fps)."
        )

    # 5. Codecs
    video_codec = video_stream.get("codec_name", "unknown")
    audio_codec = audio_stream.get("codec_name") if audio_stream else None

    return VideoMetadata(
        container_format=container,
        duration_seconds=round(duration_s, 3),
        width=int(width),
        height=int(height),
        fps=fps,
        video_codec=video_codec,
        has_audio=audio_stream is not None,
        audio_codec=audio_codec,
        file_size_bytes=file_size_bytes,
        sha256_checksum=sha256_checksum,
    )


def validate_and_extract_audio_metadata(
    probe_data: Dict[str, Any],
    file_size_bytes: int,
    sha256_checksum: str,
    settings: Optional[SecuritySettings] = None,
) -> AudioMetadata:
    """Validates structural audio characteristics against security bounds and returns AudioMetadata."""
    active_settings = settings or get_settings()

    format_info = probe_data.get("format", {})
    streams = probe_data.get("streams", [])

    audio_stream: Optional[Dict[str, Any]] = None
    for s in streams:
        if s.get("codec_type") == "audio":
            audio_stream = s
            break

    if not audio_stream:
        raise MediaValidationError("Validation error: No valid audio stream found in uploaded file.")

    container = format_info.get("format_name", "unknown")

    # Duration check
    raw_duration = audio_stream.get("duration") or format_info.get("duration")
    if raw_duration is None:
        raise MediaValidationError("Validation error: Media duration could not be determined.")
    try:
        duration_s = float(raw_duration)
    except ValueError as exc:
        raise MediaValidationError("Validation error: Invalid duration format.") from exc

    if duration_s <= 0.0:
        raise MediaValidationError("Validation error: Media duration must be greater than zero.")
    if duration_s > active_settings.max_audio_duration_seconds:
        raise MediaValidationError(
            f"Validation error: Audio duration ({duration_s:.1f}s) exceeds maximum limit "
            f"({active_settings.max_audio_duration_seconds:.1f}s)."
        )

    # Sample rate & Channels
    sample_rate = audio_stream.get("sample_rate")
    channels = audio_stream.get("channels")
    try:
        sr_val = int(sample_rate) if sample_rate else 0
        ch_val = int(channels) if channels else 0
    except ValueError:
        raise MediaValidationError("Validation error: Invalid audio stream channel or sample rate values.")

    if sr_val <= 0 or sr_val > 384000:
        raise MediaValidationError(f"Validation error: Unsupported audio sample rate ({sr_val} Hz).")
    if ch_val <= 0 or ch_val > 32:
        raise MediaValidationError(f"Validation error: Unsupported channel count ({ch_val}).")

    # Codec & Bitrate
    audio_codec = audio_stream.get("codec_name", "unknown")
    raw_bitrate = format_info.get("bit_rate") or audio_stream.get("bit_rate")
    bit_rate: Optional[int] = None
    if raw_bitrate:
        try:
            bit_rate = int(raw_bitrate)
        except ValueError:
            pass

    return AudioMetadata(
        container_format=container,
        duration_seconds=round(duration_s, 3),
        sample_rate=sr_val,
        channels=ch_val,
        audio_codec=audio_codec,
        bit_rate=bit_rate,
        file_size_bytes=file_size_bytes,
        sha256_checksum=sha256_checksum,
    )


# ==============================================================================
# Capability Discovery
# ==============================================================================
def get_media_pipeline_capabilities() -> Dict[str, Any]:
    """Exposes operational pipeline capabilities without leaking server internals or secret paths."""
    settings = get_settings()
    probe_ok = is_probe_available(settings)
    probe_ver = get_probe_version() if probe_ok else None
    ffmpeg_ok = find_ffmpeg_executable(settings) is not None

    return {
        "media_probing": {
            "available": probe_ok,
            "version": probe_ver,
            "timeout_seconds": settings.media_probe_timeout_seconds,
        },
        "ffmpeg": {
            "available": ffmpeg_ok,
        },
        "upload_limits": {
            "max_video_upload_size_bytes": settings.max_video_upload_size_bytes,
            "max_video_upload_size_mib": round(settings.max_video_upload_size_bytes / (1024 * 1024), 2),
            "max_audio_upload_size_bytes": settings.max_audio_upload_size_bytes,
            "max_audio_upload_size_mib": round(settings.max_audio_upload_size_bytes / (1024 * 1024), 2),
            "max_video_duration_seconds": settings.max_video_duration_seconds,
            "max_audio_duration_seconds": settings.max_audio_duration_seconds,
            "max_video_dimensions": {
                "width": settings.max_video_width,
                "height": settings.max_video_height,
            },
            "max_video_fps": settings.max_video_fps,
        },
        "supported_formats": {
            "video_extensions": settings.allowed_video_extensions,
            "audio_extensions": settings.allowed_audio_extensions,
        },
    }
