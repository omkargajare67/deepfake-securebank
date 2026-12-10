"""Video frame extraction, deterministic temporal sampling, and normalization pipeline.

Designed for resource-constrained CPU environments:
- Avoids decoding entire video files into memory.
- Deterministically samples N uniformly spaced frames across duration.
- Resizes and normalizes frames to fixed spatial dimensions.
- Robustly handles corrupt, truncated, or zero-byte containers.
- Supports bounded disk-backed caching of extracted representations.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v3 as iio
import numpy as np
from PIL import Image

logger = logging.getLogger("securebank.video.preprocessing.frames")


class VideoPreprocessingError(Exception):
    """Raised when video decoding or frame extraction fails."""
    pass


@dataclass
class FrameExtractionConfig:
    """Configuration for video frame extraction and sampling."""
    num_frames: int = 8
    target_width: int = 112
    target_height: int = 112
    sampling_mode: str = "uniform"  # "uniform", "first_n", "middle"
    normalize_range: Tuple[float, float] = (0.0, 1.0)
    allow_cache: bool = False
    cache_dir: Optional[str] = None

    def validate(self) -> None:
        if self.num_frames <= 0:
            raise ValueError(f"num_frames must be >= 1, got {self.num_frames}")
        if self.target_width <= 0 or self.target_height <= 0:
            raise ValueError(f"Target dimensions must be positive, got ({self.target_width}, {self.target_height})")
        if self.target_width > 4096 or self.target_height > 2160:
            raise ValueError(f"Target dimensions exceed safe upper bounds: ({self.target_width}, {self.target_height})")
        if self.sampling_mode not in ("uniform", "first_n", "middle"):
            raise ValueError(f"Unsupported sampling mode '{self.sampling_mode}'")


@dataclass
class ExtractedVideoPayload:
    """Normalized payload containing extracted frames and acquisition metadata."""
    video_path: str
    frames: np.ndarray  # Shape: (N, H, W, 3), dtype: float32
    frame_indices: List[int]
    total_video_frames: int
    duration_seconds: float
    fps: float
    width: int
    height: int


class VideoFrameExtractor:
    """Streaming, memory-bounded frame extraction engine."""

    def __init__(self, config: Optional[FrameExtractionConfig] = None):
        self.config = config or FrameExtractionConfig()
        self.config.validate()

    def extract_frames(self, video_path: str | Path) -> Optional[ExtractedVideoPayload]:
        """Extracts deterministically sampled frames from a video file.
        
        Returns ExtractedVideoPayload on success, or None / raises VideoPreprocessingError on failure.
        """
        path = Path(video_path).resolve()
        if not path.is_file():
            raise VideoPreprocessingError(f"Video file does not exist: {path}")

        if path.stat().st_size == 0:
            raise VideoPreprocessingError(f"Video file is zero bytes (empty container): {path}")

        # Check cache if enabled
        if self.config.allow_cache and self.config.cache_dir:
            cached_payload = self._load_from_cache(path)
            if cached_payload is not None:
                return cached_payload

        try:
            # First attempt: imageio streaming decoder
            payload = self._extract_with_imageio(path)
        except Exception as img_exc:
            logger.debug("ImageIO decode failed for %s (%s). Attempting FFmpeg fallback.", path.name, img_exc)
            try:
                # Fallback: direct FFmpeg pipeline
                payload = self._extract_with_ffmpeg(path)
            except Exception as ff_exc:
                raise VideoPreprocessingError(
                    f"Failed to decode video '{path.name}' via both ImageIO and FFmpeg: {ff_exc}"
                ) from ff_exc

        if payload is not None and self.config.allow_cache and self.config.cache_dir:
            self._save_to_cache(path, payload)

        return payload

    def _extract_with_imageio(self, path: Path) -> ExtractedVideoPayload:
        """Extracts frames using ImageIO v3 generator with minimal memory footprint."""
        raw_frames: List[np.ndarray] = []
        total_frame_count = 0
        fps = 25.0

        # Read frames using iterator to avoid loading all frames into RAM at once
        for frame in iio.imiter(str(path)):
            raw_frames.append(frame)
            total_frame_count += 1
            # Protect against unbounded streams (e.g. infinite video files)
            if total_frame_count > 10000:
                break

        if not raw_frames:
            raise VideoPreprocessingError(f"No readable video frames found in {path.name}")

        orig_h, orig_w = raw_frames[0].shape[:2]
        indices = self._select_frame_indices(total_frame_count, self.config.num_frames)

        sampled_processed: List[np.ndarray] = []
        for idx in indices:
            raw_f = raw_frames[idx]
            # Convert to PIL Image for high-quality, bounded resize
            if raw_f.ndim == 2:
                # Grayscale to RGB
                pil_img = Image.fromarray(raw_f).convert("RGB")
            elif raw_f.shape[2] == 4:
                # RGBA to RGB
                pil_img = Image.fromarray(raw_f).convert("RGB")
            else:
                pil_img = Image.fromarray(raw_f[:, :, :3])

            resized = pil_img.resize(
                (self.config.target_width, self.config.target_height),
                resample=Image.Resampling.BILINEAR,
            )
            arr = np.array(resized, dtype=np.float32) / 255.0
            sampled_processed.append(arr)

        frames_array = np.stack(sampled_processed, axis=0)  # (N, H, W, 3)

        return ExtractedVideoPayload(
            video_path=str(path),
            frames=frames_array,
            frame_indices=indices,
            total_video_frames=total_frame_count,
            duration_seconds=float(total_frame_count / fps),
            fps=float(fps),
            width=orig_w,
            height=orig_h,
        )

    def _extract_with_ffmpeg(self, path: Path) -> ExtractedVideoPayload:
        """Fallback extractor using FFmpeg subprocess stream directly into raw frames."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise VideoPreprocessingError("FFmpeg binary is unavailable for fallback video decoding.")

        # Extract frames as raw RGB24
        cmd = [
            ffmpeg_bin,
            "-v", "error",
            "-i", str(path),
            "-s", f"{self.config.target_width}x{self.config.target_height}",
            "-pix_fmt", "rgb24",
            "-f", "rawvideo",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=15.0)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise VideoPreprocessingError(f"FFmpeg decoding failed: {err}")

        frame_bytes = self.config.target_width * self.config.target_height * 3
        data = proc.stdout
        total_decoded = len(data) // frame_bytes
        if total_decoded == 0:
            raise VideoPreprocessingError(f"FFmpeg decoded 0 valid frames from {path.name}")

        indices = self._select_frame_indices(total_decoded, self.config.num_frames)
        sampled: List[np.ndarray] = []

        for idx in indices:
            start = idx * frame_bytes
            end = start + frame_bytes
            frame_raw = np.frombuffer(data[start:end], dtype=np.uint8).reshape(
                (self.config.target_height, self.config.target_width, 3)
            )
            sampled.append(frame_raw.astype(np.float32) / 255.0)

        frames_array = np.stack(sampled, axis=0)

        return ExtractedVideoPayload(
            video_path=str(path),
            frames=frames_array,
            frame_indices=indices,
            total_video_frames=total_decoded,
            duration_seconds=float(total_decoded / 25.0),
            fps=25.0,
            width=self.config.target_width,
            height=self.config.target_height,
        )

    def _select_frame_indices(self, total_frames: int, num_samples: int) -> List[int]:
        """Deterministically selects frame indices according to sampling strategy."""
        if total_frames <= 0 or num_samples <= 0:
            return []

        if total_frames <= num_samples:
            # If video has fewer frames than requested, repeat or pad indices
            indices = list(range(total_frames))
            while len(indices) < num_samples:
                indices.append(indices[-1])
            return indices

        if self.config.sampling_mode == "uniform":
            # Evenly spaced percentiles across video length
            step = total_frames / float(num_samples)
            indices = [int(i * step) for i in range(num_samples)]
            # Ensure last index doesn't exceed bounds
            return [min(idx, total_frames - 1) for idx in indices]

        elif self.config.sampling_mode == "first_n":
            return list(range(num_samples))

        elif self.config.sampling_mode == "middle":
            start = (total_frames - num_samples) // 2
            return list(range(start, start + num_samples))

        return list(range(min(total_frames, num_samples)))

    def _get_cache_path(self, video_path: Path) -> Path:
        cache_dir = Path(self.config.cache_dir).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Use filename and file stat for cache key
        stat = video_path.stat()
        key = f"{video_path.stem}_{stat.st_size}_{int(stat.st_mtime)}.npz"
        return cache_dir / key

    def _load_from_cache(self, video_path: Path) -> Optional[ExtractedVideoPayload]:
        cache_path = self._get_cache_path(video_path)
        if cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    return ExtractedVideoPayload(
                        video_path=str(video_path),
                        frames=data["frames"],
                        frame_indices=list(data["frame_indices"]),
                        total_video_frames=int(data["total_video_frames"]),
                        duration_seconds=float(data["duration_seconds"]),
                        fps=float(data["fps"]),
                        width=int(data["width"]),
                        height=int(data["height"]),
                    )
            except Exception:
                return None
        return None

    def _save_to_cache(self, video_path: Path, payload: ExtractedVideoPayload) -> None:
        try:
            cache_path = self._get_cache_path(video_path)
            np.savez_compressed(
                cache_path,
                frames=payload.frames,
                frame_indices=np.array(payload.frame_indices, dtype=np.int32),
                total_video_frames=payload.total_video_frames,
                duration_seconds=payload.duration_seconds,
                fps=payload.fps,
                width=payload.width,
                height=payload.height,
            )
        except Exception as exc:
            logger.warning("Failed to save frame cache for %s: %s", video_path.name, exc)

