"""Video dataset validation, integrity inspection, and manifest generation engine.

Leverages FFprobe and media container probing from Step 06 to enforce:
- Physical file readability and container magic bytes.
- Video stream presence, dimensions, frame rates, and durations.
- Rejection of audio-only, empty, corrupt, or truncated containers.
- Duplicate detection via streaming SHA-256 calculation.
- Annotation and label validation (genuine, manipulated).
- Preservation of original identity and source video group identifiers (`group_id`).
- Strict 10 GiB cumulative dataset size compliance.
- Generation of standardized `SampleMetadata` manifest records.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ai.common.dataset_integrity import (
    CHUNK_SIZE,
    MAX_DATASET_SIZE_BYTES,
    SampleMetadata,
    calculate_sha256,
)
from ai.video.data.constants import ALLOWED_VIDEO_EXTENSIONS
from ai.video.data.exceptions import DatasetSizeLimitExceededError, VideoValidationError
from backend.services.media_probe import (
    MediaProbeError,
    MediaValidationError,
    check_magic_bytes,
    execute_ffprobe_probe,
    find_probe_executable,
    parse_fps,
)

logger = logging.getLogger("securebank.video.validator")


@dataclass
class VideoValidationFailure:
    """Record of a failed video validation check."""
    relative_path: str
    error_type: str
    message: str


@dataclass
class VideoDatasetValidationReport:
    """Comprehensive validation report for a video dataset."""
    dataset_id: str
    scanned_at_utc: str
    total_files_scanned: int = 0
    valid_videos_count: int = 0
    invalid_files_count: int = 0
    total_dataset_bytes: int = 0
    exact_duplicates: Dict[str, List[str]] = field(default_factory=dict)
    label_distribution: Dict[str, int] = field(default_factory=dict)
    manipulation_type_distribution: Dict[str, int] = field(default_factory=dict)
    unique_groups_count: int = 0
    failures: List[VideoValidationFailure] = field(default_factory=list)
    is_size_compliant: bool = True

    @property
    def is_fully_valid(self) -> bool:
        return self.invalid_files_count == 0 and len(self.failures) == 0 and self.is_size_compliant

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VideoDatasetValidator:
    """Incremental, memory-bounded validator for raw and processed video datasets."""

    def __init__(
        self,
        dataset_id: str,
        dataset_dir: str | Path,
        max_dataset_size_bytes: int = MAX_DATASET_SIZE_BYTES,
        max_duration_seconds: float = 600.0,
        min_duration_seconds: float = 0.1,
    ):
        self.dataset_id = dataset_id.strip()
        self.dataset_dir = Path(dataset_dir).resolve()
        self.max_dataset_size_bytes = max_dataset_size_bytes
        self.max_duration_seconds = max_duration_seconds
        self.min_duration_seconds = min_duration_seconds

    def validate_dataset(
        self,
        label_resolver: Optional[Callable[[Path], Tuple[str, Optional[str], str]]] = None,
        probe_ffprobe: bool = True,
    ) -> Tuple[VideoDatasetValidationReport, List[SampleMetadata]]:
        """Scans and validates all video files in the dataset directory incrementally.
        
        Args:
            label_resolver: Optional callable (file_path: Path) -> (label, manipulation_type, group_id).
                            If omitted, uses standard naming conventions or 'unknown'.
            probe_ffprobe: Whether to run full FFprobe stream extraction.
        
        Returns:
            Tuple of (ValidationReport, List[SampleMetadata]).
        """
        report = VideoDatasetValidationReport(
            dataset_id=self.dataset_id,
            scanned_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        sample_records: List[SampleMetadata] = []
        hash_to_paths: Dict[str, List[str]] = {}
        unique_groups: Set[str] = set()

        if not self.dataset_dir.is_dir():
            report.failures.append(
                VideoValidationFailure(
                    relative_path="",
                    error_type="MissingDirectory",
                    message=f"Dataset directory does not exist: {self.dataset_dir}",
                )
            )
            report.is_size_compliant = False
            return report, sample_records

        ffprobe_bin = find_probe_executable() if probe_ffprobe else None

        # Bounded streaming traversal over dataset files
        for root, _, files in os.walk(self.dataset_dir):
            for file_name in files:
                # Skip hidden files and gitkeeps
                if file_name.startswith(".") or file_name == ".gitkeep":
                    continue

                report.total_files_scanned += 1
                full_path = Path(root) / file_name
                rel_path = str(full_path.relative_to(self.dataset_dir)).replace("\\", "/")

                # 1. File extension validation
                ext = full_path.suffix.lower()
                if ext not in ALLOWED_VIDEO_EXTENSIONS:
                    report.invalid_files_count += 1
                    report.failures.append(
                        VideoValidationFailure(
                            relative_path=rel_path,
                            error_type="InvalidExtension",
                            message=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
                        )
                    )
                    continue

                # 2. File size and zero-byte validation
                file_size = full_path.stat().st_size
                if file_size == 0:
                    report.invalid_files_count += 1
                    report.failures.append(
                        VideoValidationFailure(
                            relative_path=rel_path,
                            error_type="ZeroByteFile",
                            message=f"Video file is empty (0 bytes): {rel_path}",
                        )
                    )
                    continue

                report.total_dataset_bytes += file_size
                # Stage 8 (Size limit check during inventory/validation)
                if report.total_dataset_bytes > self.max_dataset_size_bytes:
                    report.is_size_compliant = False
                    report.failures.append(
                        VideoValidationFailure(
                            relative_path=rel_path,
                            error_type="DatasetSizeCeilingExceeded",
                            message=(
                                f"Cumulative dataset size {report.total_dataset_bytes} bytes exceeds "
                                f"the 10 GiB limit ({self.max_dataset_size_bytes} bytes)."
                            ),
                        )
                    )

                # 3. Magic-byte verification
                try:
                    with open(full_path, "rb") as fp:
                        header = fp.read(64)
                    if not check_magic_bytes(header, ext):
                        report.invalid_files_count += 1
                        report.failures.append(
                            VideoValidationFailure(
                                relative_path=rel_path,
                                error_type="CorruptMagicBytes",
                                message=f"File header magic bytes do not match declared container extension '{ext}'",
                            )
                        )
                        continue
                except OSError as exc:
                    report.invalid_files_count += 1
                    report.failures.append(
                        VideoValidationFailure(
                            relative_path=rel_path,
                            error_type="UnreadableFile",
                            message=f"Could not read file: {exc}",
                        )
                    )
                    continue

                # 4. Streaming SHA-256 calculation
                file_hash = calculate_sha256(full_path, chunk_size=CHUNK_SIZE)
                hash_to_paths.setdefault(file_hash, []).append(rel_path)

                # 5. FFprobe container and video stream inspection
                probe_metadata: Dict[str, Any] = {}
                duration_val: Optional[float] = None

                if probe_ffprobe:
                    if not ffprobe_bin:
                        # Missing dependency
                        report.invalid_files_count += 1
                        report.failures.append(
                            VideoValidationFailure(
                                relative_path=rel_path,
                                error_type="ProbeDependencyMissing",
                                message="FFprobe binary is unavailable for video stream validation.",
                            )
                        )
                        continue

                    try:
                        probe_data = execute_ffprobe_probe(full_path)
                    except (MediaValidationError, MediaProbeError) as exc:
                        report.invalid_files_count += 1
                        report.failures.append(
                            VideoValidationFailure(
                                relative_path=rel_path,
                                error_type="CorruptMediaContainer",
                                message=f"FFprobe validation failed: {exc}",
                            )
                        )
                        continue

                    streams = probe_data.get("streams", [])
                    video_streams = [s for s in streams if s.get("codec_type") == "video"]
                    if not video_streams:
                        report.invalid_files_count += 1
                        report.failures.append(
                            VideoValidationFailure(
                                relative_path=rel_path,
                                error_type="MissingVideoStream",
                                message="Media file contains no valid video stream.",
                            )
                        )
                        continue

                    v_stream = video_streams[0]
                    v_codec = v_stream.get("codec_name")
                    v_width = v_stream.get("width", 0)
                    v_height = v_stream.get("height", 0)
                    fps_raw = v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate")
                    parsed_fps = parse_fps(fps_raw) if fps_raw else None

                    # Format container duration
                    fmt = probe_data.get("format", {})
                    dur_raw = fmt.get("duration") or v_stream.get("duration")
                    if dur_raw:
                        try:
                            duration_val = round(float(dur_raw), 3)
                        except (ValueError, TypeError):
                            duration_val = None

                    if duration_val is not None:
                        if duration_val < self.min_duration_seconds or duration_val > self.max_duration_seconds:
                            report.invalid_files_count += 1
                            report.failures.append(
                                VideoValidationFailure(
                                    relative_path=rel_path,
                                    error_type="DurationOutOfBounds",
                                    message=f"Video duration ({duration_val:.2f}s) is out of bounds [{self.min_duration_seconds}s - {self.max_duration_seconds}s]",
                                )
                            )
                            continue

                    probe_metadata = {
                        "video_codec": v_codec,
                        "width": v_width,
                        "height": v_height,
                        "fps": parsed_fps,
                        "container_format": fmt.get("format_name"),
                        "bit_rate": fmt.get("bit_rate"),
                    }

                # 6. Resolve label and group_id
                if label_resolver:
                    label, manip_type, group_id = label_resolver(full_path)
                else:
                    label, manip_type, group_id = self._default_label_resolver(full_path)

                if not group_id:
                    # Missing group ID warning/failure
                    report.failures.append(
                        VideoValidationFailure(
                            relative_path=rel_path,
                            error_type="MissingGroupId",
                            message=f"Video sample lacks group identifier: identity leakage cannot be prevented.",
                        )
                    )

                unique_groups.add(group_id)
                report.label_distribution[label] = report.label_distribution.get(label, 0) + 1
                if manip_type:
                    report.manipulation_type_distribution[manip_type] = (
                        report.manipulation_type_distribution.get(manip_type, 0) + 1
                    )

                sample = SampleMetadata(
                    sample_id=f"{self.dataset_id}_{Path(rel_path).stem}",
                    dataset_id=self.dataset_id,
                    relative_path=f"datasets/raw/{self.dataset_id}/{rel_path}",
                    modality="video",
                    file_size_bytes=file_size,
                    sha256_hash=file_hash,
                    label=label,
                    group_id=group_id,
                    manipulation_type=manip_type,
                    split=None,
                    duration_seconds=duration_val,
                    media_metadata=probe_metadata,
                )
                sample_records.append(sample)
                report.valid_videos_count += 1

        # Check duplicates
        for h, paths in hash_to_paths.items():
            if len(paths) > 1:
                report.exact_duplicates[h] = paths

        report.unique_groups_count = len(unique_groups)
        return report, sample_records

    def _default_label_resolver(self, path: Path) -> Tuple[str, Optional[str], str]:
        """Resolves label and grouping using standard filename/folder conventions."""
        stem = path.stem.lower()
        parts = [p.lower() for p in path.parts]

        # Check folder or filename clues
        is_manipulated = any(term in stem or term in parts for term in ("fake", "manipulated", "deepfake", "swap"))
        is_genuine = any(term in stem or term in parts for term in ("real", "genuine", "authentic", "original"))

        if is_manipulated and not is_genuine:
            label = "manipulated"
            manip_type = "deepfake"
        elif is_genuine and not is_manipulated:
            label = "genuine"
            manip_type = None
        else:
            label = "unknown"
            manip_type = None

        # Derive group_id
        # In datasets like FaceForensics, 000_003.mp4 -> group is original 000
        # In Celeb-DF, id0_id1_0000.mp4 -> group is id0
        # If no underscore, use file stem prefix
        if "_" in stem:
            group_id = stem.split("_")[0]
        else:
            group_id = stem

        return label, manip_type, group_id

    def save_manifest_and_report(
        self,
        samples: List[SampleMetadata],
        report: VideoDatasetValidationReport,
        manifest_output_dir: Optional[str | Path] = None,
        report_output_dir: Optional[str | Path] = None,
    ) -> Tuple[Path, Path]:
        """Saves generated manifest.json and validation_report.json to standard directories."""
        # Standard repository conventions:
        # Manifests: datasets/manifests/<dataset_id>/manifest.json
        # Metadata/Reports: datasets/metadata/<dataset_id>/validation_report.json
        root_dir = self.dataset_dir.parent.parent

        manifest_dir = Path(manifest_output_dir) if manifest_output_dir else (root_dir / "manifests" / self.dataset_id)
        report_dir = Path(report_output_dir) if report_output_dir else (root_dir / "metadata" / self.dataset_id)

        manifest_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = manifest_dir / "manifest.json"
        report_path = report_dir / "validation_report.json"

        manifest_data = {
            "dataset_id": self.dataset_id,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "total_samples": len(samples),
            "total_dataset_bytes": report.total_dataset_bytes,
            "samples": [s.to_dict() for s in samples],
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)

        logger.info("Saved video dataset manifest to %s", manifest_path)
        logger.info("Saved video validation report to %s", report_path)
        return manifest_path, report_path

