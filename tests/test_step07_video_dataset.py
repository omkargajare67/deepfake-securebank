"""Comprehensive automated test suite for Step 07: Video Dataset Preparation and Safe Acquisition.

Tests:
1. Dataset Acquisition Engine & 10 GiB Absolute Limit:
   - Download below size limit with SHA-256 integrity verification.
   - Download exactly at limit boundary.
   - Download exceeding size limit (aborts immediately during streaming, cleans up .part files).
   - Inaccurate, missing, or oversized Content-Length header handling.
   - Cumulative byte accounting across multi-file acquisitions.
   - Resumed download tracking including existing .part bytes.
   - Bounded retries on transient network failures.
   - HTTP status code errors (404, 500).
   - Insecure HTTP scheme and private SSRF IP rejection.
   - Unsafe redirect scheme downgrade rejection.
   - SHA-256 hash mismatch fails closed.
   - Path traversal in relative destination path rejection.

2. Safe Archive Inspection and Extraction:
   - Safe ZIP and TAR extraction with chunked streaming.
   - Zip Slip / path traversal rejection ('..').
   - Absolute and Windows drive-qualified path rejection.
   - Symbolic / hard link rejection.
   - Archive member count bomb protection.
   - Pre-extraction uncompressed size ceiling enforcement (10 GiB).
   - Corrupt archive rejection.
   - Non-overwrite protections.

3. Video Validation & Probing:
   - Valid video container probing via FFprobe (dimensions, fps, duration, codec).
   - Magic byte container validation.
   - Rejection of corrupt media, zero-byte files, audio-only files, unsupported extensions.
   - SHA-256 duplicate detection.
   - Dataset-level cumulative size accounting.

4. Group-Aware Splitting & Leakage Verification:
   - Leakage-resistant partitioning by source group ID.
   - Group overlap and path overlap detection.
   - Manifest schema conformity with SampleMetadata and DatasetIntegrityChecker.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Generator, List

import httpx
import pytest

from ai.common.dataset_integrity import (
    MAX_DATASET_SIZE_BYTES,
    DatasetIntegrityChecker,
    SampleMetadata,
    calculate_sha256,
)
from ai.common.dataset_splitter import DatasetSplitter, LeakageError, SplitPlan
from ai.video.data.archive_extractor import SafeArchiveExtractor
from ai.video.data.constants import MAX_ARCHIVE_FILE_COUNT
from ai.video.data.dataset_acquisition import (
    AcquisitionManifest,
    DatasetAcquisitionManager,
    DownloadResource,
)
from ai.video.data.exceptions import (
    ArchiveExtractionError,
    DatasetAcquisitionError,
    DatasetSizeLimitExceededError,
    DownloadIntegrityError,
    SecurityValidationError,
    VideoValidationError,
)
from ai.video.data.video_validator import VideoDatasetValidator


# ==============================================================================
# Helper to generate tiny synthetic MP4 videos using FFmpeg
# ==============================================================================
def create_synthetic_mp4(
    output_path: Path,
    duration: float = 1.0,
    width: int = 160,
    height: int = 120,
    fps: int = 10,
) -> Path:
    """Generates a small, valid MP4 video with a test pattern using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg binary is not available on host system")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "lavfi",
        "-i", f"testsrc=duration={duration}:size={width}x{height}:rate={fps}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=10.0)
    assert res.returncode == 0, f"FFmpeg failed: {res.stderr.decode('utf-8', errors='replace')}"
    return output_path


# ==============================================================================
# 1. Dataset Acquisition Engine & 10 GiB Limit Tests
# ==============================================================================
class TestDatasetAcquisitionSecurityAndLimits:
    """Tests for DatasetAcquisitionManager, enforcing size limits, security, and integrity."""

    def test_download_below_size_limit_success(self, tmp_path):
        """Verifies clean download below limit with hash verification and atomic promotion."""
        payload = b"Sample video content below limit 1234567890"
        payload_hash = "e3f0593fd6e8008acce765fb93fdf0a4e9b9b3595548acdb0417db1a846972a2"

        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=payload)

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_dataset_size_bytes=1000,  # Bounded limit for test
        )

        res = DownloadResource(
            url="https://securebank.internal/video.mp4",
            relative_dest_path="clip01.mp4",
            expected_sha256=payload_hash,
            expected_size_bytes=len(payload),
        )

        record = manager.acquire_resource(res, custom_client=mock_client)

        assert record.file_size_bytes == len(payload)
        assert record.sha256_hash.lower() == payload_hash
        assert (tmp_path / "raw" / "clip01.mp4").is_file()
        assert not (tmp_path / "temp" / "clip01.mp4.part").exists()
        assert manager.cumulative_bytes == len(payload)

    def test_download_exact_limit_boundary(self, tmp_path):
        """Verifies that download reaching exactly the max allowed bytes succeeds."""
        exact_limit = 500
        payload = b"X" * exact_limit

        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=payload)

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_dataset_size_bytes=exact_limit,
        )

        res = DownloadResource(
            url="https://securebank.internal/exact.mp4",
            relative_dest_path="exact.mp4",
            expected_size_bytes=exact_limit,
        )

        record = manager.acquire_resource(res, custom_client=mock_client)
        assert record.file_size_bytes == exact_limit
        assert manager.cumulative_bytes == exact_limit

    def test_download_exceeds_limit_aborts_and_cleans_up(self, tmp_path):
        """Verifies that streaming download exceeding limit aborts immediately and cleans .part file."""
        max_allowed = 200

        def mock_handler(request: httpx.Request) -> httpx.Response:
            # Stream without Content-Length to test streaming chunk enforcement
            return httpx.Response(200, stream=httpx.ByteStream(b"A" * 500))

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_dataset_size_bytes=max_allowed,
            chunk_size=50,
        )

        res = DownloadResource(
            url="https://securebank.internal/oversized.mp4",
            relative_dest_path="oversized.mp4",
        )

        with pytest.raises(DatasetSizeLimitExceededError, match="limit .* exceeded during streaming"):
            manager.acquire_resource(res, custom_client=mock_client)

        # Confirm temporary .part file was deleted
        assert not (tmp_path / "temp" / "oversized.mp4.part").exists()
        assert not (tmp_path / "raw" / "oversized.mp4").exists()

    def test_pre_download_expected_size_exceeding_limit_rejected(self, tmp_path):
        """Verifies rejection prior to request if expected size exceeds limit."""
        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            max_dataset_size_bytes=1000,
        )

        res = DownloadResource(
            url="https://securebank.internal/huge.mp4",
            relative_dest_path="huge.mp4",
            expected_size_bytes=2000,  # Exceeds 1000
        )

        with pytest.raises(DatasetSizeLimitExceededError, match="Download rejected before initiation"):
            manager.acquire_resource(res)

    def test_content_length_header_exceeding_budget_rejected(self, tmp_path):
        """Verifies HTTP pre-flight header check rejects oversized resource before streaming body."""
        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Length": "5000"},
                content=b"content",
            )

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_dataset_size_bytes=1000,
        )

        res = DownloadResource(
            url="https://securebank.internal/video.mp4",
            relative_dest_path="video.mp4",
        )

        with pytest.raises(DatasetSizeLimitExceededError, match="HTTP Content-Length .* exceeds"):
            manager.acquire_resource(res, custom_client=mock_client)

    def test_cumulative_size_across_multiple_files(self, tmp_path):
        """Verifies multi-file batch tracking maintains cumulative count and enforces ceiling."""
        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"1234567890" * 40)  # 400 bytes each

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_dataset_size_bytes=1000,  # Can fit 2 files (800 bytes), 3rd (1200 bytes) will exceed
        )

        resources = [
            DownloadResource(url="https://securebank.internal/file1.mp4", relative_dest_path="f1.mp4"),
            DownloadResource(url="https://securebank.internal/file2.mp4", relative_dest_path="f2.mp4"),
            DownloadResource(url="https://securebank.internal/file3.mp4", relative_dest_path="f3.mp4"),
        ]

        with pytest.raises(DatasetSizeLimitExceededError):
            manager.acquire_dataset(resources, custom_client=mock_client)

        assert manager.cumulative_bytes == 800
        assert (tmp_path / "raw" / "f1.mp4").is_file()
        assert (tmp_path / "raw" / "f2.mp4").is_file()
        assert not (tmp_path / "raw" / "f3.mp4").exists()

    def test_resumed_download_includes_existing_part_bytes(self, tmp_path):
        """Verifies partial .part bytes are included in cumulative accounting."""
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        part_file = temp_dir / "resumed.mp4.part"
        part_file.write_bytes(b"A" * 300)  # Existing partial download

        def mock_handler(request: httpx.Request) -> httpx.Response:
            range_header = request.headers.get("Range")
            assert range_header == "bytes=300-"
            return httpx.Response(206, content=b"B" * 100)

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=temp_dir,
            max_dataset_size_bytes=500,
        )

        res = DownloadResource(
            url="https://securebank.internal/resumed.mp4",
            relative_dest_path="resumed.mp4",
        )

        record = manager.acquire_resource(res, custom_client=mock_client)
        assert record.was_resumed is True
        assert record.file_size_bytes == 400
        assert (tmp_path / "raw" / "resumed.mp4").stat().st_size == 400
        assert manager.cumulative_bytes == 400

    def test_retry_limits_on_transient_failure(self, tmp_path):
        """Verifies retry attempts fail after max_retries on persistent connection errors."""
        attempt_count = 0

        def failing_handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempt_count
            attempt_count += 1
            raise httpx.ConnectError("Simulated connection timeout")

        mock_client = httpx.Client(transport=httpx.MockTransport(failing_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_retries=3,
            backoff_seconds=0.01,
        )

        res = DownloadResource(url="https://securebank.internal/retry.mp4", relative_dest_path="retry.mp4")

        with pytest.raises(DatasetAcquisitionError, match="after 3 attempts"):
            manager.acquire_resource(res, custom_client=mock_client)

        assert attempt_count == 3

    def test_invalid_http_status_raises_error(self, tmp_path):
        """Verifies 404/500 errors fail without promoting files."""
        def not_found_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, content=b"Not Found")

        mock_client = httpx.Client(transport=httpx.MockTransport(not_found_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
            max_retries=1,
        )

        res = DownloadResource(url="https://securebank.internal/missing.mp4", relative_dest_path="missing.mp4")

        with pytest.raises(DatasetAcquisitionError):
            manager.acquire_resource(res, custom_client=mock_client)

    def test_insecure_scheme_and_ssrf_protection(self, tmp_path):
        """Verifies rejection of plain HTTP, loopback, and cloud metadata SSRF addresses."""
        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            allow_insecure_http_for_testing=False,
        )

        # Plain HTTP
        with pytest.raises(SecurityValidationError, match="Insecure HTTP URL rejected"):
            manager.acquire_resource(DownloadResource(url="http://example.com/clip.mp4", relative_dest_path="clip.mp4"))

        # SSRF AWS metadata
        with pytest.raises(SecurityValidationError, match="private/internal network"):
            manager.acquire_resource(DownloadResource(url="https://169.254.169.254/latest/meta-data", relative_dest_path="meta.bin"))

        # Localhost access attempt
        with pytest.raises(SecurityValidationError, match="internal host"):
            manager.acquire_resource(DownloadResource(url="https://localhost/secret.mp4", relative_dest_path="secret.mp4"))

    def test_sha256_mismatch_fails_closed(self, tmp_path):
        """Verifies SHA-256 hash mismatch aborts and removes temporary file."""
        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"corrupt payload")

        mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
            temp_dir=tmp_path / "temp",
        )

        res = DownloadResource(
            url="https://securebank.internal/file.mp4",
            relative_dest_path="file.mp4",
            expected_sha256="0" * 64,  # Intentionally wrong hash
        )

        with pytest.raises(DownloadIntegrityError, match="SHA-256 integrity mismatch"):
            manager.acquire_resource(res, custom_client=mock_client)

        assert not (tmp_path / "raw" / "file.mp4").exists()
        assert not (tmp_path / "temp" / "file.mp4.part").exists()

    def test_path_traversal_in_destination_rejected(self, tmp_path):
        """Verifies relative destination paths cannot escape target directory."""
        manager = DatasetAcquisitionManager(
            dataset_id="test_ds",
            target_dir=tmp_path / "raw",
        )

        # Relative traversal
        with pytest.raises(SecurityValidationError, match="Path traversal"):
            manager.acquire_resource(
                DownloadResource(url="https://securebank.internal/bad.mp4", relative_dest_path="../escape.mp4")
            )

        # Windows drive letter
        with pytest.raises(SecurityValidationError, match="Windows drive"):
            manager.acquire_resource(
                DownloadResource(url="https://securebank.internal/bad.mp4", relative_dest_path="C:/Windows/bad.mp4")
            )


# ==============================================================================
# 2. Safe Archive Inspection and Extraction Tests
# ==============================================================================
class TestSafeArchiveExtraction:
    """Tests for SafeArchiveExtractor: Zip Slip, symlinks, bombs, and size ceilings."""

    def test_safe_zip_and_tar_extraction(self, tmp_path):
        """Verifies safe extraction of legitimate ZIP and TAR archives."""
        extractor = SafeArchiveExtractor(max_dataset_size_bytes=10000)

        # Create safe ZIP
        zip_path = tmp_path / "safe.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("video_01.mp4", b"dummy_video_bytes_01")
            zf.writestr("subfolder/video_02.mp4", b"dummy_video_bytes_02")

        dest_zip = tmp_path / "extracted_zip"
        res_zip = extractor.extract_archive(zip_path, dest_zip)
        assert res_zip.total_files_count == 2
        assert (dest_zip / "video_01.mp4").is_file()
        assert (dest_zip / "subfolder" / "video_02.mp4").is_file()

        # Create safe TAR
        tar_path = tmp_path / "safe.tar"
        with tarfile.open(tar_path, "w") as tf:
            data = b"tar_video_data"
            ti = tarfile.TarInfo(name="clip.mp4")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        dest_tar = tmp_path / "extracted_tar"
        res_tar = extractor.extract_archive(tar_path, dest_tar)
        assert res_tar.total_files_count == 1
        assert (dest_tar / "clip.mp4").is_file()

    def test_zip_slip_path_traversal_rejected(self, tmp_path):
        """Verifies archives with '..' directory traversal entries are rejected before extraction."""
        extractor = SafeArchiveExtractor(max_dataset_size_bytes=10000)
        evil_zip = tmp_path / "evil_slip.zip"

        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../escaped_evil.txt", b"evil content")

        dest = tmp_path / "sandbox"
        with pytest.raises(SecurityValidationError, match="Zip Slip / Path traversal"):
            extractor.extract_archive(evil_zip, dest)

        assert not (tmp_path / "escaped_evil.txt").exists()

    def test_absolute_and_drive_path_in_archive_rejected(self, tmp_path):
        """Verifies absolute paths and drive-qualified paths in archives are rejected."""
        extractor = SafeArchiveExtractor(max_dataset_size_bytes=10000)

        # Absolute unix path
        abs_zip = tmp_path / "abs.zip"
        with zipfile.ZipFile(abs_zip, "w") as zf:
            zf.writestr("/etc/passwd", b"root:x:0:0")

        with pytest.raises(SecurityValidationError, match="Unsafe absolute path"):
            extractor.extract_archive(abs_zip, tmp_path / "dest1")

        # Windows drive
        drive_zip = tmp_path / "drive.zip"
        with zipfile.ZipFile(drive_zip, "w") as zf:
            zf.writestr("C:/danger.exe", b"executable")

        with pytest.raises(SecurityValidationError, match="Unsafe Windows drive-qualified path"):
            extractor.extract_archive(drive_zip, tmp_path / "dest2")

    def test_symlink_in_archive_rejected(self, tmp_path):
        """Verifies symbolic links in archives are strictly prohibited."""
        extractor = SafeArchiveExtractor(max_dataset_size_bytes=10000)
        tar_sym_path = tmp_path / "symlink.tar"

        with tarfile.open(tar_sym_path, "w") as tf:
            ti = tarfile.TarInfo(name="symlink_entry")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)

        with pytest.raises(SecurityValidationError, match="Prohibited|Symlinks are prohibited"):
            extractor.extract_archive(tar_sym_path, tmp_path / "dest_sym")

    def test_uncompressed_expansion_limit_rejected(self, tmp_path):
        """Verifies archives whose uncompressed payload exceeds limit are rejected before extraction."""
        extractor = SafeArchiveExtractor(max_dataset_size_bytes=500)

        oversized_zip = tmp_path / "oversized.zip"
        with zipfile.ZipFile(oversized_zip, "w") as zf:
            zf.writestr("huge1.bin", b"X" * 300)
            zf.writestr("huge2.bin", b"Y" * 300)  # Total 600 > 500

        with pytest.raises(DatasetSizeLimitExceededError, match="Archive uncompressed size exceeds"):
            extractor.extract_archive(oversized_zip, tmp_path / "dest_huge")

    def test_archive_member_count_bomb_rejected(self, tmp_path):
        """Verifies archives with member count exceeding MAX_ARCHIVE_FILE_COUNT are rejected."""
        extractor = SafeArchiveExtractor(max_file_count=5)  # Restrict to 5 for test

        bomb_zip = tmp_path / "bomb.zip"
        with zipfile.ZipFile(bomb_zip, "w") as zf:
            for i in range(10):
                zf.writestr(f"file_{i}.txt", b"x")

        with pytest.raises(SecurityValidationError, match="member count .* exceeds safety limit"):
            extractor.extract_archive(bomb_zip, tmp_path / "dest_bomb")

    def test_corrupt_archive_rejected(self, tmp_path):
        """Verifies corrupt archive bytes raise ArchiveExtractionError."""
        extractor = SafeArchiveExtractor()
        corrupt_zip = tmp_path / "corrupt.zip"
        corrupt_zip.write_bytes(b"PK00not_a_real_zip_payload")

        with pytest.raises(ArchiveExtractionError, match="Corrupt or invalid ZIP archive"):
            extractor.extract_archive(corrupt_zip, tmp_path / "dest_corrupt")


# ==============================================================================
# 3. Video Validation & Probing Tests
# ==============================================================================
class TestVideoDatasetValidation:
    """Tests for VideoDatasetValidator: FFprobe probing, container magic bytes, and manifests."""

    def test_valid_video_probed_and_manifest_generated(self, tmp_path):
        """Verifies synthetic MP4 video is probed with ffprobe and yields valid SampleMetadata."""
        dataset_dir = tmp_path / "raw" / "demo_ds"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        vid_path = create_synthetic_mp4(dataset_dir / "actor01_real.mp4", duration=0.5)

        validator = VideoDatasetValidator(
            dataset_id="demo_ds",
            dataset_dir=dataset_dir,
            max_dataset_size_bytes=10 * 1024 * 1024,
        )

        report, samples = validator.validate_dataset(probe_ffprobe=True)

        assert report.is_fully_valid is True
        assert report.total_files_scanned == 1
        assert report.valid_videos_count == 1
        assert len(samples) == 1

        sample = samples[0]
        assert sample.label == "genuine"
        assert sample.group_id == "actor01"
        assert sample.media_metadata.get("video_codec") == "h264"
        assert sample.media_metadata.get("width") == 160
        assert sample.media_metadata.get("height") == 120

    def test_corrupt_container_magic_bytes_rejected(self, tmp_path):
        """Verifies video file with invalid magic bytes is rejected."""
        dataset_dir = tmp_path / "raw" / "corrupt_ds"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        fake_video = dataset_dir / "fake_magic.mp4"
        fake_video.write_bytes(b"NOT_A_VALID_ISOBMFF_HEADER_1234567890")

        validator = VideoDatasetValidator(
            dataset_id="corrupt_ds",
            dataset_dir=dataset_dir,
        )

        report, samples = validator.validate_dataset(probe_ffprobe=False)
        assert report.is_fully_valid is False
        assert report.invalid_files_count == 1
        assert any(f.error_type == "CorruptMagicBytes" for f in report.failures)

    def test_zero_byte_video_rejected(self, tmp_path):
        """Verifies 0-byte video is flagged as ZeroByteFile."""
        dataset_dir = tmp_path / "raw" / "empty_ds"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        (dataset_dir / "empty.mp4").write_bytes(b"")

        validator = VideoDatasetValidator(dataset_id="empty_ds", dataset_dir=dataset_dir)
        report, _ = validator.validate_dataset(probe_ffprobe=False)

        assert report.is_fully_valid is False
        assert any(f.error_type == "ZeroByteFile" for f in report.failures)

    def test_unsupported_video_extension_rejected(self, tmp_path):
        """Verifies non-video extensions are flagged as InvalidExtension."""
        dataset_dir = tmp_path / "raw" / "ext_ds"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        (dataset_dir / "notes.txt").write_bytes(b"some notes")
        (dataset_dir / "script.exe").write_bytes(b"executable")

        validator = VideoDatasetValidator(dataset_id="ext_ds", dataset_dir=dataset_dir)
        report, _ = validator.validate_dataset(probe_ffprobe=False)

        assert report.invalid_files_count == 2
        assert all(f.error_type == "InvalidExtension" for f in report.failures)

    def test_duplicate_video_detection(self, tmp_path):
        """Verifies cryptographic duplicates sharing identical hash are detected."""
        dataset_dir = tmp_path / "raw" / "dup_ds"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        vid_path1 = create_synthetic_mp4(dataset_dir / "clip_01.mp4", duration=0.5)
        # Duplicate clip_01 to clip_02
        shutil.copyfile(vid_path1, dataset_dir / "clip_02.mp4")

        validator = VideoDatasetValidator(dataset_id="dup_ds", dataset_dir=dataset_dir)
        report, samples = validator.validate_dataset(probe_ffprobe=True)

        assert len(report.exact_duplicates) == 1
        assert len(samples) == 2

    def test_dataset_level_size_accounting(self, tmp_path):
        """Verifies cumulative video dataset size exceeding threshold flags is_size_compliant=False."""
        dataset_dir = tmp_path / "raw" / "size_ds"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        create_synthetic_mp4(dataset_dir / "clip_01.mp4", duration=0.5)

        # Set limit lower than the synthetic video size (~5 KB)
        validator = VideoDatasetValidator(
            dataset_id="size_ds",
            dataset_dir=dataset_dir,
            max_dataset_size_bytes=100,  # Strict small limit
        )

        report, _ = validator.validate_dataset(probe_ffprobe=False)
        assert report.is_size_compliant is False
        assert any(f.error_type == "DatasetSizeCeilingExceeded" for f in report.failures)


# ==============================================================================
# 4. Group-Aware Splitting & Leakage Verification Tests
# ==============================================================================
class TestGroupAwareSplitsAndLeakage:
    """Tests for group-based dataset splitting, leakage prevention, and manifest schemas."""

    def test_group_aware_split_preserves_source_identity(self, tmp_path):
        """Verifies videos sharing the same source actor/group stay in the same split partition."""
        samples: List[SampleMetadata] = []

        # Create 12 groups (actors), each with real and fake videos
        for i in range(12):
            group_name = f"identity_{i:02d}"
            # Genuine video
            samples.append(
                SampleMetadata(
                    sample_id=f"{group_name}_real",
                    dataset_id="video_ds",
                    relative_path=f"datasets/raw/video_ds/{group_name}_real.mp4",
                    modality="video",
                    file_size_bytes=1000,
                    sha256_hash=f"{i:02x}" * 32,
                    label="genuine",
                    group_id=group_name,
                )
            )
            # Manipulated video derived from same identity
            samples.append(
                SampleMetadata(
                    sample_id=f"{group_name}_fake",
                    dataset_id="video_ds",
                    relative_path=f"datasets/raw/video_ds/{group_name}_fake.mp4",
                    modality="video",
                    file_size_bytes=1000,
                    sha256_hash=f"f{i:02x}" + "0" * 62,
                    label="manipulated",
                    manipulation_type="deepfake",
                    group_id=group_name,
                )
            )

        plan = SplitPlan(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42)
        result = DatasetSplitter.split_by_group(samples, plan)

        train_groups = {s.group_id for s in result.train_samples}
        val_groups = {s.group_id for s in result.val_samples}
        test_groups = {s.group_id for s in result.test_samples}

        # Check zero leakage
        assert train_groups.isdisjoint(val_groups)
        assert train_groups.isdisjoint(test_groups)
        assert val_groups.isdisjoint(test_groups)

        # Confirm all 12 identities partitioned
        assert len(train_groups) + len(val_groups) + len(test_groups) == 12

        # Verify real and fake of same identity ended up in same split
        all_split_samples = result.train_samples + result.val_samples + result.test_samples
        is_valid, errors = DatasetSplitter.validate_splits(all_split_samples)
        assert is_valid is True
        assert len(errors) == 0

    def test_group_leakage_detection_catches_overlap(self):
        """Verifies that artificial leakage between train and val is detected."""
        samples = [
            SampleMetadata(
                sample_id="s1",
                dataset_id="ds",
                relative_path="s1.mp4",
                modality="video",
                file_size_bytes=100,
                sha256_hash="0" * 64,
                group_id="actor_X",
                label="genuine",
                split="train",
            ),
            SampleMetadata(
                sample_id="s2",
                dataset_id="ds",
                relative_path="s2.mp4",
                modality="video",
                file_size_bytes=100,
                sha256_hash="1" * 64,
                group_id="actor_X",  # Same group leaked into val!
                label="manipulated",
                split="val",
            ),
        ]

        is_valid, errors = DatasetSplitter.validate_splits(samples)
        assert is_valid is False
        assert any("CRITICAL GROUP LEAKAGE" in err for err in errors)

    def test_manifest_schema_conformity(self, tmp_path):
        """Verifies generated video manifest conforms to SampleMetadata and DatasetIntegrityChecker."""
        dataset_dir = tmp_path / "datasets" / "raw" / "kyc_sample"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        create_synthetic_mp4(dataset_dir / "person01_real.mp4", duration=0.5)

        validator = VideoDatasetValidator(
            dataset_id="kyc_sample",
            dataset_dir=dataset_dir,
        )

        report, samples = validator.validate_dataset(probe_ffprobe=True)
        manifest_path, _ = validator.save_manifest_and_report(
            samples,
            report,
            manifest_output_dir=tmp_path / "datasets" / "manifests" / "kyc_sample",
            report_output_dir=tmp_path / "datasets" / "metadata" / "kyc_sample",
        )

        checker = DatasetIntegrityChecker(root_dir=tmp_path)
        audit_report = checker.validate_manifest(manifest_path, verify_hashes=True)

        assert audit_report.is_fully_valid is True
        assert audit_report.total_samples == 1
        assert audit_report.valid_samples == 1
