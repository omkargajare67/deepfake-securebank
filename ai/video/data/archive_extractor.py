"""Safe archive inspection and extraction engine for DeepFake SecureBank.

Provides robust defenses against:
- Zip Slip and path traversal vulnerabilities (relative '..' escapes).
- Absolute paths and Windows drive-qualified paths.
- Symbolic link and hard link directory escapes.
- Zip bombs and excessive member counts.
- Uncompressed expansion exceeding the strict 10 GiB dataset ceiling.
- Accidental overwrite of project or repository files.
"""

from __future__ import annotations

import logging
import os
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

from ai.video.data.constants import (
    ALLOWED_ARCHIVE_EXTENSIONS,
    MAX_ARCHIVE_FILE_COUNT,
    MAX_DATASET_SIZE_BYTES,
)
from ai.video.data.exceptions import (
    ArchiveExtractionError,
    DatasetSizeLimitExceededError,
    SecurityValidationError,
)

logger = logging.getLogger("securebank.dataset.archive")


@dataclass
class ArchiveMemberInfo:
    """Normalized metadata for an archive entry."""
    name: str
    is_dir: bool
    uncompressed_size_bytes: int
    is_symlink: bool = False


@dataclass
class ArchiveInspectionReport:
    """Pre-extraction security and size inspection report."""
    archive_path: str
    format: str
    total_members: int = 0
    total_uncompressed_bytes: int = 0
    members: List[ArchiveMemberInfo] = field(default_factory=list)
    security_violations: List[str] = field(default_factory=list)

    @property
    def is_safe(self) -> bool:
        return len(self.security_violations) == 0


@dataclass
class ExtractionResult:
    """Result of safe archive extraction."""
    archive_path: str
    destination_dir: str
    extracted_files: List[str] = field(default_factory=list)
    total_extracted_bytes: int = 0
    total_files_count: int = 0


class SafeArchiveExtractor:
    """Inspects and safely extracts archive files into sandboxed dataset directories."""

    def __init__(
        self,
        max_dataset_size_bytes: int = MAX_DATASET_SIZE_BYTES,
        max_file_count: int = MAX_ARCHIVE_FILE_COUNT,
    ):
        self.max_dataset_size_bytes = max_dataset_size_bytes
        self.max_file_count = max_file_count

    def inspect_archive(
        self,
        archive_path: str | Path,
        current_dataset_bytes: int = 0,
    ) -> ArchiveInspectionReport:
        """Inspects archive contents and checks all safety invariants prior to extraction."""
        path = Path(archive_path).resolve()
        if not path.is_file():
            raise ArchiveExtractionError(f"Archive file not found: {path}")

        ext = "".join(path.suffixes).lower()
        if not any(ext.endswith(allowed) for allowed in ALLOWED_ARCHIVE_EXTENSIONS):
            raise ArchiveExtractionError(
                f"Unsupported archive extension '{ext}'. Allowed extensions: {sorted(ALLOWED_ARCHIVE_EXTENSIONS)}"
            )

        report = ArchiveInspectionReport(
            archive_path=str(path),
            format="zip" if path.suffix.lower() == ".zip" else "tar",
        )

        if report.format == "zip":
            self._inspect_zip(path, report, current_dataset_bytes)
        else:
            self._inspect_tar(path, report, current_dataset_bytes)

        return report

    def _inspect_zip(
        self,
        path: Path,
        report: ArchiveInspectionReport,
        current_dataset_bytes: int,
    ) -> None:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                infolist = zf.infolist()
                report.total_members = len(infolist)

                if report.total_members > self.max_file_count:
                    report.security_violations.append(
                        f"Archive member count ({report.total_members}) exceeds safety limit ({self.max_file_count}). Potential zip bomb."
                    )

                cumulative_uncompressed = current_dataset_bytes
                for info in infolist:
                    # Check for symlink attribute in ZIP
                    # High bits in external_attr (UNIX mode): 0o120000 indicates symlink
                    is_symlink = (info.external_attr >> 16) & 0o120000 == 0o120000

                    member = ArchiveMemberInfo(
                        name=info.filename,
                        is_dir=info.is_dir(),
                        uncompressed_size_bytes=info.file_size,
                        is_symlink=is_symlink,
                    )
                    report.members.append(member)

                    # Validate member path security
                    violation = self._validate_member_name(info.filename, is_symlink)
                    if violation:
                        report.security_violations.append(violation)

                    if not info.is_dir():
                        cumulative_uncompressed += info.file_size
                        if cumulative_uncompressed > self.max_dataset_size_bytes:
                            report.security_violations.append(
                                f"Archive uncompressed size exceeds 10 GiB limit: cumulative {cumulative_uncompressed} bytes "
                                f"> maximum allowed {self.max_dataset_size_bytes} bytes."
                            )
                            # Once ceiling exceeded, stop further checking to fail early
                            break

                report.total_uncompressed_bytes = sum(m.uncompressed_size_bytes for m in report.members if not m.is_dir)
        except zipfile.BadZipFile as exc:
            raise ArchiveExtractionError(f"Corrupt or invalid ZIP archive: {exc}") from exc
        except Exception as exc:
            if not isinstance(exc, (ArchiveExtractionError, SecurityValidationError, DatasetSizeLimitExceededError)):
                raise ArchiveExtractionError(f"Failed to inspect ZIP archive: {exc}") from exc
            raise

    def _inspect_tar(
        self,
        path: Path,
        report: ArchiveInspectionReport,
        current_dataset_bytes: int,
    ) -> None:
        try:
            with tarfile.open(path, "r:*") as tf:
                members = tf.getmembers()
                report.total_members = len(members)

                if report.total_members > self.max_file_count:
                    report.security_violations.append(
                        f"Archive member count ({report.total_members}) exceeds safety limit ({self.max_file_count}). Potential archive bomb."
                    )

                cumulative_uncompressed = current_dataset_bytes
                for ti in members:
                    is_symlink = ti.issym() or ti.islnk()
                    member = ArchiveMemberInfo(
                        name=ti.name,
                        is_dir=ti.isdir(),
                        uncompressed_size_bytes=ti.size,
                        is_symlink=is_symlink,
                    )
                    report.members.append(member)

                    violation = self._validate_member_name(ti.name, is_symlink)
                    if violation:
                        report.security_violations.append(violation)

                    if not ti.isdir():
                        cumulative_uncompressed += ti.size
                        if cumulative_uncompressed > self.max_dataset_size_bytes:
                            report.security_violations.append(
                                f"Archive uncompressed size exceeds 10 GiB limit: cumulative {cumulative_uncompressed} bytes "
                                f"> maximum allowed {self.max_dataset_size_bytes} bytes."
                            )
                            break

                report.total_uncompressed_bytes = sum(m.uncompressed_size_bytes for m in report.members if not m.is_dir)
        except tarfile.TarError as exc:
            raise ArchiveExtractionError(f"Corrupt or invalid TAR archive: {exc}") from exc
        except Exception as exc:
            if not isinstance(exc, (ArchiveExtractionError, SecurityValidationError, DatasetSizeLimitExceededError)):
                raise ArchiveExtractionError(f"Failed to inspect TAR archive: {exc}") from exc
            raise

    def _validate_member_name(self, name: str, is_symlink: bool) -> Optional[str]:
        """Validates path safety of an archive entry name."""
        if is_symlink:
            return f"Unsafe symbolic or hard link entry detected: '{name}'. Symlinks are prohibited."

        # Disallow empty entry
        clean_name = name.strip()
        if not clean_name:
            return "Archive contains entry with empty name."

        # Disallow absolute paths
        if clean_name.startswith("/") or clean_name.startswith("\\"):
            return f"Unsafe absolute path in archive: '{name}'"

        # Disallow Windows drive prefixes (e.g. C:, D:)
        if len(clean_name) >= 2 and clean_name[1] == ":" and clean_name[0].isalpha():
            return f"Unsafe Windows drive-qualified path in archive: '{name}'"

        # Disallow path traversal sequences
        normalized_parts = Path(clean_name).parts
        if ".." in normalized_parts:
            return f"Zip Slip / Path traversal attempt detected in archive: '{name}'"

        return None

    def extract_archive(
        self,
        archive_path: str | Path,
        destination_dir: str | Path,
        current_dataset_bytes: int = 0,
        allow_overwrite: bool = False,
    ) -> ExtractionResult:
        """Safely extracts archive contents into target directory after thorough validation."""
        archive_file = Path(archive_path).resolve()
        dest_path = Path(destination_dir).resolve()

        # Reject extracting to root directory or system root
        if dest_path == Path(dest_path.root) or dest_path == Path(dest_path.anchor):
            raise SecurityValidationError("Extracting directly into filesystem root is strictly forbidden.")

        # Ensure destination directory exists
        dest_path.mkdir(parents=True, exist_ok=True)

        # 1. Inspect archive metadata before extracting any files
        report = self.inspect_archive(archive_file, current_dataset_bytes=current_dataset_bytes)
        if not report.is_safe:
            violation_summary = "; ".join(report.security_violations)
            if "exceeds 10 GiB" in violation_summary or "uncompressed size exceeds" in violation_summary:
                raise DatasetSizeLimitExceededError(
                    f"Archive rejected: {violation_summary}"
                )
            raise SecurityValidationError(f"Archive security validation failed: {violation_summary}")

        # Check total extracted size doesn't violate 10 GiB limit
        if current_dataset_bytes + report.total_uncompressed_bytes > self.max_dataset_size_bytes:
            raise DatasetSizeLimitExceededError(
                f"Extracting archive would exceed the 10 GiB limit. "
                f"Current: {current_dataset_bytes} bytes, Archive: {report.total_uncompressed_bytes} bytes, "
                f"Limit: {self.max_dataset_size_bytes} bytes."
            )

        result = ExtractionResult(
            archive_path=str(archive_file),
            destination_dir=str(dest_path),
        )

        extracted_bytes_counter = 0

        # Perform sandboxed extraction
        if report.format == "zip":
            extracted_bytes_counter = self._extract_zip(
                archive_file, dest_path, result, allow_overwrite
            )
        else:
            extracted_bytes_counter = self._extract_tar(
                archive_file, dest_path, result, allow_overwrite
            )

        result.total_extracted_bytes = extracted_bytes_counter
        result.total_files_count = len(result.extracted_files)

        # Post-extraction verification: verify total size on disk
        actual_dest_size = self._calculate_directory_size(dest_path)
        if actual_dest_size > self.max_dataset_size_bytes:
            raise DatasetSizeLimitExceededError(
                f"Post-extraction verification failed: destination directory size ({actual_dest_size} bytes) "
                f"exceeds strict limit of {self.max_dataset_size_bytes} bytes."
            )

        logger.info(
            "Safely extracted %d files (%d bytes) from %s into %s",
            result.total_files_count,
            result.total_extracted_bytes,
            archive_file.name,
            dest_path,
        )
        return result

    def _extract_zip(
        self,
        archive_file: Path,
        dest_path: Path,
        result: ExtractionResult,
        allow_overwrite: bool,
    ) -> int:
        total_bytes = 0
        with zipfile.ZipFile(archive_file, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    target_dir = (dest_path / info.filename).resolve()
                    if not target_dir.is_relative_to(dest_path):
                        raise SecurityValidationError(f"Path escape attempt during zip directory creation: {info.filename}")
                    target_dir.mkdir(parents=True, exist_ok=True)
                    continue

                target_file = (dest_path / info.filename).resolve()
                if not target_file.is_relative_to(dest_path):
                    raise SecurityValidationError(f"Path escape attempt during zip extraction: {info.filename}")

                if target_file.exists() and not allow_overwrite:
                    raise ArchiveExtractionError(
                        f"Refusing to overwrite existing file '{target_file}' without authorization."
                    )

                target_file.parent.mkdir(parents=True, exist_ok=True)

                # Stream extraction chunk by chunk
                with zf.open(info, "r") as source_fp, open(target_file, "wb") as dest_fp:
                    while chunk := source_fp.read(65536):
                        dest_fp.write(chunk)
                        total_bytes += len(chunk)

                result.extracted_files.append(str(target_file.relative_to(dest_path)).replace("\\", "/"))
        return total_bytes

    def _extract_tar(
        self,
        archive_file: Path,
        dest_path: Path,
        result: ExtractionResult,
        allow_overwrite: bool,
    ) -> int:
        total_bytes = 0
        with tarfile.open(archive_file, "r:*") as tf:
            for ti in tf.getmembers():
                if ti.isdir():
                    target_dir = (dest_path / ti.name).resolve()
                    if not target_dir.is_relative_to(dest_path):
                        raise SecurityValidationError(f"Path escape attempt during tar directory creation: {ti.name}")
                    target_dir.mkdir(parents=True, exist_ok=True)
                    continue

                if ti.issym() or ti.islnk():
                    raise SecurityValidationError(f"Prohibited link entry in tar archive: {ti.name}")

                target_file = (dest_path / ti.name).resolve()
                if not target_file.is_relative_to(dest_path):
                    raise SecurityValidationError(f"Path escape attempt during tar extraction: {ti.name}")

                if target_file.exists() and not allow_overwrite:
                    raise ArchiveExtractionError(
                        f"Refusing to overwrite existing file '{target_file}' without authorization."
                    )

                target_file.parent.mkdir(parents=True, exist_ok=True)

                source_fp = tf.extractfile(ti)
                if source_fp is None:
                    continue

                with source_fp, open(target_file, "wb") as dest_fp:
                    while chunk := source_fp.read(65536):
                        dest_fp.write(chunk)
                        total_bytes += len(chunk)

                result.extracted_files.append(str(target_file.relative_to(dest_path)).replace("\\", "/"))
        return total_bytes

    @staticmethod
    def _calculate_directory_size(directory: Path) -> int:
        """Calculates total size of all files in directory without recursion memory spikes."""
        total = 0
        for root, _, files in os.walk(directory):
            for f in files:
                fp = Path(root) / f
                if fp.is_file():
                    total += fp.stat().st_size
        return total
