"""Safe, bounded dataset acquisition engine for DeepFake SecureBank.

Enforces:
- Strict 10 GiB (10,737,418,240 bytes) per-dataset ceiling across all acquisition stages.
- Pre-download expected size validation.
- HTTP header inspection (Content-Length vs remaining quota).
- Chunk-by-chunk streaming byte counting with immediate abort on limit violation.
- Cumulative byte accounting across multi-file datasets.
- Resumed download tracking including existing .part bytes.
- On-the-fly streaming SHA-256 calculation.
- Quarantine staging (.part files) with atomic promotion on verified integrity.
- Bounded retries with exponential backoff on transient network failures.
- HTTPS enforcement and SSRF / redirect protection.
- Idempotent skip for already verified files.
- Manifest generation with relative paths and cryptographic hashes.
"""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import json
import logging
import os
import shutil
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from ai.video.data.archive_extractor import SafeArchiveExtractor
from ai.video.data.constants import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    MAX_DATASET_SIZE_BYTES,
)
from ai.video.data.exceptions import (
    DatasetAcquisitionError,
    DatasetSizeLimitExceededError,
    DownloadIntegrityError,
    SecurityValidationError,
)

logger = logging.getLogger("securebank.dataset.acquisition")


@dataclass
class DownloadResource:
    """Specification of a single resource to be downloaded."""
    url: str
    relative_dest_path: str
    expected_sha256: Optional[str] = None
    expected_size_bytes: Optional[int] = None
    extract_if_archive: bool = False


@dataclass
class DownloadedFileRecord:
    """Metadata record of a completed file download."""
    url: str
    relative_path: str
    file_size_bytes: int
    sha256_hash: str
    download_timestamp_utc: str
    was_resumed: bool = False
    was_already_present: bool = False


@dataclass
class AcquisitionManifest:
    """Acquisition session manifest recording provenance and integrity."""
    dataset_id: str
    source_url_or_manifest: str
    acquisition_timestamp_utc: str
    total_downloaded_bytes: int = 0
    total_files: int = 0
    files: List[DownloadedFileRecord] = field(default_factory=list)
    extracted_files: List[str] = field(default_factory=list)
    status: str = "completed"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DatasetAcquisitionManager:
    """Orchestrates safe, size-bounded, integrity-verified dataset acquisitions."""

    def __init__(
        self,
        dataset_id: str,
        target_dir: str | Path,
        temp_dir: Optional[str | Path] = None,
        max_dataset_size_bytes: int = MAX_DATASET_SIZE_BYTES,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        timeout_seconds: float = DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        allow_insecure_http_for_testing: bool = False,
    ):
        clean_id = dataset_id.strip()
        if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
            raise SecurityValidationError(f"Invalid dataset_id '{dataset_id}'. Must be a simple alphanumeric name.")

        self.dataset_id = clean_id
        self.target_dir = Path(target_dir).resolve()
        self.temp_dir = (
            Path(temp_dir).resolve()
            if temp_dir
            else (self.target_dir.parent / "temp" / "downloads" / clean_id).resolve()
        )
        self.max_dataset_size_bytes = max_dataset_size_bytes
        self.chunk_size = chunk_size
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.allow_insecure_http = allow_insecure_http_for_testing

        # Cumulative byte counter across all downloads in this session
        self.cumulative_bytes: int = 0

        # Archive extractor
        self.extractor = SafeArchiveExtractor(max_dataset_size_bytes=self.max_dataset_size_bytes)

    def validate_url_security(self, url: str) -> None:
        """Validates that URL is secure, properly formatted, and not targeting internal SSRF endpoints."""
        parsed = urllib.parse.urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise SecurityValidationError(f"Invalid URL structure: '{url}'")

        scheme = parsed.scheme.lower()
        if scheme == "http":
            if not self.allow_insecure_http:
                raise SecurityValidationError(
                    f"Insecure HTTP URL rejected: '{url}'. HTTPS is strictly required for dataset downloads."
                )
        elif scheme != "https":
            raise SecurityValidationError(f"Unsupported URL scheme '{scheme}' in '{url}'. Only HTTPS is permitted.")

        # Disallow loopback / private IP addresses unless explicitly configured for testing
        hostname = parsed.hostname or ""
        try:
            ip = ipaddress.ip_address(hostname)
            if not self.allow_insecure_http:
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                    raise SecurityValidationError(f"Access to private/internal network IP '{hostname}' is prohibited.")
        except ValueError:
            # Hostname is a domain name, not a raw IP
            if not self.allow_insecure_http and hostname.lower() in ("localhost", "127.0.0.1", "0.0.0.0"):
                raise SecurityValidationError(f"Access to internal host '{hostname}' is prohibited.")

    def validate_relative_dest_path(self, rel_path: str) -> Path:
        """Validates relative path to prevent directory traversal outside target_dir."""
        clean = rel_path.strip().replace("\\", "/")
        if not clean or clean.startswith("/"):
            raise SecurityValidationError(f"Invalid relative destination path: '{rel_path}'")

        if len(clean) >= 2 and clean[1] == ":" and clean[0].isalpha():
            raise SecurityValidationError(f"Windows drive letters are forbidden in relative destination path: '{rel_path}'")

        parts = Path(clean).parts
        if ".." in parts:
            raise SecurityValidationError(f"Path traversal ('..') is prohibited in destination path: '{rel_path}'")

        final_path = (self.target_dir / clean).resolve()
        if not final_path.is_relative_to(self.target_dir):
            raise SecurityValidationError(f"Path escape attempt detected for destination: '{rel_path}'")

        return final_path

    def acquire_resource(
        self,
        resource: DownloadResource,
        custom_client: Optional[httpx.Client] = None,
    ) -> DownloadedFileRecord:
        """Acquires a single resource with multi-stage size limit enforcement and integrity checks."""
        # Stage 1: URL security check
        self.validate_url_security(resource.url)

        # Stage 2: Destination path validation
        dest_path = self.validate_relative_dest_path(resource.relative_dest_path)

        # Stage 1 (Size): Pre-download expected size check
        if resource.expected_size_bytes is not None:
            if self.cumulative_bytes + resource.expected_size_bytes > self.max_dataset_size_bytes:
                raise DatasetSizeLimitExceededError(
                    f"Download rejected before initiation: expected file size ({resource.expected_size_bytes} bytes) "
                    f"with current cumulative ({self.cumulative_bytes} bytes) exceeds strict 10 GiB ceiling "
                    f"({self.max_dataset_size_bytes} bytes)."
                )

        # Check if file is already downloaded, verified, and complete
        if dest_path.is_file():
            actual_size = dest_path.stat().st_size
            if resource.expected_size_bytes is None or actual_size == resource.expected_size_bytes:
                if resource.expected_sha256 is not None:
                    existing_hash = self._compute_file_sha256(dest_path)
                    if existing_hash.lower() == resource.expected_sha256.lower():
                        logger.info("File already acquired and verified: %s", dest_path.name)
                        self.cumulative_bytes += actual_size
                        return DownloadedFileRecord(
                            url=resource.url,
                            relative_path=str(dest_path.relative_to(self.target_dir)).replace("\\", "/"),
                            file_size_bytes=actual_size,
                            sha256_hash=existing_hash,
                            download_timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            was_already_present=True,
                        )

        # Ensure directories exist
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        part_filename = f"{dest_path.name}.part"
        part_path = self.temp_dir / part_filename

        # Execute streaming download with bounded retries
        record = self._execute_streaming_download(
            resource=resource,
            dest_path=dest_path,
            part_path=part_path,
            custom_client=custom_client,
        )

        return record

    def _execute_streaming_download(
        self,
        resource: DownloadResource,
        dest_path: Path,
        part_path: Path,
        custom_client: Optional[httpx.Client],
    ) -> DownloadedFileRecord:
        """Executes streaming download with retry loop and chunked byte accounting."""
        last_exception: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                client_ctx = (
                    custom_client
                    if custom_client is not None
                    else httpx.Client(timeout=self.timeout_seconds, follow_redirects=True)
                )

                # If we're managing the client lifecycle, use context manager
                if custom_client is not None:
                    return self._attempt_download(client_ctx, resource, dest_path, part_path)
                else:
                    with client_ctx as client:
                        return self._attempt_download(client, resource, dest_path, part_path)

            except (DatasetSizeLimitExceededError, SecurityValidationError, DownloadIntegrityError) as non_retryable:
                # Security and size invariant violations fail closed immediately
                self._cleanup_file(part_path)
                raise non_retryable

            except (httpx.HTTPStatusError, httpx.RequestError, OSError) as retryable:
                last_exception = retryable
                logger.warning(
                    "Download attempt %d/%d for %s failed: %s",
                    attempt,
                    self.max_retries,
                    resource.url,
                    str(retryable),
                )
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
                else:
                    self._cleanup_file(part_path)
                    raise DatasetAcquisitionError(
                        f"Failed to download '{resource.url}' after {self.max_retries} attempts: {last_exception}"
                    ) from last_exception

        self._cleanup_file(part_path)
        raise DatasetAcquisitionError(f"Download failed for '{resource.url}'")

    def _attempt_download(
        self,
        client: httpx.Client,
        resource: DownloadResource,
        dest_path: Path,
        part_path: Path,
    ) -> DownloadedFileRecord:
        """Individual download attempt with resumption support and streaming limit enforcement."""
        headers: Dict[str, str] = {}
        resume_offset = 0

        # Stage 5: Resumed downloads - inspect existing .part bytes
        if part_path.is_file():
            resume_offset = part_path.stat().st_size
            if resume_offset > 0:
                if self.cumulative_bytes + resume_offset > self.max_dataset_size_bytes:
                    self._cleanup_file(part_path)
                    raise DatasetSizeLimitExceededError(
                        f"Existing partial file ({resume_offset} bytes) with cumulative ({self.cumulative_bytes} bytes) "
                        f"exceeds 10 GiB ceiling."
                    )
                headers["Range"] = f"bytes={resume_offset}-"

        # Stage 2: HTTP pre-flight validation
        with client.stream("GET", resource.url, headers=headers) as response:
            # Validate redirect URL if redirected
            if response.history:
                final_url = str(response.url)
                self.validate_url_security(final_url)

            # Validate HTTP status code
            if response.status_code not in (200, 206):
                response.raise_for_status()

            is_resumed = (response.status_code == 206)
            if not is_resumed and resume_offset > 0:
                # Server ignored Range header and is sending from start; reset offset and part file
                resume_offset = 0
                part_path.unlink(missing_ok=True)

            # Validate Content-Length if provided
            content_length_header = response.headers.get("content-length")
            if content_length_header:
                try:
                    expected_content_length = int(content_length_header)
                    total_file_expected = resume_offset + expected_content_length
                    if self.cumulative_bytes + total_file_expected > self.max_dataset_size_bytes:
                        raise DatasetSizeLimitExceededError(
                            f"HTTP Content-Length ({total_file_expected} bytes) exceeds remaining dataset quota. "
                            f"Cumulative limit: {self.max_dataset_size_bytes} bytes."
                        )
                except ValueError:
                    pass  # Non-integer header, enforce during streaming

            # Stage 3: Streaming download with chunk-by-chunk byte accounting
            mode = "ab" if is_resumed else "wb"
            hasher = hashlib.sha256()

            # If resuming, update hasher with already downloaded bytes
            if is_resumed and resume_offset > 0:
                with open(part_path, "rb") as existing_fp:
                    while chunk := existing_fp.read(self.chunk_size):
                        hasher.update(chunk)

            file_downloaded_bytes = resume_offset
            with open(part_path, mode) as out_fp:
                for chunk in response.iter_bytes(chunk_size=self.chunk_size):
                    if not chunk:
                        continue

                    chunk_len = len(chunk)
                    # Absolute size limit check during streaming
                    if self.cumulative_bytes + file_downloaded_bytes + chunk_len > self.max_dataset_size_bytes:
                        out_fp.close()
                        self._cleanup_file(part_path)
                        raise DatasetSizeLimitExceededError(
                            f"Dataset size limit (10 GiB) exceeded during streaming download of '{resource.url}'. "
                            f"Aborting immediately and discarding temporary payload."
                        )

                    out_fp.write(chunk)
                    hasher.update(chunk)
                    file_downloaded_bytes += chunk_len

            # Check expected size if specified
            if resource.expected_size_bytes is not None:
                if file_downloaded_bytes != resource.expected_size_bytes:
                    self._cleanup_file(part_path)
                    raise DownloadIntegrityError(
                        f"Downloaded size mismatch for '{resource.url}': "
                        f"expected {resource.expected_size_bytes} bytes, received {file_downloaded_bytes} bytes."
                    )

            # Check expected SHA-256
            final_hash = hasher.hexdigest().lower()
            if resource.expected_sha256 is not None:
                if final_hash != resource.expected_sha256.lower():
                    self._cleanup_file(part_path)
                    raise DownloadIntegrityError(
                        f"SHA-256 integrity mismatch for '{resource.url}': "
                        f"expected {resource.expected_sha256.lower()}, got {final_hash}."
                    )

            # Atomic promotion: move verified .part file to permanent destination
            shutil.move(str(part_path), str(dest_path))

            # Stage 4: Add to cumulative dataset byte counter
            self.cumulative_bytes += file_downloaded_bytes

            logger.info(
                "Successfully acquired '%s' (%d bytes, SHA256: %s...)",
                dest_path.name,
                file_downloaded_bytes,
                final_hash[:12],
            )

            return DownloadedFileRecord(
                url=resource.url,
                relative_path=str(dest_path.relative_to(self.target_dir)).replace("\\", "/"),
                file_size_bytes=file_downloaded_bytes,
                sha256_hash=final_hash,
                download_timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                was_resumed=is_resumed,
                was_already_present=False,
            )

    def acquire_dataset(
        self,
        resources: List[DownloadResource],
        custom_client: Optional[httpx.Client] = None,
    ) -> AcquisitionManifest:
        """Acquires a batch of resources constituting an entire dataset, with cumulative limit enforcement."""
        manifest = AcquisitionManifest(
            dataset_id=self.dataset_id,
            source_url_or_manifest="batch_resources",
            acquisition_timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )

        # Stage 1: Pre-check total expected size of all resources if available
        total_expected = sum(r.expected_size_bytes for r in resources if r.expected_size_bytes is not None)
        if total_expected > self.max_dataset_size_bytes:
            raise DatasetSizeLimitExceededError(
                f"Batch acquisition rejected: cumulative expected size ({total_expected} bytes) "
                f"exceeds the 10 GiB ceiling ({self.max_dataset_size_bytes} bytes)."
            )

        for resource in resources:
            record = self.acquire_resource(resource, custom_client=custom_client)
            manifest.files.append(record)
            manifest.total_downloaded_bytes += record.file_size_bytes
            manifest.total_files += 1

            # If resource is an archive and extraction requested
            if resource.extract_if_archive:
                archive_file = self.target_dir / record.relative_path
                extract_res = self.extractor.extract_archive(
                    archive_path=archive_file,
                    destination_dir=self.target_dir,
                    current_dataset_bytes=self.cumulative_bytes,
                )
                manifest.extracted_files.extend(extract_res.extracted_files)
                # Increment cumulative tracking with uncompressed bytes
                self.cumulative_bytes += extract_res.total_extracted_bytes

        # Save acquisition manifest under datasets/metadata/<dataset_id>/acquisition_manifest.json
        manifest_dir = (self.target_dir.parent.parent / "metadata" / self.dataset_id).resolve()
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "acquisition_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest.to_dict(), f, indent=2)

        logger.info("Saved acquisition manifest to %s", manifest_path)
        return manifest

    @staticmethod
    def _compute_file_sha256(file_path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
        """Streaming computation of file SHA-256."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def _cleanup_file(path: Path) -> None:
        """Safely removes temporary or quarantine file."""
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass

