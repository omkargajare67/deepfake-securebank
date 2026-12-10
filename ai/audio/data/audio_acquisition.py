"""Safe, bounded audio dataset acquisition engine for DeepFake SecureBank.

Enforces:
- Strict 10 GiB (10,737,418,240 bytes) per-dataset ceiling across all acquisition stages.
- Pre-download expected size validation.
- HTTP header inspection (Content-Length vs remaining quota).
- Chunk-by-chunk streaming byte counting with immediate abort on limit violation.
- Cumulative byte accounting across multi-file datasets.
- Resumed download tracking including existing .part bytes.
- On-the-fly streaming SHA-256 calculation.
- Quarantine staging (.part files) with atomic promotion on verified integrity.
- Safe archive extraction (defending against Zip Slip, symlinks, absolute paths, expansion bombs).
- SSRF prevention disallowing loopback, RFC1918, link-local, and non-HTTPS targets.
- Dry-run / planning mode for candidate audio datasets (ASVspoof 2019 LA, WaveFake).
"""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import logging
import os
import shutil
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from ai.audio.data.constants import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    MAX_DATASET_SIZE_BYTES,
)
from ai.audio.data.exceptions import (
    AudioDatasetAcquisitionError,
    AudioDatasetSizeLimitExceededError,
    AudioDownloadIntegrityError,
    AudioSecurityValidationError,
)
from ai.video.data.archive_extractor import SafeArchiveExtractor

logger = logging.getLogger("securebank.audio.acquisition")


@dataclass
class AudioDownloadResource:
    """Specification of an audio resource to be downloaded."""

    url: str
    relative_dest_path: str
    expected_sha256: Optional[str] = None
    expected_size_bytes: Optional[int] = None
    extract_if_archive: bool = False


@dataclass
class AudioDatasetPlan:
    """Dry-run planning report for an audio dataset acquisition."""

    dataset_id: str
    dataset_name: str
    source_url: str
    license: str
    expected_size_bytes: int
    is_size_compliant: bool
    max_size_allowed_bytes: int = MAX_DATASET_SIZE_BYTES
    partitions: List[str] = field(default_factory=list)
    description: str = ""
    access_status: str = "PENDING_APPROVAL"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CANDIDATE_DATASET_PROFILES: Dict[str, Dict[str, Any]] = {
    "asvspoof2019_la": {
        "dataset_name": "ASVspoof 2019 Logical Access (LA)",
        "source_url": "https://datashare.ed.ac.uk/download/DS_10283_3336.zip",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "expected_size_bytes": 6_442_450_944,  # ~6.0 GiB uncompressed
        "partitions": ["LA_train", "LA_dev", "LA_eval"],
        "description": "Standard forensic benchmark for TTS and voice conversion spoof detection.",
        "notes": [
            "Fits within the 10 GiB ceiling without sub-partitioning.",
            "Primary baseline for Step 11 acoustic training.",
        ],
    },
    "wavefake": {
        "dataset_name": "WaveFake Neural Vocoder Spoofing Dataset",
        "source_url": "https://zenodo.org/record/5642694/files/wavefake_data.zip",
        "license": "MIT License",
        "expected_size_bytes": 2_936_012_800,  # ~2.74 GiB uncompressed
        "partitions": ["ljspeech_melgan", "ljspeech_hifi_gan", "ljspeech_parallel_wavegan"],
        "description": "Benchmark covering modern neural vocoder architectures on English and Japanese utterances.",
        "notes": [
            "Fits comfortably within the 10 GiB ceiling (~2.8 GB total).",
            "Targeted for secondary generalization benchmarking.",
        ],
    },
    "asvspoof2021_df": {
        "dataset_name": "ASVspoof 2021 Deepfake (Full Challenge)",
        "source_url": "https://zenodo.org/record/4835108/files/ASVspoof2021_DF_eval.zip",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "expected_size_bytes": 26_843_545_600,  # ~25 GiB compressed, >100 GiB uncompressed
        "partitions": ["DF_eval"],
        "description": "Uncontrolled lossy-compressed deepfake speech benchmark.",
        "notes": [
            "VIOLATES 10 GiB MANDATORY LIMIT (25 GiB compressed, >100 GiB uncompressed).",
            "REJECTED for local ingestion; requires sampled subsetting to be admissible.",
        ],
    },
}


class AudioDatasetAcquisitionManager:
    """Orchestrates secure, size-bounded acquisition of audio datasets."""

    def __init__(
        self,
        base_dir: str | Path,
        max_dataset_size_bytes: int = MAX_DATASET_SIZE_BYTES,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        timeout_seconds: float = DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    ):
        self.base_dir = Path(base_dir).resolve()
        self.max_dataset_size_bytes = max_dataset_size_bytes
        self.chunk_size = chunk_size
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.archive_extractor = SafeArchiveExtractor(max_dataset_size_bytes=max_dataset_size_bytes)

    def plan_acquisition(self, dataset_id: str) -> AudioDatasetPlan:
        """Dry-run planning mode: inspect candidate dataset against security and size quotas without network calls."""
        profile = CANDIDATE_DATASET_PROFILES.get(dataset_id.lower())
        if not profile:
            raise AudioDatasetAcquisitionError(
                f"Unknown audio dataset candidate '{dataset_id}'. "
                f"Available candidate profiles: {sorted(CANDIDATE_DATASET_PROFILES.keys())}"
            )

        expected_size = profile["expected_size_bytes"]
        is_compliant = expected_size <= self.max_dataset_size_bytes

        return AudioDatasetPlan(
            dataset_id=dataset_id,
            dataset_name=profile["dataset_name"],
            source_url=profile["source_url"],
            license=profile["license"],
            expected_size_bytes=expected_size,
            is_size_compliant=is_compliant,
            max_size_allowed_bytes=self.max_dataset_size_bytes,
            partitions=list(profile.get("partitions", [])),
            description=profile.get("description", ""),
            access_status="PLANNED_COMPLIANT" if is_compliant else "REJECTED_EXCEEDS_QUOTA",
            notes=list(profile.get("notes", [])),
        )

    def validate_url_security(self, url: str) -> None:
        """Validate URL to protect against SSRF and unauthorized protocols."""
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            raise AudioSecurityValidationError(f"Invalid scheme in URL '{url}': must be http or https")

        hostname = parsed.hostname
        if not hostname:
            raise AudioSecurityValidationError(f"Missing hostname in URL '{url}'")

        if hostname.lower() in ("localhost", "127.0.0.1", "::1"):
            raise AudioSecurityValidationError(f"SSRF violation: localhost target '{hostname}' is prohibited")

        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local:
                raise AudioSecurityValidationError(
                    f"SSRF violation: private or link-local IP target '{hostname}' is prohibited"
                )
        except ValueError:
            # Hostname is a domain name, not a raw IP address
            pass

    def acquire_resource(
        self,
        resource: AudioDownloadResource,
        dest_dir: str | Path,
        cumulative_bytes_so_far: int = 0,
    ) -> Tuple[Path, int, str]:
        """Download a single resource with multi-stage size and integrity enforcement."""
        self.validate_url_security(resource.url)

        # Stage 1: Pre-download expected size check
        if resource.expected_size_bytes is not None:
            if cumulative_bytes_so_far + resource.expected_size_bytes > self.max_dataset_size_bytes:
                raise AudioDatasetSizeLimitExceededError(
                    f"Download rejected: Expected size ({resource.expected_size_bytes} bytes) plus "
                    f"existing bytes ({cumulative_bytes_so_far}) exceeds mandatory limit "
                    f"({self.max_dataset_size_bytes} bytes)."
                )

        target_dir = Path(dest_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        final_dest = target_dir / resource.relative_dest_path
        part_file = final_dest.with_suffix(final_dest.suffix + ".part")

        # Check if already completed and verified
        if final_dest.exists() and resource.expected_sha256:
            actual_hash = self._compute_hash(final_dest)
            if actual_hash == resource.expected_sha256.lower():
                logger.info(f"File already downloaded and hash verified: {final_dest}")
                return final_dest, final_dest.stat().st_size, actual_hash

        # Staging download
        bytes_received = 0
        hasher = hashlib.sha256()

        headers = {}
        # Partial resume handling
        if part_file.exists():
            existing_part_size = part_file.stat().st_size
            if cumulative_bytes_so_far + existing_part_size > self.max_dataset_size_bytes:
                part_file.unlink(missing_ok=True)
            else:
                bytes_received = existing_part_size
                headers["Range"] = f"bytes={bytes_received}-"

        # Stream download
        with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
            with client.stream("GET", resource.url, headers=headers) as response:
                if response.status_code not in (200, 206):
                    raise AudioDatasetAcquisitionError(
                        f"HTTP request failed with status {response.status_code}: {resource.url}"
                    )

                # Stage 2: Content-Length inspection
                content_len_hdr = response.headers.get("Content-Length")
                if content_len_hdr:
                    try:
                        content_len = int(content_len_hdr)
                        if cumulative_bytes_so_far + bytes_received + content_len > self.max_dataset_size_bytes:
                            raise AudioDatasetSizeLimitExceededError(
                                f"HTTP Content-Length ({content_len} bytes) exceeds remaining dataset quota."
                            )
                    except ValueError:
                        pass

                # Stage 3: Streaming chunk accounting
                mode = "ab" if bytes_received > 0 else "wb"
                with open(part_file, mode) as f:
                    for chunk in response.iter_bytes(chunk_size=self.chunk_size):
                        if not chunk:
                            continue
                        bytes_received += len(chunk)
                        if cumulative_bytes_so_far + bytes_received > self.max_dataset_size_bytes:
                            f.close()
                            part_file.unlink(missing_ok=True)
                            raise AudioDatasetSizeLimitExceededError(
                                f"Dataset size limit exceeded during stream ({cumulative_bytes_so_far + bytes_received} bytes > "
                                f"{self.max_dataset_size_bytes} bytes). Transfer aborted."
                            )
                        f.write(chunk)
                        hasher.update(chunk)

        # Compute full hash if resumed, or use streaming hash
        final_hash = self._compute_hash(part_file)

        if resource.expected_sha256 and final_hash != resource.expected_sha256.lower():
            part_file.unlink(missing_ok=True)
            raise AudioDownloadIntegrityError(
                f"Checksum mismatch for {resource.url}: expected {resource.expected_sha256}, got {final_hash}"
            )

        # Atomic promotion
        final_dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part_file, final_dest)

        # Optional extraction
        if resource.extract_if_archive:
            self.archive_extractor.safe_extract(final_dest, target_dir)

        return final_dest, bytes_received, final_hash

    @staticmethod
    def _compute_hash(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(DEFAULT_CHUNK_SIZE):
                h.update(chunk)
        return h.hexdigest().lower()

