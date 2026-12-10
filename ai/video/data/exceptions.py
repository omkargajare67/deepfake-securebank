"""Exception classes for dataset acquisition, safe archive extraction, and video validation."""

from __future__ import annotations


class DatasetError(Exception):
    """Base exception for all dataset operations."""
    pass


class DatasetAcquisitionError(DatasetError):
    """Base exception for dataset download and acquisition failures."""
    pass


class DatasetSizeLimitExceededError(DatasetAcquisitionError):
    """Raised when an individual file or cumulative dataset size exceeds the 10 GiB limit."""
    pass


class SecurityValidationError(DatasetAcquisitionError):
    """Raised when a path traversal, unsafe redirect, SSRF target, or malicious payload is detected."""
    pass


class DownloadIntegrityError(DatasetAcquisitionError):
    """Raised when checksum or size verification fails for downloaded data."""
    pass


class ArchiveExtractionError(DatasetError):
    """Raised when archive inspection or safe extraction fails."""
    pass


class VideoValidationError(DatasetError):
    """Raised when video file validation fails (corrupt container, missing streams, etc.)."""
    pass

