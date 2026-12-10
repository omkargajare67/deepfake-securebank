"""Exception classes for audio dataset acquisition, safe archive extraction, validation, and partitioning."""

from __future__ import annotations


class AudioDatasetError(Exception):
    """Base exception for all audio dataset operations."""
    pass


class AudioDatasetAcquisitionError(AudioDatasetError):
    """Base exception for audio dataset download and acquisition failures."""
    pass


class AudioDatasetSizeLimitExceededError(AudioDatasetAcquisitionError):
    """Raised when an individual file or cumulative dataset size exceeds the 10 GiB limit."""
    pass


class AudioSecurityValidationError(AudioDatasetAcquisitionError):
    """Raised when a path traversal, unsafe redirect, SSRF target, or malicious payload is detected."""
    pass


class AudioDownloadIntegrityError(AudioDatasetAcquisitionError):
    """Raised when checksum or size verification fails for downloaded audio data."""
    pass


class AudioArchiveExtractionError(AudioDatasetError):
    """Raised when archive inspection or safe extraction fails."""
    pass


class AudioValidationError(AudioDatasetError):
    """Raised when audio file validation fails (corrupt container, invalid header, unsupported format)."""
    pass


class AudioLeakageError(AudioDatasetError):
    """Raised when speaker or group identity overlap is detected across train/val/test splits."""
    pass

