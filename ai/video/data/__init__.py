"""Video dataset acquisition, extraction, validation, and metadata preparation package."""

from __future__ import annotations

from ai.video.data.archive_extractor import (
    ArchiveInspectionReport,
    ExtractionResult,
    SafeArchiveExtractor,
)
from ai.video.data.constants import (
    ALLOWED_ARCHIVE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
    DEFAULT_MAX_RETRIES,
    MAX_ARCHIVE_FILE_COUNT,
    MAX_DATASET_SIZE_BYTES,
)
from ai.video.data.dataset_acquisition import (
    AcquisitionManifest,
    DatasetAcquisitionManager,
    DownloadedFileRecord,
    DownloadResource,
)
from ai.video.data.exceptions import (
    ArchiveExtractionError,
    DatasetAcquisitionError,
    DatasetError,
    DatasetSizeLimitExceededError,
    DownloadIntegrityError,
    SecurityValidationError,
    VideoValidationError,
)
from ai.video.data.video_validator import (
    VideoDatasetValidationReport,
    VideoDatasetValidator,
    VideoValidationFailure,
)

__all__ = [
    "MAX_DATASET_SIZE_BYTES",
    "DEFAULT_CHUNK_SIZE",
    "MAX_ARCHIVE_FILE_COUNT",
    "ALLOWED_VIDEO_EXTENSIONS",
    "ALLOWED_ARCHIVE_EXTENSIONS",
    "DEFAULT_DOWNLOAD_TIMEOUT_SECONDS",
    "DEFAULT_MAX_RETRIES",
    "DatasetError",
    "DatasetAcquisitionError",
    "DatasetSizeLimitExceededError",
    "SecurityValidationError",
    "DownloadIntegrityError",
    "ArchiveExtractionError",
    "VideoValidationError",
    "SafeArchiveExtractor",
    "ArchiveInspectionReport",
    "ExtractionResult",
    "DatasetAcquisitionManager",
    "DownloadResource",
    "DownloadedFileRecord",
    "AcquisitionManifest",
    "VideoDatasetValidator",
    "VideoDatasetValidationReport",
    "VideoValidationFailure",
]
