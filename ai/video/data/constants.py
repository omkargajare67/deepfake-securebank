"""Constants and configuration thresholds for video dataset preparation and acquisition.

Enforces strict compliance with DeepFake SecureBank storage, memory, and security policies.
"""

from __future__ import annotations

# Mandatory absolute dataset size limit: 10 GiB = 10 * 1024^3 = 10,737,418,240 bytes
MAX_DATASET_SIZE_BYTES: int = 10 * 1024 * 1024 * 1024  # 10,737,418,240 bytes

# Streaming buffer chunk size: 64 KiB (memory-efficient streaming)
DEFAULT_CHUNK_SIZE: int = 65536  # 64 KiB

# Maximum files permitted inside a single archive (mitigate zip-bomb / inode exhaustion)
MAX_ARCHIVE_FILE_COUNT: int = 50000

# Allowed media and archive extensions
ALLOWED_VIDEO_EXTENSIONS: set[str] = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
ALLOWED_ARCHIVE_EXTENSIONS: set[str] = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".tbz2"}

# Default timeout in seconds for HTTP download streams and requests
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS: float = 30.0

# Maximum number of retry attempts on transient network errors
DEFAULT_MAX_RETRIES: int = 3

# Default retry backoff factor in seconds
DEFAULT_RETRY_BACKOFF_SECONDS: float = 1.0

