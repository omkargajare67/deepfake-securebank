"""Constants and configuration thresholds for audio dataset preparation and acquisition.

Enforces strict compliance with DeepFake SecureBank storage, memory, and security policies.
"""

from __future__ import annotations

# Mandatory absolute dataset size limit: 10 GiB = 10 * 1024^3 = 10,737,418,240 bytes
MAX_DATASET_SIZE_BYTES: int = 10 * 1024 * 1024 * 1024  # 10,737,418,240 bytes

# Streaming buffer chunk size: 64 KiB (memory-efficient streaming)
DEFAULT_CHUNK_SIZE: int = 65536  # 64 KiB

# Maximum files permitted inside a single archive (mitigate zip-bomb / inode exhaustion)
MAX_ARCHIVE_FILE_COUNT: int = 100000

# Maximum single audio file size (100 MiB)
MAX_SINGLE_AUDIO_FILE_BYTES: int = 100 * 1024 * 1024

# Canonical acoustic properties
CANONICAL_SAMPLE_RATE: int = 16000  # 16 kHz
MIN_AUDIO_DURATION_SECONDS: float = 0.5
MAX_AUDIO_DURATION_SECONDS: float = 30.0

# Allowed audio and archive extensions
ALLOWED_AUDIO_EXTENSIONS: set[str] = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
ALLOWED_ARCHIVE_EXTENSIONS: set[str] = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".tbz2"}

# Default timeout in seconds for HTTP download streams and requests
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS: float = 30.0

# Maximum number of retry attempts on transient network errors
DEFAULT_MAX_RETRIES: int = 3

# Default retry backoff factor in seconds
DEFAULT_RETRY_BACKOFF_SECONDS: float = 1.0

# Valid label identifiers for audio datasets
VALID_AUDIO_LABELS: set[str] = {"genuine", "spoof"}
VALID_AUDIO_SPLITS: set[str] = {"train", "val", "test"}

