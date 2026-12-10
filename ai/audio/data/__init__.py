"""DeepFake SecureBank — Audio Data Ingestion, Validation, and Partitioning Package."""

from ai.audio.data.audio_acquisition import (
    AudioDatasetAcquisitionManager,
    AudioDatasetPlan,
    AudioDownloadResource,
    CANDIDATE_DATASET_PROFILES,
)
from ai.audio.data.audio_inventory import AudioDatasetInventory, AudioInventoryReport
from ai.audio.data.audio_metadata import (
    AudioDatasetManifest,
    AudioSampleMetadata,
    load_manifest,
    normalize_audio_label,
    save_manifest,
)
from ai.audio.data.audio_splitter import (
    AudioDatasetSplitter,
    AudioSplitPlan,
    AudioSplitResult,
    verify_speaker_disjointness,
)
from ai.audio.data.audio_validator import (
    AudioDatasetValidator,
    AudioValidationResult,
    compute_audio_sha256,
)
from ai.audio.data.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    CANONICAL_SAMPLE_RATE,
    MAX_AUDIO_DURATION_SECONDS,
    MAX_DATASET_SIZE_BYTES,
    MAX_SINGLE_AUDIO_FILE_BYTES,
    MIN_AUDIO_DURATION_SECONDS,
    VALID_AUDIO_LABELS,
    VALID_AUDIO_SPLITS,
)
from ai.audio.data.exceptions import (
    AudioArchiveExtractionError,
    AudioDatasetAcquisitionError,
    AudioDatasetError,
    AudioDatasetSizeLimitExceededError,
    AudioDownloadIntegrityError,
    AudioLeakageError,
    AudioSecurityValidationError,
    AudioValidationError,
)
from ai.audio.data.vad import SpeechInterval, VoiceActivityDetector, load_wav_as_float32

__all__ = [
    "MAX_DATASET_SIZE_BYTES",
    "MAX_SINGLE_AUDIO_FILE_BYTES",
    "CANONICAL_SAMPLE_RATE",
    "MIN_AUDIO_DURATION_SECONDS",
    "MAX_AUDIO_DURATION_SECONDS",
    "ALLOWED_AUDIO_EXTENSIONS",
    "VALID_AUDIO_LABELS",
    "VALID_AUDIO_SPLITS",
    "AudioDatasetError",
    "AudioDatasetAcquisitionError",
    "AudioDatasetSizeLimitExceededError",
    "AudioSecurityValidationError",
    "AudioDownloadIntegrityError",
    "AudioArchiveExtractionError",
    "AudioValidationError",
    "AudioLeakageError",
    "AudioSampleMetadata",
    "AudioDatasetManifest",
    "normalize_audio_label",
    "load_manifest",
    "save_manifest",
    "AudioDatasetValidator",
    "AudioValidationResult",
    "compute_audio_sha256",
    "AudioDatasetInventory",
    "AudioInventoryReport",
    "AudioDownloadResource",
    "AudioDatasetPlan",
    "CANDIDATE_DATASET_PROFILES",
    "AudioDatasetAcquisitionManager",
    "SpeechInterval",
    "VoiceActivityDetector",
    "load_wav_as_float32",
    "AudioSplitPlan",
    "AudioSplitResult",
    "AudioDatasetSplitter",
    "verify_speaker_disjointness",
]
