"""Application configuration and security settings for DeepFake SecureBank."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load local environment if present
load_dotenv()


class SecuritySettings(BaseModel):
    """Core security and application environment settings."""

    # Environment
    app_env: str = Field(default="development", description="Environment mode: development, staging, production, test")
    debug: bool = Field(default=False, description="Debug mode flag (must be False in production)")
    api_host: str = Field(default="127.0.0.1", description="FastAPI host binding")
    api_port: int = Field(default=8000, description="FastAPI port binding")

    # Database
    database_url: str = Field(
        default="sqlite:///./deepfake_securebank.db",
        description="SQLAlchemy database connection URL",
    )

    # JWT Authentication
    jwt_secret_key: str = Field(
        default="dev-insecure-jwt-secret-key-for-local-testing-only-32chars",
        description="Cryptographic secret for signing JWT access tokens (HMAC-SHA256)",
    )
    jwt_algorithm: str = Field(default="HS256", description="JWT signing algorithm")
    access_token_expire_minutes: int = Field(default=15, description="Access token expiration in minutes")
    jwt_issuer: str = Field(default="deepfake-securebank", description="JWT issuer claim (iss)")
    jwt_audience: str = Field(default="securebank-api", description="JWT audience claim (aud)")

    # Password Policy
    password_min_length: int = Field(default=12, description="Minimum allowed password length")
    password_max_length: int = Field(default=128, description="Maximum allowed password length to mitigate DoS")

    # Rate Limiting (In-memory process-local safeguard)
    rate_limit_login_attempts: int = Field(default=5, ge=1, le=1000, description="Max failed login attempts per window")
    rate_limit_login_window_seconds: int = Field(default=60, ge=1, le=86400, description="Sliding window in seconds for login limits")
    rate_limit_register_attempts: int = Field(default=10, ge=1, le=1000, description="Max registration attempts per window")
    rate_limit_register_window_seconds: int = Field(default=60, ge=1, le=86400, description="Sliding window in seconds for registration limits")
    rate_limit_inference_attempts: int = Field(default=30, ge=1, le=10000, description="Max AI inference requests per user window")
    rate_limit_inference_window_seconds: int = Field(default=60, ge=1, le=86400, description="Sliding window in seconds for inference limits")
    rate_limit_evaluation_attempts: int = Field(default=5, ge=1, le=1000, description="Max dataset evaluation requests per user window")
    rate_limit_evaluation_window_seconds: int = Field(default=300, ge=1, le=86400, description="Sliding window in seconds for evaluation limits")
    rate_limit_decision_attempts: int = Field(default=30, ge=1, le=10000, description="Max decision evaluation requests per user window")
    rate_limit_decision_window_seconds: int = Field(default=60, ge=1, le=86400, description="Sliding window in seconds for decision limits")
    rate_limit_reports_attempts: int = Field(default=60, ge=1, le=10000, description="Max report/history/audit requests per user window")
    rate_limit_reports_window_seconds: int = Field(default=60, ge=1, le=86400, description="Sliding window in seconds for report/history/audit limits")

    # Dataset Constraints (Steps 02, 07, 10)
    max_dataset_download_size_gb: int = Field(
        default=10,
        description="Strict ceiling on individual dataset acquisitions (GB)",
    )

    @property
    def max_dataset_size_bytes(self) -> int:
        """Returns the strict maximum dataset byte ceiling (10 GiB = 10,737,418,240 bytes)."""
        return self.max_dataset_download_size_gb * 1024 * 1024 * 1024

    # CORS
    allowed_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        description="Allowed CORS origins",
    )

    # Media Upload & Pipeline Settings (Step 06)
    media_storage_root: str = Field(
        default="storage/media",
        description="Permanent sandboxed storage root directory for validated media assets",
    )
    upload_temp_dir: str = Field(
        default="storage/temp",
        description="Controlled quarantine directory for staging and streaming uploads",
    )
    max_video_upload_size_bytes: int = Field(
        default=100 * 1024 * 1024,  # 100 MiB
        description="Maximum allowed video upload payload size in bytes (100 MiB)",
    )
    max_audio_upload_size_bytes: int = Field(
        default=25 * 1024 * 1024,  # 25 MiB
        description="Maximum allowed audio upload payload size in bytes (25 MiB)",
    )
    max_video_duration_seconds: float = Field(
        default=300.0,
        description="Maximum allowed duration for biometric video assets in seconds",
    )
    max_audio_duration_seconds: float = Field(
        default=180.0,
        description="Maximum allowed duration for biometric audio assets in seconds",
    )
    max_video_width: int = Field(
        default=4096,
        description="Maximum allowed video horizontal resolution in pixels",
    )
    max_video_height: int = Field(
        default=2160,
        description="Maximum allowed video vertical resolution in pixels",
    )
    max_video_fps: float = Field(
        default=60.0,
        description="Maximum allowed video frame rate (fps)",
    )
    max_probe_output_bytes: int = Field(
        default=1024 * 1024,  # 1 MiB
        description="Maximum permitted output size from media probing utilities",
    )
    media_probe_timeout_seconds: float = Field(
        default=10.0,
        description="Maximum execution timeout in seconds for media probing subprocesses",
    )
    upload_chunk_size_bytes: int = Field(
        default=65536,  # 64 KiB
        description="Streaming buffer chunk size in bytes for disk writes and SHA-256",
    )
    allowed_video_extensions: List[str] = Field(
        default_factory=lambda: ["mp4", "avi", "mov", "webm"],
        description="Allowlisted video container extensions",
    )
    allowed_audio_extensions: List[str] = Field(
        default_factory=lambda: ["wav", "mp3", "flac", "m4a", "ogg"],
        description="Allowlisted audio container extensions",
    )
    ffmpeg_path: Optional[str] = Field(
        default=None,
        description="Optional custom path to ffmpeg executable",
    )
    ffprobe_path: Optional[str] = Field(
        default=None,
        description="Optional custom path to ffprobe executable",
    )

    # Video Deepfake Model & Inference Settings (Step 08, 09)
    video_model_dir: str = Field(
        default="models/video",
        description="Trusted filesystem directory for video deepfake model packages",
    )
    video_model_name: str = Field(
        default="video_deepfake_detector",
        description="Active video deepfake model identifier",
    )
    video_model_version: str = Field(
        default="1.0.0",
        description="Active video deepfake model version",
    )
    allow_experimental_inference: bool = Field(
        default=False,
        description="Whether to permit inference on synthetic or experimental models (disabled in production)",
    )

    # Audio Deepfake Model & Inference Settings (Step 11, 12)
    audio_model_dir: str = Field(
        default="models/audio",
        description="Trusted filesystem directory for audio deepfake model packages",
    )
    audio_model_name: str = Field(
        default="audio_deepfake_detector",
        description="Active audio deepfake model identifier",
    )
    audio_model_version: str = Field(
        default="1.0.0",
        description="Active audio deepfake model version",
    )
    dataset_manifests_dir: str = Field(
        default="datasets/manifests",
        description="Trusted directory for registered dataset manifests",
    )

    # Facial Liveness Settings (Step 13)
    liveness_model_dir: str = Field(
        default="models/liveness",
        description="Trusted directory for optional facial liveness model artifacts",
    )

    def validate_production_security(self) -> None:
        """Enforces cryptographic secret strength in production mode.
        
        Raises ValueError with non-leaking message if security invariants fail.
        """
        env_lower = self.app_env.lower()
        if env_lower in ("production", "prod"):
            if self.debug:
                raise ValueError(
                    "Production configuration error: DEBUG mode must be disabled in production."
                )
            if any(origin.strip() == "*" for origin in self.allowed_origins):
                raise ValueError(
                    "Production configuration error: Wildcard '*' CORS origin is not allowed in production."
                )
            # Ensure JWT secret is not a known placeholder and has sufficient entropy
            if len(self.jwt_secret_key) < 32:
                raise ValueError(
                    "Production configuration error: JWT_SECRET_KEY must be at least 32 characters of high-entropy randomness."
                )
            insecure_placeholders = [
                "change-this",
                "placeholder",
                "dev-insecure",
                "secret",
                "admin",
                "123456",
            ]
            key_lower = self.jwt_secret_key.lower()
            if any(placeholder in key_lower for placeholder in insecure_placeholders):
                raise ValueError(
                    "Production configuration error: JWT_SECRET_KEY cannot use a known default or placeholder value."
                )
        self.validate_configuration()

    def validate_configuration(self) -> None:
        """Validates all application and media pipeline configuration invariants."""
        if self.max_video_upload_size_bytes <= 0:
            raise ValueError("Configuration error: max_video_upload_size_bytes must be positive.")
        if self.max_audio_upload_size_bytes <= 0:
            raise ValueError("Configuration error: max_audio_upload_size_bytes must be positive.")
        if self.max_video_duration_seconds <= 0:
            raise ValueError("Configuration error: max_video_duration_seconds must be positive.")
        if self.max_audio_duration_seconds <= 0:
            raise ValueError("Configuration error: max_audio_duration_seconds must be positive.")
        if self.max_video_width <= 0 or self.max_video_height <= 0:
            raise ValueError("Configuration error: max_video dimensions must be positive integers.")
        if self.max_video_fps <= 0:
            raise ValueError("Configuration error: max_video_fps must be positive.")
        if self.media_probe_timeout_seconds <= 0:
            raise ValueError("Configuration error: media_probe_timeout_seconds must be positive.")
        if self.upload_chunk_size_bytes <= 0:
            raise ValueError("Configuration error: upload_chunk_size_bytes must be positive.")
        if not self.media_storage_root or not self.media_storage_root.strip():
            raise ValueError("Configuration error: media_storage_root cannot be empty.")
        if not self.upload_temp_dir or not self.upload_temp_dir.strip():
            raise ValueError("Configuration error: upload_temp_dir cannot be empty.")


def load_settings() -> SecuritySettings:
    """Reads settings from environment variables with safe development defaults."""
    app_env = os.getenv("APP_ENV", os.getenv("ENVIRONMENT", "development"))
    
    # Read JWT Secret Key prioritizing JWT_SECRET_KEY over legacy SECRET_KEY
    jwt_secret = os.getenv("JWT_SECRET_KEY") or os.getenv("SECRET_KEY") or "dev-insecure-jwt-secret-key-for-local-testing-only-32chars"
    jwt_algorithm = os.getenv("JWT_ALGORITHM", "HS256")
    
    try:
        token_expire = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "15"))
    except ValueError:
        token_expire = 15

    db_url = os.getenv("DATABASE_URL", "sqlite:///./deepfake_securebank.db")
    api_host = os.getenv("API_HOST", "127.0.0.1")
    
    try:
        api_port = int(os.getenv("API_PORT", "8000"))
    except ValueError:
        api_port = 8000

    # Parse allowed origins
    origins_env = os.getenv("ALLOWED_ORIGINS")
    if origins_env:
        origins = [o.strip() for o in origins_env.split(",") if o.strip()]
    else:
        origins = [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ]

    try:
        max_dataset_gb = int(os.getenv("MAX_DATASET_DOWNLOAD_SIZE_GB", "10"))
    except ValueError:
        max_dataset_gb = 10

    # Media upload and pipeline settings
    media_storage = os.getenv("MEDIA_STORAGE_ROOT", "storage/media")
    upload_temp = os.getenv("UPLOAD_TEMP_DIR", "storage/temp")

    # Support MAX_VIDEO_UPLOAD_SIZE_MB or BYTES
    max_video_mb = os.getenv("MAX_VIDEO_UPLOAD_SIZE_MB", os.getenv("MAX_UPLOAD_SIZE_MB", "100"))
    try:
        max_video_bytes = int(float(max_video_mb) * 1024 * 1024)
    except ValueError:
        max_video_bytes = 100 * 1024 * 1024

    max_audio_mb = os.getenv("MAX_AUDIO_UPLOAD_SIZE_MB", "25")
    try:
        max_audio_bytes = int(float(max_audio_mb) * 1024 * 1024)
    except ValueError:
        max_audio_bytes = 25 * 1024 * 1024

    try:
        max_video_dur = float(os.getenv("MAX_VIDEO_DURATION_SECONDS", "300.0"))
    except ValueError:
        max_video_dur = 300.0

    try:
        max_audio_dur = float(os.getenv("MAX_AUDIO_DURATION_SECONDS", "180.0"))
    except ValueError:
        max_audio_dur = 180.0

    try:
        max_w = int(os.getenv("MAX_VIDEO_WIDTH", "4096"))
        max_h = int(os.getenv("MAX_VIDEO_HEIGHT", "2160"))
    except ValueError:
        max_w, max_h = 4096, 2160

    try:
        max_fps = float(os.getenv("MAX_VIDEO_FPS", "60.0"))
    except ValueError:
        max_fps = 60.0

    try:
        probe_timeout = float(os.getenv("MEDIA_PROBE_TIMEOUT_SECONDS", "10.0"))
    except ValueError:
        probe_timeout = 10.0

    try:
        chunk_size = int(os.getenv("UPLOAD_CHUNK_SIZE_BYTES", "65536"))
    except ValueError:
        chunk_size = 65536

    vid_exts_env = os.getenv("ALLOWED_VIDEO_EXTENSIONS")
    if vid_exts_env:
        vid_exts = [e.strip().lstrip(".").lower() for e in vid_exts_env.split(",") if e.strip()]
    else:
        vid_exts = ["mp4", "avi", "mov", "webm"]

    aud_exts_env = os.getenv("ALLOWED_AUDIO_EXTENSIONS")
    if aud_exts_env:
        aud_exts = [e.strip().lstrip(".").lower() for e in aud_exts_env.split(",") if e.strip()]
    else:
        aud_exts = ["wav", "mp3", "flac", "m4a", "ogg"]

    ffmpeg_bin = os.getenv("FFMPEG_PATH")
    ffprobe_bin = os.getenv("FFPROBE_PATH")

    settings = SecuritySettings(
        app_env=app_env,
        debug=os.getenv("DEBUG", "false").strip().lower() in ("1", "true", "yes"),
        api_host=api_host,
        api_port=api_port,
        database_url=db_url,
        jwt_secret_key=jwt_secret,
        jwt_algorithm=jwt_algorithm,
        access_token_expire_minutes=token_expire,
        max_dataset_download_size_gb=max_dataset_gb,
        allowed_origins=origins,
        media_storage_root=media_storage,
        upload_temp_dir=upload_temp,
        max_video_upload_size_bytes=max_video_bytes,
        max_audio_upload_size_bytes=max_audio_bytes,
        max_video_duration_seconds=max_video_dur,
        max_audio_duration_seconds=max_audio_dur,
        max_video_width=max_w,
        max_video_height=max_h,
        max_video_fps=max_fps,
        media_probe_timeout_seconds=probe_timeout,
        upload_chunk_size_bytes=chunk_size,
        allowed_video_extensions=vid_exts,
        allowed_audio_extensions=aud_exts,
        ffmpeg_path=ffmpeg_bin,
        ffprobe_path=ffprobe_bin,
        audio_model_dir=os.getenv("AUDIO_MODEL_DIR", "models/audio"),
        audio_model_name=os.getenv("AUDIO_MODEL_NAME", "audio_deepfake_detector"),
        audio_model_version=os.getenv("AUDIO_MODEL_VERSION", "1.0.0"),
        dataset_manifests_dir=os.getenv("DATASET_MANIFESTS_DIR", "datasets/manifests"),
        liveness_model_dir=os.getenv("LIVENESS_MODEL_DIR", "models/liveness"),
        rate_limit_inference_attempts=int(os.getenv("RATE_LIMIT_INFERENCE_ATTEMPTS", "30")),
        rate_limit_inference_window_seconds=int(os.getenv("RATE_LIMIT_INFERENCE_WINDOW_SECONDS", "60")),
        rate_limit_evaluation_attempts=int(os.getenv("RATE_LIMIT_EVALUATION_ATTEMPTS", "5")),
        rate_limit_evaluation_window_seconds=int(os.getenv("RATE_LIMIT_EVALUATION_WINDOW_SECONDS", "300")),
        rate_limit_decision_attempts=int(os.getenv("RATE_LIMIT_DECISION_ATTEMPTS", "30")),
        rate_limit_decision_window_seconds=int(os.getenv("RATE_LIMIT_DECISION_WINDOW_SECONDS", "60")),
        rate_limit_reports_attempts=int(os.getenv("RATE_LIMIT_REPORTS_ATTEMPTS", "60")),
        rate_limit_reports_window_seconds=int(os.getenv("RATE_LIMIT_REPORTS_WINDOW_SECONDS", "60")),
    )

    settings.validate_production_security()
    return settings


@lru_cache()
def get_settings() -> SecuritySettings:
    """Cached singleton getter for application settings."""
    return load_settings()
