"""MediaAsset entity representing uploaded audio/video files undergoing forensic analysis."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    JSON,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, UUIDPrimaryKeyMixin, UTCDateTime, utc_now

if TYPE_CHECKING:
    from backend.database.models.analysis_result import AnalysisResult
    from backend.database.models.verification_session import VerificationSession


class MediaType(str, enum.Enum):
    """Supported media asset formats."""
    VIDEO = "video"
    AUDIO = "audio"


class MediaProcessingStatus(str, enum.Enum):
    """Pipeline processing states for media assets."""
    UPLOADED = "uploaded"
    VALIDATING = "validating"
    READY = "ready"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class MediaAsset(Base, UUIDPrimaryKeyMixin):
    """Metadata catalog for uploaded biometric media files.
    
    Never stores binary payloads in the database. Storage key points to
    a sandboxed, relative storage location.
    """

    __tablename__ = "media_assets"
    __table_args__ = (
        CheckConstraint("file_size_bytes >= 0", name="check_media_asset_file_size_non_negative"),
        CheckConstraint("duration_seconds IS NULL OR duration_seconds >= 0.0", name="check_media_asset_duration_non_negative"),
    )

    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("verification_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    media_type: Mapped[MediaType] = mapped_column(
        Enum(MediaType, name="media_type_enum", native_enum=False),
        nullable=False,
    )
    storage_key: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
        comment="Relative path or opaque blob key; never absolute machine paths",
    )
    original_filename: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    mime_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    file_size_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )
    sha256_checksum: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    duration_seconds: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        nullable=False,
    )
    retention_expires_at: Mapped[Optional[datetime]] = mapped_column(
        UTCDateTime,
        nullable=True,
        comment="GDPR/KYC data retention expiration deadline",
    )
    processing_status: Mapped[MediaProcessingStatus] = mapped_column(
        Enum(MediaProcessingStatus, name="media_processing_status_enum", native_enum=False),
        default=MediaProcessingStatus.UPLOADED,
        nullable=False,
    )
    media_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        comment="Validated audio/video stream and container forensic metadata",
    )
    error_code: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Machine-readable error categorization code on processing failure",
    )
    validated_at: Mapped[Optional[datetime]] = mapped_column(
        UTCDateTime,
        nullable=True,
        comment="Timestamp when media integrity and structural validation passed",
    )

    # Relationships
    session: Mapped[VerificationSession] = relationship(
        "VerificationSession",
        back_populates="media_assets",
    )
    analysis_results: Mapped[List[AnalysisResult]] = relationship(
        "AnalysisResult",
        back_populates="media_asset",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return (
            f"<MediaAsset id={self.id} type='{self.media_type.value}' "
            f"size={self.file_size_bytes} status='{self.processing_status.value}'>"
        )
