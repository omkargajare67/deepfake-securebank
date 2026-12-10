"""VerificationSession entity representing a banking KYC or authentication attempt."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import DateTime, Enum, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, UTCDateTime

if TYPE_CHECKING:
    from backend.database.models.analysis_result import AnalysisResult
    from backend.database.models.authentication_decision import AuthenticationDecision
    from backend.database.models.media_asset import MediaAsset
    from backend.database.models.user import User


class SessionStatus(str, enum.Enum):
    """Lifecycle statuses for a verification session."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VerificationType(str, enum.Enum):
    """Supported modalities and workflows of biometric verification."""
    VIDEO_KYC = "video_kyc"
    AUDIO_VERIFICATION = "audio_verification"
    MULTIMODAL_AUTH = "multimodal_auth"


class VerificationSession(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Verification session entity.
    
    Tracks identity verification requests initiated by or on behalf of banking clients.
    Stores no sensitive banking data (no account numbers, card PANs, or SSNs).
    """

    __tablename__ = "verification_sessions"

    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    session_reference: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        index=True,
        nullable=False,
    )
    status: Mapped[SessionStatus] = mapped_column(
        Enum(SessionStatus, name="session_status_enum", native_enum=False),
        default=SessionStatus.PENDING,
        nullable=False,
    )
    verification_type: Mapped[VerificationType] = mapped_column(
        Enum(VerificationType, name="verification_type_enum", native_enum=False),
        default=VerificationType.VIDEO_KYC,
        nullable=False,
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        UTCDateTime,
        nullable=True,
    )

    # Relationships
    user: Mapped[Optional[User]] = relationship(
        "User",
        back_populates="verification_sessions",
    )
    media_assets: Mapped[List[MediaAsset]] = relationship(
        "MediaAsset",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    analysis_results: Mapped[List[AnalysisResult]] = relationship(
        "AnalysisResult",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    authentication_decisions: Mapped[List[AuthenticationDecision]] = relationship(
        "AuthenticationDecision",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return (
            f"<VerificationSession id={self.id} ref='{self.session_reference}' "
            f"type='{self.verification_type.value}' status='{self.status.value}'>"
        )
