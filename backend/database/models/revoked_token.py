"""RevokedToken entity for persistent database-backed JWT access token revocation."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base, UUIDPrimaryKeyMixin, UTCDateTime, utc_now


class RevokedToken(Base, UUIDPrimaryKeyMixin):
    """Database-backed record of a revoked JWT access token.
    
    Security & Privacy Design:
    - Never stores raw bearer tokens.
    - Stores SHA-256 hash of the unique token identifier (jti).
    - Tracks natural expiration (token_expires_at) for safe, automated pruning.
    """

    __tablename__ = "revoked_tokens"

    jti_hash: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        index=True,
        nullable=False,
        comment="SHA-256 hash of the unique JWT jti claim",
    )
    token_expires_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        nullable=False,
        index=True,
        comment="Timestamp when the token naturally expires; used for safe pruner cleanup",
    )
    revoked_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        nullable=False,
        comment="UTC timestamp when revocation occurred",
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<RevokedToken id={self.id} jti_hash={self.jti_hash[:8]}... expires_at={self.token_expires_at}>"
