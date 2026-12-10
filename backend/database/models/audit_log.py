"""AuditLog entity storing security and compliance trail events."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, Optional

from sqlalchemy import (
    DateTime,
    ForeignKey,
    JSON,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, UUIDPrimaryKeyMixin, UTCDateTime, utc_now

if TYPE_CHECKING:
    from backend.database.models.user import User


class AuditLog(Base, UUIDPrimaryKeyMixin):
    """Immutable, append-only security and operational audit trail.
    
    Records administrative actions, verification lifecycle transitions, and policy overrides.
    Never logs passwords, access tokens, plain API keys, or raw media payloads.
    """

    __tablename__ = "audit_logs"

    actor_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Staff user who performed the action, or NULL for system-automated events",
    )
    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Structured event name (e.g., 'AUTH_DECISION_FINALIZED', 'USER_LOGIN', 'MEDIA_INGESTED')",
    )
    resource_type: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Target entity type ('verification_session', 'user', 'model_version')",
    )
    resource_reference: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Non-sensitive identifier or reference string of the affected resource",
    )
    outcome: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="'success', 'failure', 'error'",
    )
    timestamp: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        nullable=False,
        index=True,
    )
    correlation_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        index=True,
        comment="Distributed tracing or request correlation identifier",
    )
    details_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        comment="Sanitized contextual metadata without credentials or PII",
    )

    # Relationships
    actor_user: Mapped[Optional[User]] = relationship(
        "User",
        back_populates="audit_logs",
    )

    def __repr__(self) -> str:
        return (
            f"<AuditLog id={self.id} event='{self.event_type}' "
            f"outcome='{self.outcome}' timestamp='{self.timestamp}'>"
        )
