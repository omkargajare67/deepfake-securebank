"""User entity representing authorized application operators and analysts."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, DateTime, Enum, String
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, UTCDateTime

if TYPE_CHECKING:
    from backend.database.models.audit_log import AuditLog
    from backend.database.models.verification_session import VerificationSession


class UserRole(str, enum.Enum):
    """Restricted system roles for Role-Based Access Control (RBAC)."""
    ADMIN = "admin"
    ANALYST = "analyst"
    OFFICER = "officer"
    AUDITOR = "auditor"


class User(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Authorized system user model.
    
    Stores credentials for staff (analysts, officers, administrators).
    Never stores customer bank account numbers or plain text passwords.
    """

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role_enum", native_enum=False),
        default=UserRole.ANALYST,
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        UTCDateTime,
        nullable=True,
    )

    # Relationships
    verification_sessions: Mapped[List[VerificationSession]] = relationship(
        "VerificationSession",
        back_populates="user",
        lazy="selectin",
    )
    audit_logs: Mapped[List[AuditLog]] = relationship(
        "AuditLog",
        back_populates="actor_user",
        lazy="selectin",
    )

    @validates("email")
    def validate_and_normalize_email(self, key: str, email: str) -> str:
        """Enforce email normalization and basic validity."""
        if not email or "@" not in email:
            raise ValueError(f"Invalid email format: {email}")
        return email.strip().lower()

    def __repr__(self) -> str:
        return f"<User id={self.id} email='{self.email}' role='{self.role.value}' active={self.is_active}>"
