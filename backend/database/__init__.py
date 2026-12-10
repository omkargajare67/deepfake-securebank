"""backend.database package initialization.

Provides shared declarative Base, session factory, engine configuration,
and all core relational models for DeepFake SecureBank.
"""

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, utc_now
from backend.database.init_db import check_db_connection, get_sanitized_db_info, init_db, reset_db_dev_only
from backend.database.models import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
    AuditLog,
    AuthenticationDecision,
    DecisionOutcome,
    MediaAsset,
    MediaProcessingStatus,
    MediaType,
    ModelModality,
    ModelVersion,
    RevokedToken,
    SessionStatus,
    User,
    UserRole,
    VerificationSession,
    VerificationType,
)
from backend.database.session import (
    DEFAULT_SQLITE_URL,
    SessionLocal,
    create_db_engine,
    get_database_url,
    get_db,
    get_db_context,
    get_engine,
    reset_engine_for_testing,
)

__all__ = [
    # Base and Mixins
    "Base",
    "TimestampMixin",
    "UUIDPrimaryKeyMixin",
    "utc_now",
    # Session and Engine
    "DEFAULT_SQLITE_URL",
    "create_db_engine",
    "get_engine",
    "SessionLocal",
    "get_db",
    "get_db_context",
    "get_database_url",
    "reset_engine_for_testing",
    # Utilities
    "init_db",
    "check_db_connection",
    "get_sanitized_db_info",
    "reset_db_dev_only",
    # Models
    "User",
    "UserRole",
    "VerificationSession",
    "SessionStatus",
    "VerificationType",
    "MediaAsset",
    "MediaType",
    "MediaProcessingStatus",
    "ModelVersion",
    "ModelModality",
    "AnalysisResult",
    "AnalysisType",
    "AnalysisStatus",
    "AuthenticationDecision",
    "DecisionOutcome",
    "AuditLog",
    "RevokedToken",
]
