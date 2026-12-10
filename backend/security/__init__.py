"""Security package for DeepFake SecureBank.

Provides password hashing, JWT token management, token revocation,
rate limiting, audit logging, and authorization dependencies.
"""

from backend.security.audit import (
    EVENT_FORBIDDEN_ACCESS,
    EVENT_LOGIN_FAILED,
    EVENT_LOGIN_SUCCESS,
    EVENT_LOGOUT_SUCCESS,
    EVENT_REGISTRATION_FAILED,
    EVENT_REGISTRATION_SUCCESS,
    EVENT_UNAUTHORIZED_ACCESS,
    record_auth_audit_event,
)
from backend.security.dependencies import (
    get_current_active_user,
    get_current_token_payload,
    get_current_user,
    oauth2_scheme,
    require_roles,
)
from backend.security.jwt import (
    AuthenticationError,
    ExpiredTokenError,
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_jti,
)
from backend.security.password import (
    get_password_hasher,
    hash_password,
    needs_rehash,
    validate_password_policy,
    verify_password,
)
from backend.security.rate_limit import (
    InMemoryRateLimiter,
    get_rate_limiter,
    record_failed_login,
    record_register_attempt,
    reset_login_attempts,
    verify_login_rate_limit,
    verify_register_rate_limit,
)
from backend.security.revocation import (
    cleanup_expired_revocations,
    is_token_revoked,
    revoke_token,
)

__all__ = [
    # Password
    "hash_password",
    "verify_password",
    "needs_rehash",
    "validate_password_policy",
    "get_password_hasher",
    # JWT
    "create_access_token",
    "decode_access_token",
    "hash_jti",
    "AuthenticationError",
    "ExpiredTokenError",
    "InvalidTokenError",
    # Revocation
    "revoke_token",
    "is_token_revoked",
    "cleanup_expired_revocations",
    # Dependencies
    "oauth2_scheme",
    "get_current_user",
    "get_current_active_user",
    "get_current_token_payload",
    "require_roles",
    # Rate Limiting
    "InMemoryRateLimiter",
    "get_rate_limiter",
    "verify_login_rate_limit",
    "verify_register_rate_limit",
    "record_failed_login",
    "record_register_attempt",
    "reset_login_attempts",
    # Auditing
    "record_auth_audit_event",
    "EVENT_REGISTRATION_SUCCESS",
    "EVENT_REGISTRATION_FAILED",
    "EVENT_LOGIN_SUCCESS",
    "EVENT_LOGIN_FAILED",
    "EVENT_LOGOUT_SUCCESS",
    "EVENT_UNAUTHORIZED_ACCESS",
    "EVENT_FORBIDDEN_ACCESS",
]
