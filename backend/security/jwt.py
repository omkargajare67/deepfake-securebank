"""JSON Web Token (JWT) issuance, verification, and claims handling.

Implements strict JWT token processing using PyJWT:
- Symmetric HMAC-SHA256 (HS256) signature.
- Strict algorithm enforcement (rejects 'none' and unexpected algorithms).
- Mandated claims: sub (user_id), jti (token_id), exp, iat, iss, aud.
- Timezone-aware UTC timestamp calculation.
- JTI cryptographic hashing for persistent revocation without token persistence.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

import jwt

from backend.core.config import get_settings


class AuthenticationError(Exception):
    """Base exception for authentication failures."""
    pass


class ExpiredTokenError(AuthenticationError):
    """Raised when a JWT has expired."""
    pass


class InvalidTokenError(AuthenticationError):
    """Raised when a JWT is malformed, has an invalid signature, or fails claim checks."""
    pass


def hash_jti(jti: str) -> str:
    """Computes a SHA-256 digest of the token's unique jti claim.
    
    Used to record token revocation without storing the bearer token.
    """
    return hashlib.sha256(jti.encode("utf-8")).hexdigest()


def create_access_token(
    subject: str,
    expires_delta: Optional[timedelta] = None,
    custom_claims: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, datetime]:
    """Issues a signed JWT access token.
    
    Args:
        subject: The unique user identifier (UUID string).
        expires_delta: Optional custom duration; defaults to settings.access_token_expire_minutes.
        custom_claims: Optional non-sensitive claims to embed (never secrets or passwords).
        
    Returns:
        Tuple of (token_string, jti_identifier, expiration_datetime).
    """
    settings = get_settings()
    now_utc = datetime.now(timezone.utc)
    
    if expires_delta:
        expire_at = now_utc + expires_delta
    else:
        expire_at = now_utc + timedelta(minutes=settings.access_token_expire_minutes)

    jti = str(uuid.uuid4())

    payload: Dict[str, Any] = {
        "sub": str(subject),
        "jti": jti,
        "iat": int(now_utc.timestamp()),
        "exp": int(expire_at.timestamp()),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
    }

    if custom_claims:
        # Prevent overriding critical standard claims
        protected_claims = {"sub", "jti", "iat", "exp", "iss", "aud"}
        for k, v in custom_claims.items():
            if k not in protected_claims:
                payload[k] = v

    token = jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )

    return token, jti, expire_at


def decode_access_token(
    token: str,
    secret_key: Optional[str] = None,
    algorithm: Optional[str] = None,
) -> Dict[str, Any]:
    """Decodes and rigorously validates a JWT access token.
    
    Verifies:
    1. Signature matches using the configured secret key.
    2. Algorithm strictly matches the permitted algorithm (e.g. HS256).
    3. Token has not expired.
    4. Required claims (sub, jti, exp, iat, iss, aud) are present and valid.
    
    Args:
        token: Raw JWT token string.
        secret_key: Optional override key (for testing or key rotation).
        algorithm: Optional override algorithm.
        
    Returns:
        Decoded payload dictionary.
        
    Raises:
        ExpiredTokenError: If token expired.
        InvalidTokenError: If token is malformed, invalid signature, or invalid claims.
    """
    if not token or not isinstance(token, str):
        raise InvalidTokenError("Access token must be a non-empty string.")

    settings = get_settings()
    signing_secret = secret_key or settings.jwt_secret_key
    allowed_algo = algorithm or settings.jwt_algorithm

    try:
        payload = jwt.decode(
            token,
            signing_secret,
            algorithms=[allowed_algo],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={
                "require": ["sub", "jti", "exp", "iat", "iss", "aud"],
                "verify_exp": True,
                "verify_iat": True,
                "verify_iss": True,
                "verify_aud": True,
            },
        )
        return payload
    except jwt.ExpiredSignatureError as e:
        raise ExpiredTokenError("Access token has expired.") from e
    except jwt.InvalidAlgorithmError as e:
        raise InvalidTokenError(f"Invalid token algorithm: {e}") from e
    except (jwt.InvalidSignatureError, jwt.DecodeError) as e:
        raise InvalidTokenError("Invalid token signature or formatting.") from e
    except jwt.InvalidTokenError as e:
        raise InvalidTokenError(f"Token validation failed: {str(e)}") from e
