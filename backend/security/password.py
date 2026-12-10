"""Argon2id password hashing and validation service.

Implements secure credential management using pwdlib (recommended Argon2id configuration).
Strictly adheres to banking-grade security principles:
- Constant-time verification.
- Resistance to GPU/ASIC brute-force attacks via memory-hard Argon2id parameters.
- Re-hashing support for transparent cryptographic upgrades.
- Strict password policy enforcing high-entropy passwords and preventing DoS.
"""

from __future__ import annotations

from typing import Optional, Tuple
from pwdlib import PasswordHash

from backend.core.config import get_settings

# Initialize recommended Argon2id hasher singleton
_hasher = PasswordHash.recommended()

# Pre-computed dummy Argon2id hash for constant-time authentication timing equalization
_DUMMY_HASH = _hasher.hash("AuditConstantTimeTimingSentinel#2026")


def get_password_hasher() -> PasswordHash:
    """Returns the singleton PasswordHash instance."""
    return _hasher


def get_dummy_hash() -> str:
    """Returns a pre-computed Argon2id hash to prevent timing-based user enumeration."""
    return _DUMMY_HASH


def hash_password(plain_password: str) -> str:
    """Generates an Argon2id password hash.
    
    Args:
        plain_password: The plaintext password string.
        
    Returns:
        Argon2id formatted hash string.
        
    Raises:
        ValueError: If password policy validation fails.
    """
    valid, error_msg = validate_password_policy(plain_password)
    if not valid:
        raise ValueError(error_msg)
    return _hasher.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plaintext password against an Argon2id hash using constant-time comparison.
    
    Args:
        plain_password: The plaintext candidate password.
        hashed_password: The stored Argon2id hash.
        
    Returns:
        True if the password matches, False otherwise.
    """
    if not plain_password or not hashed_password:
        return False
    try:
        return _hasher.verify(plain_password, hashed_password)
    except Exception:
        # Catch any malformed hash strings gracefully without leaking errors
        return False


def needs_rehash(hashed_password: str) -> bool:
    """Determines whether a password hash should be upgraded to newer cryptographic parameters."""
    if not hashed_password:
        return False
    try:
        # pwdlib has check_needs_rehash
        if hasattr(_hasher, "check_needs_rehash"):
            return _hasher.check_needs_rehash(hashed_password)
        return False
    except Exception:
        return False


def validate_password_policy(password: str) -> Tuple[bool, Optional[str]]:
    """Enforces the DeepFake SecureBank password policy.
    
    Policy Rules:
    1. Minimum 12 characters.
    2. Maximum 128 characters (mitigates CPU exhaustion / hashing DoS).
    3. Must not be empty, whitespace-only, or contain null bytes.
    4. Supports spaces, emojis, punctuation, and multi-word passphrases.
    
    Returns:
        Tuple of (is_valid: bool, error_message: Optional[str]).
    """
    settings = get_settings()
    
    if not password:
        return False, "Password cannot be empty."

    if "\x00" in password:
        return False, "Password contains invalid null bytes."

    if password.strip() == "":
        return False, "Password cannot consist solely of whitespace characters."

    if len(password) < settings.password_min_length:
        return (
            False,
            f"Password must be at least {settings.password_min_length} characters long.",
        )

    if len(password) > settings.password_max_length:
        return (
            False,
            f"Password must not exceed {settings.password_max_length} characters.",
        )

    return True, None
