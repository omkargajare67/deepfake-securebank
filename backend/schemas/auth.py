"""Pydantic schemas for authentication requests and responses."""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Standard RFC-compliant email matching pattern
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


class UserRegisterRequest(BaseModel):
    """Payload for public user registration.
    
    Security:
    - Normalizes email to lowercase.
    - Validates email syntax.
    - Does not permit client selection of roles.
    - Password validation enforced via password policy.
    """

    email: str = Field(description="User corporate email address")
    password: str = Field(
        min_length=12,
        max_length=128,
        description="Plaintext password satisfying security policy (12-128 characters)",
    )

    @field_validator("email", mode="after")
    @classmethod
    def validate_and_normalize_email(cls, v: str) -> str:
        if not v or not EMAIL_REGEX.match(v.strip()):
            raise ValueError(f"Invalid email address format: {v}")
        return v.strip().lower()


class UserLoginRequest(BaseModel):
    """Payload for user authentication."""

    email: str = Field(description="Registered corporate email address")
    password: str = Field(description="Plaintext password")

    @field_validator("email", mode="after")
    @classmethod
    def validate_and_normalize_email(cls, v: str) -> str:
        if not v or not EMAIL_REGEX.match(v.strip()):
            raise ValueError(f"Invalid email address format: {v}")
        return v.strip().lower()


class TokenResponse(BaseModel):
    """Standard OAuth2-compatible bearer token response."""

    access_token: str = Field(description="Signed JWT access token")
    token_type: str = Field(default="bearer", description="Token scheme identifier")
    expires_in: int = Field(description="Token lifetime in seconds")


class UserResponse(BaseModel):
    """Safe public user profile representation.
    
    Privacy Guarantee:
    - Never exposes password_hash.
    - Never exposes private system secrets.
    """

    id: uuid.UUID
    email: str
    role: str
    is_active: bool
    last_login_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class LogoutResponse(BaseModel):
    """Confirmation response upon token revocation."""

    message: str = Field(default="Successfully logged out and revoked access token.")
    revoked_at: datetime
