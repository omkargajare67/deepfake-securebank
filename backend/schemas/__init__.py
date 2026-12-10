"""Pydantic schemas package for DeepFake SecureBank."""

from backend.schemas.auth import (
    LogoutResponse,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from backend.schemas.common import (
    APIResponse,
    ErrorDetail,
    ErrorPayload,
    ErrorResponse,
)
from backend.schemas.media import (
    MediaAssetDetailResponse,
    MediaAssetListResponse,
    MediaAssetResponse,
    MediaCapabilitiesData,
    MediaCapabilitiesResponse,
)

__all__ = [
    # Auth schemas
    "UserRegisterRequest",
    "UserLoginRequest",
    "TokenResponse",
    "UserResponse",
    "LogoutResponse",
    # Common response envelopes
    "APIResponse",
    "ErrorResponse",
    "ErrorPayload",
    "ErrorDetail",
    # Media schemas
    "MediaAssetResponse",
    "MediaAssetDetailResponse",
    "MediaAssetListResponse",
    "MediaCapabilitiesData",
    "MediaCapabilitiesResponse",
]
