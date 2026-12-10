"""Core configuration, logging, and exception handling package."""

from backend.core.config import SecuritySettings, get_settings, load_settings
from backend.core.exceptions import (
    AppException,
    AuthenticationFailureError,
    ConflictError,
    EntityNotFoundError,
    PermissionDeniedError,
    RateLimitExceededError,
    create_error_response,
    register_exception_handlers,
)
from backend.core.logging import setup_logging

__all__ = [
    # Settings
    "SecuritySettings",
    "get_settings",
    "load_settings",
    # Logging
    "setup_logging",
    # Exceptions
    "AppException",
    "EntityNotFoundError",
    "ConflictError",
    "AuthenticationFailureError",
    "PermissionDeniedError",
    "RateLimitExceededError",
    "create_error_response",
    "register_exception_handlers",
]
