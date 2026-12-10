"""Centralized application exception definitions and global exception handlers.

Ensures:
- Uniform error JSON envelope across all endpoints.
- Accurate HTTP status codes and headers (WWW-Authenticate, Retry-After).
- Complete prevention of internal stack trace or SQL leakage.
- Correlation ID attachment on all error responses.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.middleware.correlation_id import CORRELATION_ID_HEADER, get_correlation_id

logger = logging.getLogger("securebank.core.exceptions")


# Resolve HTTP 422 status constant compatibly without Starlette deprecation warnings
HTTP_422_STATUS: int = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


# ==============================================================================
# Custom Domain Exceptions
# ==============================================================================
class AppException(Exception):
    """Base application exception."""

    def __init__(
        self,
        message: str,
        code: str = "APPLICATION_ERROR",
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: List[Dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or []


class EntityNotFoundError(AppException):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str = "Requested resource not found.") -> None:
        super().__init__(
            message=message,
            code="NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class ConflictError(AppException):
    """Raised on state or database unique constraint conflicts."""

    def __init__(self, message: str = "Resource conflict occurred.") -> None:
        super().__init__(
            message=message,
            code="CONFLICT",
            status_code=status.HTTP_409_CONFLICT,
        )


class AuthenticationFailureError(AppException):
    """Raised when authentication credentials fail validation."""

    def __init__(self, message: str = "Authentication failed.") -> None:
        super().__init__(
            message=message,
            code="UNAUTHORIZED",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )


class PermissionDeniedError(AppException):
    """Raised when authorization role checks fail."""

    def __init__(self, message: str = "Access forbidden: insufficient role permissions.") -> None:
        super().__init__(
            message=message,
            code="FORBIDDEN",
            status_code=status.HTTP_403_FORBIDDEN,
        )


class RateLimitExceededError(AppException):
    """Raised when rate limits are breached."""

    def __init__(self, message: str = "Rate limit exceeded. Please retry later.", retry_after: int = 60) -> None:
        super().__init__(
            message=message,
            code="RATE_LIMIT_EXCEEDED",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )
        self.retry_after = retry_after


class FileTooLargeError(AppException):
    """Raised when uploaded file payload exceeds configured maximum threshold."""

    def __init__(self, message: str = "Uploaded file exceeds maximum permitted size.") -> None:
        super().__init__(
            message=message,
            code="FILE_TOO_LARGE",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )


class EmptyFileError(AppException):
    """Raised when uploaded file has zero bytes."""

    def __init__(self, message: str = "Uploaded file is empty (0 bytes).") -> None:
        super().__init__(
            message=message,
            code="EMPTY_FILE",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class UnsupportedMediaTypeError(AppException):
    """Raised when file extension or MIME type is not allowed."""

    def __init__(self, message: str = "Unsupported media format or extension.") -> None:
        super().__init__(
            message=message,
            code="UNSUPPORTED_MEDIA_TYPE",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


class MediaValidationError(AppException):
    """Raised when media format, container, duration, or stream inspection fails."""

    def __init__(self, message: str = "Media validation failed.") -> None:
        super().__init__(
            message=message,
            code="MEDIA_VALIDATION_ERROR",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class MediaProbeError(AppException):
    """Raised when media parsing/probing process fails to parse file contents."""

    def __init__(self, message: str = "Media parsing and probing failed.") -> None:
        super().__init__(
            message=message,
            code="MEDIA_PROBE_ERROR",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class MediaProbeTimeoutError(AppException):
    """Raised when ffprobe execution exceeds maximum configured timeout."""

    def __init__(self, message: str = "Media probe execution timed out.") -> None:
        super().__init__(
            message=message,
            code="MEDIA_PROBE_TIMEOUT",
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        )


class MediaProbeDependencyError(AppException):
    """Raised when ffprobe executable is not available on the system."""

    def __init__(self, message: str = "Media inspection service is unavailable: probe dependency missing.") -> None:
        super().__init__(
            message=message,
            code="MEDIA_PROBE_UNAVAILABLE",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class MediaStorageError(AppException):
    """Raised when filesystem storage operation fails."""

    def __init__(self, message: str = "Media storage error occurred.") -> None:
        super().__init__(
            message=message,
            code="MEDIA_STORAGE_ERROR",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


class ModelNotAvailableError(AppException):
    """Raised when the requested AI model artifact is not available or registered."""

    def __init__(self, message: str = "Requested AI model is not available for inference.") -> None:
        super().__init__(
            message=message,
            code="MODEL_NOT_AVAILABLE",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class ModelValidationError(AppException):
    """Raised when model artifact integrity, metadata, or architecture validation fails."""

    def __init__(self, message: str = "Model artifact validation failed.") -> None:
        super().__init__(
            message=message,
            code="MODEL_VALIDATION_ERROR",
            status_code=HTTP_422_STATUS,
        )


class VideoInferenceError(AppException):
    """Raised when video inference processing fails or encounters corrupt input."""

    def __init__(self, message: str = "Video forensic inference failed.") -> None:
        super().__init__(
            message=message,
            code="VIDEO_INFERENCE_ERROR",
            status_code=HTTP_422_STATUS,
        )


class AudioInferenceError(AppException):
    """Raised when audio inference processing fails or encounters corrupt input."""

    def __init__(self, message: str = "Audio forensic inference failed.") -> None:
        super().__init__(
            message=message,
            code="AUDIO_INFERENCE_ERROR",
            status_code=HTTP_422_STATUS,
        )


class ExperimentalModelRejectedError(AppException):
    """Raised when an experimental or synthetic model is invoked without explicit authorization."""

    def __init__(self, message: str = "Experimental model cannot be used for production inference.") -> None:
        super().__init__(
            message=message,
            code="EXPERIMENTAL_MODEL_REJECTED",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


# ==============================================================================
# Helper to build consistent JSON error envelopes
# ==============================================================================
def create_error_response(
    status_code: int,
    code: str,
    message: str,
    details: List[Dict[str, Any]] | None = None,
    headers: Dict[str, str] | None = None,
) -> JSONResponse:
    """Builds a standardized error envelope preserving correlation ID and security headers."""
    cid = get_correlation_id()
    resp_headers = dict(headers or {})
    resp_headers[CORRELATION_ID_HEADER] = cid

    body = {
        "success": False,
        "error": {
            "code": code,
            "message": message,
            "details": details or [],
            "request_id": cid,
        },
        # Backwards-compatibility field for standard clients and existing test suites
        "detail": message,
    }

    return JSONResponse(
        status_code=status_code,
        content=body,
        headers=resp_headers,
    )


# ==============================================================================
# Global Exception Handlers
# ==============================================================================
async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """Handles domain-specific application exceptions."""
    headers = {}
    if isinstance(exc, RateLimitExceededError):
        headers["Retry-After"] = str(exc.retry_after)

    return create_error_response(
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        details=exc.details,
        headers=headers,
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Handles Pydantic request validation errors without echoing sensitive inputs."""
    sanitized_details: List[Dict[str, Any]] = []
    
    for err in exc.errors():
        loc = err.get("loc", [])
        # Format field path cleanly (e.g., 'body.email')
        field_path = ".".join(str(item) for item in loc if item != "body") or "body"
        
        # Don't echo submitted input value if it's a password field
        is_sensitive = any(s in field_path.lower() for s in ("password", "secret", "token"))
        
        sanitized_details.append({
            "field": field_path,
            "message": err.get("msg", "Validation error"),
            "type": err.get("type", "value_error"),
            "input": "[REDACTED]" if is_sensitive else err.get("input"),
        })

    primary_msg = "The request could not be validated."
    if sanitized_details:
        primary_msg = f"Validation error on field '{sanitized_details[0]['field']}': {sanitized_details[0]['message']}"

    return create_error_response(
        status_code=HTTP_422_STATUS,
        code="VALIDATION_ERROR",
        message=primary_msg,
        details=sanitized_details,
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handles standard Starlette and FastAPI HTTPExceptions.
    
    Preserves:
    - WWW-Authenticate headers on 401
    - Retry-After headers on 429
    - Exact detail message for backwards compatibility
    """
    code_map = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        405: "METHOD_NOT_ALLOWED",
        409: "CONFLICT",
        422: "UNPROCESSABLE_ENTITY",
        429: "TOO_MANY_REQUESTS",
        500: "INTERNAL_SERVER_ERROR",
        502: "BAD_GATEWAY",
        503: "SERVICE_UNAVAILABLE",
    }
    error_code = code_map.get(exc.status_code, f"HTTP_{exc.status_code}")
    message = str(exc.detail) if exc.detail else "An HTTP error occurred."

    return create_error_response(
        status_code=exc.status_code,
        code=error_code,
        message=message,
        headers=exc.headers,
    )


async def sqlalchemy_exception_handler(
    request: Request,
    exc: SQLAlchemyError,
) -> JSONResponse:
    """Handles database exceptions preventing disclosure of SQL or credentials."""
    cid = get_correlation_id()
    logger.error("Database query exception [req:%s]: %s", cid, str(exc), exc_info=True)

    if isinstance(exc, IntegrityError):
        return create_error_response(
            status_code=status.HTTP_409_CONFLICT,
            code="CONFLICT",
            message="A database integrity constraint violation occurred.",
        )

    return create_error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="DATABASE_ERROR",
        message="A database error occurred. Use the request ID when contacting support.",
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for unhandled internal exceptions."""
    cid = get_correlation_id()
    logger.critical(
        "Unhandled server exception on %s %s [req:%s]: %s",
        request.method,
        request.url.path,
        cid,
        str(exc),
        exc_info=True,
    )

    return create_error_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected error occurred. Use the request ID when contacting support.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Registers all centralized error handlers on the FastAPI application."""
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(SQLAlchemyError, sqlalchemy_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
