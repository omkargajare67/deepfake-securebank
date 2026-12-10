"""Request correlation ID middleware and context management.

Assigns a unique, sanitized tracking identifier to each incoming HTTP request.
Guarantees thread-safe and async-isolated propagation across request lifecycles,
route handlers, audit logs, and exception responses.
"""

from __future__ import annotations

import contextvars
import re
import uuid
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# Context variable storing the current request correlation ID
_correlation_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "correlation_id",
    default="",
)

# Header constants
CORRELATION_ID_HEADER = "X-Request-ID"
ALT_CORRELATION_ID_HEADER = "X-Correlation-ID"

# Strict policy: 1-64 alphanumeric, hyphens, and underscores. Rejects newlines, control chars, quotes.
_CORRELATION_ID_REGEX = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def get_correlation_id() -> str:
    """Returns the correlation ID for the active request context, or generates one if absent."""
    cid = _correlation_id_ctx.get()
    if not cid:
        cid = str(uuid.uuid4())
        _correlation_id_ctx.set(cid)
    return cid


def set_correlation_id(correlation_id: str) -> None:
    """Explicitly sets the correlation ID in the current execution context."""
    _correlation_id_ctx.set(correlation_id)


def sanitize_correlation_id(raw_id: str | None) -> str | None:
    """Validates and sanitizes incoming correlation IDs against injection attacks."""
    if not raw_id:
        return None
    cleaned = raw_id.strip()
    if _CORRELATION_ID_REGEX.match(cleaned):
        return cleaned
    return None


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Middleware capturing or generating a unique correlation ID per request."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Check incoming headers
        incoming_id = request.headers.get(CORRELATION_ID_HEADER) or request.headers.get(
            ALT_CORRELATION_ID_HEADER
        )
        
        cid = sanitize_correlation_id(incoming_id)
        if not cid:
            cid = str(uuid.uuid4())

        # Bind to contextvar for async task isolation
        token = _correlation_id_ctx.set(cid)
        request.state.correlation_id = cid

        try:
            response: Response = await call_next(request)
            response.headers[CORRELATION_ID_HEADER] = cid
            return response
        finally:
            _correlation_id_ctx.reset(token)
