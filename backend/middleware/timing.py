"""Request timing and latency observability middleware."""

from __future__ import annotations

import logging
import time
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.middleware.correlation_id import get_correlation_id

logger = logging.getLogger("securebank.access")


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Measures request execution duration and logs lightweight structured access metrics."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start_time = time.perf_counter()
        correlation_id = get_correlation_id()

        try:
            response: Response = await call_next(request)
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            response.headers["X-Process-Time-Ms"] = str(duration_ms)

            # Log sanitized operational access record (never log query parameters or request bodies)
            logger.info(
                "%s %s -> %d in %sms [req:%s]",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
                correlation_id,
                extra={
                    "http_method": request.method,
                    "http_path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                    "correlation_id": correlation_id,
                },
            )
            return response
        except Exception:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.error(
                "%s %s -> ERROR in %sms [req:%s]",
                request.method,
                request.url.path,
                duration_ms,
                correlation_id,
                extra={
                    "http_method": request.method,
                    "http_path": request.url.path,
                    "status_code": 500,
                    "duration_ms": duration_ms,
                    "correlation_id": correlation_id,
                },
            )
            raise
