"""Centralized structured application logging configuration.

Supports:
- Context-aware log records automatically enriched with request correlation IDs.
- Machine-readable JSON output in production environments.
- Human-readable formatted console output for local development.
- Sensitive data scrubbing (passwords, JWTs, secrets).
- Re-entrant setup avoiding duplicate handlers.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict

from backend.middleware.correlation_id import get_correlation_id

# Sensitive key patterns to scrub from log messages and attributes
_SENSITIVE_PATTERNS = (
    "password",
    "password_hash",
    "secret",
    "jwt_secret",
    "access_token",
    "authorization",
    "bearer",
    "token",
    "api_key",
    "key",
)


_BEARER_REGEX = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-_.]+")
_AUTH_HEADER_REGEX = re.compile(r"(?i)\bAuthorization:\s*(?:Basic|Token)\s+[A-Za-z0-9\-_=]+")
_DB_URL_REGEX = re.compile(r"://([^:]+):([^@]+)@")
_KV_SECRET_REGEX = re.compile(r"(?i)\b(password|password_hash|secret|jwt_secret|token|api_key|access_token)[\s:=]+([^\s,;\'\"}\]]+)")


def scrub_sensitive_string(text: str) -> str:
    """Masks bearer tokens, database credentials, and key-value secrets in text."""
    if not isinstance(text, str):
        return text
    scrubbed = _BEARER_REGEX.sub("Bearer [REDACTED]", text)
    scrubbed = _AUTH_HEADER_REGEX.sub("Authorization: [REDACTED]", scrubbed)
    scrubbed = _DB_URL_REGEX.sub(r"://\1:[REDACTED]@", scrubbed)
    scrubbed = _KV_SECRET_REGEX.sub(r"\1=[REDACTED]", scrubbed)
    return scrubbed


def scrub_data_structure(data: Any) -> Any:
    """Recursively scrubs sensitive keys and values in nested structures."""
    if isinstance(data, str):
        return scrub_sensitive_string(data)
    elif isinstance(data, dict):
        clean = {}
        for k, v in data.items():
            if any(p in str(k).lower() for p in _SENSITIVE_PATTERNS):
                clean[k] = "[REDACTED]"
            else:
                clean[k] = scrub_data_structure(v)
        return clean
    elif isinstance(data, (list, tuple)):
        scrubbed_items = [scrub_data_structure(item) for item in data]
        return tuple(scrubbed_items) if isinstance(data, tuple) else scrubbed_items
    return data


class CorrelationIdLogFilter(logging.Filter):
    """Enriches all log records with the active request correlation ID."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "correlation_id") or not record.correlation_id:
            record.correlation_id = get_correlation_id()
        return True


class SensitiveDataScrubber(logging.Filter):
    """Masks inadvertent credential references in log records across messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_sensitive_string(record.msg)
        if record.args:
            record.args = scrub_data_structure(record.args)
        return True


class JsonLogFormatter(logging.Formatter):
    """Formats log records as structured, single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "correlation_id", None) or get_correlation_id(),
        }

        # Include custom extra fields if present
        for attr in ("http_method", "http_path", "status_code", "duration_ms"):
            val = getattr(record, attr, None)
            if val is not None:
                log_obj[attr] = val

        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_obj, ensure_ascii=False)


class StandardLogFormatter(logging.Formatter):
    """Human-readable console log formatter for development."""

    def format(self, record: logging.LogRecord) -> str:
        req_id = getattr(record, "correlation_id", None) or get_correlation_id()
        time_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        prefix = f"{time_str} [{record.levelname:^7}] [req:{req_id[:8] if req_id else 'none'}] {record.name}: "
        return prefix + record.getMessage()


def setup_logging(
    log_level: str | None = None,
    log_format: str | None = None,
    force_reconfigure: bool = False,
) -> None:
    """Configures root and application loggers idempotently.
    
    Args:
        log_level: Optional override for log level (DEBUG, INFO, WARNING, ERROR).
        log_format: 'json' or 'text'.
        force_reconfigure: If True, purges existing handlers before configuring.
    """
    level_name = (log_level or os.getenv("LOG_LEVEL", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    
    format_type = (log_format or os.getenv("LOG_FORMAT", "text")).lower()

    root_logger = logging.getLogger()
    
    # Check if already configured
    app_configured = getattr(root_logger, "_securebank_configured", False)
    if app_configured and not force_reconfigure:
        return

    # Clear existing handlers to prevent duplicate output
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    # Attach filters
    handler.addFilter(CorrelationIdLogFilter())
    handler.addFilter(SensitiveDataScrubber())

    # Attach formatter
    if format_type == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(StandardLogFormatter())

    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    # Suppress overly noisy third-party loggers
    logging.getLogger("uvicorn.access").handlers.clear()
    logging.getLogger("uvicorn.access").propagate = False

    root_logger._securebank_configured = True  # type: ignore[attr-defined]
