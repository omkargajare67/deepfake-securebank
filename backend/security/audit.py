"""Authentication security event auditing service.

Integrates with the Step 03 AuditLog model to record high-assurance security audit trails.
Strict Privacy Invariants:
- Never logs passwords, raw tokens, secret keys, or password hashes.
- Sanitizes metadata details before persistence.
- Does not leak whether an account exists in error narratives.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from backend.database.base import utc_now
from backend.database.models.audit_log import AuditLog

logger = logging.getLogger("securebank.security.audit")

# Permitted and sanitized audit event types
EVENT_REGISTRATION_SUCCESS = "AUTH_REGISTRATION_SUCCESS"
EVENT_REGISTRATION_FAILED = "AUTH_REGISTRATION_FAILED"
EVENT_LOGIN_SUCCESS = "AUTH_LOGIN_SUCCESS"
EVENT_LOGIN_FAILED = "AUTH_LOGIN_FAILED"
EVENT_LOGOUT_SUCCESS = "AUTH_LOGOUT_SUCCESS"
EVENT_UNAUTHORIZED_ACCESS = "AUTH_UNAUTHORIZED_ACCESS"
EVENT_FORBIDDEN_ACCESS = "AUTH_FORBIDDEN_ACCESS"

_DISALLOWED_KEYS = {
    "password",
    "password_hash",
    "token",
    "access_token",
    "secret",
    "secret_key",
    "jwt",
    "bearer",
    "authorization",
}


def sanitize_audit_details(details: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Filters out any inadvertent sensitive keys from audit log metadata."""
    if not details:
        return {}
        
    sanitized: Dict[str, Any] = {}
    for k, v in details.items():
        key_lower = k.lower()
        if any(bad in key_lower for bad in _DISALLOWED_KEYS):
            continue
        # Only allow primitive or simple structures
        if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
            sanitized[k] = v
        else:
            sanitized[k] = str(v)
            
    return sanitized


def record_auth_audit_event(
    db: Session,
    event_type: str,
    outcome: str,
    actor_user_id: Optional[uuid.UUID] = None,
    resource_reference: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    correlation_id: Optional[str] = None,
) -> Optional[AuditLog]:
    """Appends an immutable audit log entry for security and compliance.
    
    Args:
        db: Active database session.
        event_type: Structured event identifier.
        outcome: Outcome status ('success', 'failure', 'error').
        actor_user_id: UUID of the actor user if authenticated/known.
        resource_reference: Target resource identifier or masked reference.
        details: Sanitized metadata dictionary.
        correlation_id: Request tracing correlation ID.
        
    Returns:
        The created AuditLog instance, or None if logging failed gracefully.
    """
    clean_details = sanitize_audit_details(details)
    
    try:
        log_entry = AuditLog(
            actor_user_id=actor_user_id,
            event_type=event_type,
            resource_type="auth_service",
            resource_reference=resource_reference,
            outcome=outcome,
            timestamp=utc_now(),
            correlation_id=correlation_id,
            details_json=clean_details if clean_details else None,
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)
        return log_entry
    except Exception as exc:
        db.rollback()
        logger.error(
            "Failed to record authentication audit log event %s: %s",
            event_type,
            str(exc),
            exc_info=False,
        )
        return None
