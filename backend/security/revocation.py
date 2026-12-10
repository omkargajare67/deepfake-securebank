"""Persistent token revocation service.

Provides database-backed storage of revoked JWT identifiers (jti) without storing raw tokens.
Supports logout, emergency token cancellation, and automated record pruning.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.database.base import utc_now
from backend.database.models.revoked_token import RevokedToken
from backend.security.jwt import hash_jti


def revoke_token(
    db: Session,
    jti: str,
    token_expires_at: datetime,
) -> RevokedToken:
    """Records a token as revoked using the SHA-256 hash of its JTI claim.
    
    Args:
        db: Active database session.
        jti: The unique token identifier.
        token_expires_at: Expiration timestamp of the token (for pruning).
        
    Returns:
        The created or existing RevokedToken record.
    """
    jti_hash = hash_jti(jti)
    
    # Check if already recorded
    existing = db.execute(
        select(RevokedToken).where(RevokedToken.jti_hash == jti_hash)
    ).scalar_one_or_none()
    
    if existing:
        return existing

    revocation = RevokedToken(
        jti_hash=jti_hash,
        token_expires_at=token_expires_at,
        revoked_at=utc_now(),
    )
    db.add(revocation)
    db.commit()
    db.refresh(revocation)
    return revocation


def is_token_revoked(db: Session, jti: str) -> bool:
    """Checks whether a token identifier (JTI) has been revoked.
    
    Args:
        db: Active database session.
        jti: The unique token identifier to check.
        
    Returns:
        True if revoked, False otherwise.
    """
    if not jti:
        return True
        
    jti_hash = hash_jti(jti)
    record = db.execute(
        select(RevokedToken.id).where(RevokedToken.jti_hash == jti_hash)
    ).scalar_one_or_none()
    
    return record is not None


def cleanup_expired_revocations(db: Session) -> int:
    """Deletes revocation records whose original tokens have naturally expired.
    
    Prevents unbounded growth of the revocation table.
    
    Args:
        db: Active database session.
        
    Returns:
        Number of purged rows.
    """
    cutoff = utc_now()
    result = db.execute(
        delete(RevokedToken).where(RevokedToken.token_expires_at <= cutoff)
    )
    db.commit()
    return result.rowcount
