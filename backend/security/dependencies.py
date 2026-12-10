"""FastAPI dependencies for authentication, token extraction, and RBAC authorization."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models.user import User, UserRole
from backend.database.session import get_db
from backend.security.audit import EVENT_FORBIDDEN_ACCESS, EVENT_UNAUTHORIZED_ACCESS, record_auth_audit_event
from backend.security.jwt import ExpiredTokenError, InvalidTokenError, decode_access_token
from backend.security.revocation import is_token_revoked

# Define OAuth2 bearer scheme for Swagger UI and header extraction
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/login",
    auto_error=False,
)


def get_current_token_payload(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> Tuple[User, Dict[str, Any]]:
    """Validates the bearer token and retrieves the current authenticated user and payload.
    
    Security Controls:
    1. Rejects missing bearer tokens with HTTP 401.
    2. Validates cryptographic signature and claim expiration.
    3. Checks persistent revocation database table.
    4. Retrieves current user state directly from database (ensuring role changes take effect immediately).
    5. Rejects deactivated/inactive user accounts.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(token)
    except ExpiredTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
            headers={"WWW-Authenticate": "Bearer error=\"invalid_token\", error_description=\"The token has expired\""},
        ) from exc
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer error=\"invalid_token\""},
        ) from exc

    # Check database-backed token revocation
    jti = payload.get("jti")
    if not jti or is_token_revoked(db, jti):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked.",
            headers={"WWW-Authenticate": "Bearer error=\"invalid_token\", error_description=\"Token has been revoked\""},
        )

    # Validate subject (User UUID)
    sub = payload.get("sub")
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token subject.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user_uuid = uuid.UUID(sub)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed user identifier in token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Fetch fresh user record from database
    user = db.execute(select(User).where(User.id == user_uuid)).scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        record_auth_audit_event(
            db=db,
            event_type=EVENT_UNAUTHORIZED_ACCESS,
            outcome="failure",
            actor_user_id=user.id,
            details={"reason": "inactive_account_access_attempt"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user, payload


def get_current_user(
    auth_data: Tuple[User, Dict[str, Any]] = Depends(get_current_token_payload),
) -> User:
    """Dependency returning the validated current User model."""
    user, _ = auth_data
    return user


def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Dependency verifying the user is active."""
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is deactivated.",
        )
    return current_user


def require_roles(*allowed_roles: UserRole) -> Callable[[User, Session], User]:
    """Generates an authorization dependency enforcing role membership against the database.
    
    Args:
        *allowed_roles: One or more permitted UserRole enums.
        
    Returns:
        Dependency callable verifying current user's database role.
    """
    def role_verifier(
        current_user: User = Depends(get_current_active_user),
        db: Session = Depends(get_db),
    ) -> User:
        if current_user.role not in allowed_roles:
            record_auth_audit_event(
                db=db,
                event_type=EVENT_FORBIDDEN_ACCESS,
                outcome="failure",
                actor_user_id=current_user.id,
                details={
                    "user_role": current_user.role.value,
                    "required_roles": [r.value for r in allowed_roles],
                },
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: insufficient role permissions.",
            )
        return current_user

    return role_verifier
