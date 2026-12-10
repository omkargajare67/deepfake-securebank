"""Authentication and authorization API endpoints for DeepFake SecureBank."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.database.base import utc_now
from backend.database.models.user import User, UserRole
from backend.database.session import get_db
from backend.schemas.auth import (
    LogoutResponse,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from backend.security.audit import (
    EVENT_LOGIN_FAILED,
    EVENT_LOGIN_SUCCESS,
    EVENT_LOGOUT_SUCCESS,
    EVENT_REGISTRATION_FAILED,
    EVENT_REGISTRATION_SUCCESS,
    record_auth_audit_event,
)
from backend.security.dependencies import (
    get_current_active_user,
    get_current_token_payload,
    require_roles,
)
from backend.security.jwt import create_access_token
from backend.security.password import (
    get_dummy_hash,
    hash_password,
    needs_rehash,
    validate_password_policy,
    verify_password,
)
from backend.security.rate_limit import (
    record_failed_login,
    record_register_attempt,
    reset_login_attempts,
    verify_login_rate_limit,
    verify_register_rate_limit,
)
from backend.security.revocation import cleanup_expired_revocations, revoke_token

router = APIRouter(prefix="/auth", tags=["Authentication & Access Control"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new system user account",
)
def register(
    body: UserRegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> UserResponse:
    """Registers a new authorized operator or analyst.
    
    Security Controls:
    1. Enforces rate limits against automated bulk registrations.
    2. Validates password policy (12-128 characters, high entropy).
    3. Normalizes email address and enforces database-level uniqueness.
    4. Hashes password using Argon2id with memory-hard parameters.
    5. Always assigns least-privileged role (analyst); public registration cannot create admins.
    6. Appends a security audit log event.
    """
    # 1. Check rate limits
    verify_register_rate_limit(request)

    # 2. Validate password policy
    is_valid, error_msg = validate_password_policy(body.password)
    if not is_valid:
        raise HTTPException(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            detail=error_msg or "Password fails complexity requirements.",
        )

    # 3. Check for existing user
    normalized_email = body.email.strip().lower()
    existing_user = db.execute(
        select(User.id).where(User.email == normalized_email)
    ).scalar_one_or_none()

    if existing_user:
        record_register_attempt(request)
        record_auth_audit_event(
            db=db,
            event_type=EVENT_REGISTRATION_FAILED,
            outcome="failure",
            resource_reference=normalized_email,
            details={"reason": "email_already_exists"},
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    # 4. Hash password and persist user
    try:
        pw_hash = hash_password(body.password)
        new_user = User(
            email=normalized_email,
            password_hash=pw_hash,
            role=UserRole.ANALYST,  # Least-privileged default
            is_active=True,
        )
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Registration could not be completed. Please try again later.",
        ) from exc

    # 5. Record success audit log
    record_auth_audit_event(
        db=db,
        event_type=EVENT_REGISTRATION_SUCCESS,
        outcome="success",
        actor_user_id=new_user.id,
        resource_reference=new_user.email,
        details={"role": new_user.role.value},
    )

    return UserResponse.model_validate(new_user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and receive JWT access token",
)
def login(
    body: UserLoginRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Authenticates credentials and returns a signed short-lived JWT access token.
    
    Security Controls:
    1. Sliding-window rate limiting on failed attempts to prevent brute force attacks.
    2. Constant-time password verification using Argon2id.
    3. Generic authentication error messages to prevent email enumeration.
    4. Re-hashes password on login if cryptographic parameters have been updated.
    5. Updates user.last_login_at timestamp.
    6. Issues HS256-signed JWT with unique JTI claim.
    7. Appends a security audit log event.
    """
    settings = get_settings()
    normalized_email = body.email.strip().lower()

    # 1. Enforce login rate limit
    verify_login_rate_limit(request, normalized_email)

    # 2. Query user
    user = db.execute(
        select(User).where(User.email == normalized_email)
    ).scalar_one_or_none()

    # 3. Verify user existence, active status, and password in constant time
    auth_failed = False
    if not user:
        auth_failed = True
        # Run dummy verification to equalize response time and prevent account enumeration
        verify_password(body.password, get_dummy_hash())
    elif not user.is_active:
        auth_failed = True
        verify_password(body.password, user.password_hash)
    elif not verify_password(body.password, user.password_hash):
        auth_failed = True

    if auth_failed:
        record_failed_login(request, normalized_email)
        record_auth_audit_event(
            db=db,
            event_type=EVENT_LOGIN_FAILED,
            outcome="failure",
            actor_user_id=user.id if user else None,
            resource_reference=normalized_email,
            details={"reason": "invalid_credentials_or_inactive"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 4. Successful authentication - reset limiter and update last login
    reset_login_attempts(request, normalized_email)
    
    # Check if password needs rehash under updated parameters
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)

    user.last_login_at = utc_now()
    db.commit()

    # 5. Issue access token
    token_str, jti, _ = create_access_token(subject=str(user.id))

    # 6. Audit event
    record_auth_audit_event(
        db=db,
        event_type=EVENT_LOGIN_SUCCESS,
        outcome="success",
        actor_user_id=user.id,
        resource_reference=user.email,
        details={"jti_prefix": jti[:8]},
    )

    return TokenResponse(
        access_token=token_str,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
    )


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke the current access token",
)
def logout(
    auth_data: Tuple[User, Dict[str, Any]] = Depends(get_current_token_payload),
    db: Session = Depends(get_db),
) -> LogoutResponse:
    """Revokes the current JWT access token via persistent database-backed revocation.
    
    Security Controls:
    1. Stores SHA-256 hash of the token's JTI claim in revoked_tokens.
    2. Rejects the token from all future authenticated requests immediately.
    3. Retains expiration timestamp for automated safe pruning.
    4. Appends a security audit log event.
    """
    user, payload = auth_data
    jti = payload.get("jti")
    exp_ts = payload.get("exp")

    if not jti or not exp_ts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid token payload for revocation.",
        )

    token_expires_at = datetime.fromtimestamp(exp_ts, tz=timezone.utc)
    revoke_token(db=db, jti=jti, token_expires_at=token_expires_at)

    record_auth_audit_event(
        db=db,
        event_type=EVENT_LOGOUT_SUCCESS,
        outcome="success",
        actor_user_id=user.id,
        details={"jti_prefix": jti[:8]},
    )

    return LogoutResponse(
        message="Successfully logged out and revoked access token.",
        revoked_at=utc_now(),
    )


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve profile of the current authenticated user",
)
def get_me(
    current_user: User = Depends(get_current_active_user),
) -> UserResponse:
    """Returns profile information for the authenticated user without sensitive credentials."""
    return UserResponse.model_validate(current_user)


@router.get(
    "/admin-check",
    status_code=status.HTTP_200_OK,
    summary="Role-based access check restricted to administrators",
)
def admin_check(
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> Dict[str, Any]:
    """Test and demonstration route for Role-Based Access Control (RBAC)."""
    return {
        "status": "authorized",
        "user_id": str(current_user.id),
        "email": current_user.email,
        "role": current_user.role.value,
        "message": "Administrative privilege verified successfully.",
    }


@router.post(
    "/cleanup-revocations",
    status_code=status.HTTP_200_OK,
    summary="Prune expired token revocation records (Admin only)",
)
def cleanup_revocations(
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Prunes revocation records whose original tokens have naturally expired."""
    purged_count = cleanup_expired_revocations(db)
    return {
        "status": "success",
        "purged_records": purged_count,
        "timestamp": utc_now().isoformat(),
    }
