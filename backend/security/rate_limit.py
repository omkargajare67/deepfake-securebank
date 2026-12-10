"""Lightweight in-memory sliding window rate limiter for development abuse protection.

Architectural Notice:
This rate limiter is process-local and thread-safe. It provides robust protection
against credential stuffing and brute-force attacks in single-instance and local
development environments. For distributed multi-worker production deployments, this
safeguard must be augmented or replaced by a centralized Redis-backed limiter or
an upstream API Gateway (e.g. Cloud Armor, Kong, AWS WAF).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status

from backend.core.config import get_settings
from backend.database.models.user import User
from backend.security.dependencies import get_current_active_user


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Maps key -> list of Unix timestamps
        self._attempts: Dict[str, List[float]] = defaultdict(list)

    def _prune_expired_locked(self, now: float, max_age: float = 3600.0) -> int:
        """Evicts expired tracking keys to guarantee bounded memory usage."""
        cutoff = now - max_age
        stale_keys = [
            k for k, timestamps in self._attempts.items()
            if not timestamps or timestamps[-1] < cutoff
        ]
        for k in stale_keys:
            del self._attempts[k]
        return len(stale_keys)

    def prune_stale_entries(self, max_age_seconds: float = 3600.0) -> int:
        """Manually or periodically evicts stale tracking keys."""
        now = time.time()
        with self._lock:
            return self._prune_expired_locked(now, max_age=max_age_seconds)

    def check_limit(
        self,
        key: str,
        max_attempts: int,
        window_seconds: int,
    ) -> Tuple[bool, int]:
        """Checks if an action identified by key exceeds the configured rate limit.
        
        Args:
            key: Tracking key (e.g., 'login:ip:email' or 'register:ip').
            max_attempts: Maximum allowed actions within the window.
            window_seconds: Duration of the sliding window in seconds.
            
        Returns:
            Tuple of (is_allowed: bool, retry_after_seconds: int).
        """
        now = time.time()
        cutoff = now - window_seconds

        with self._lock:
            # Self-healing memory maintenance when tracking dictionary exceeds 1,000 keys
            if len(self._attempts) > 1000:
                self._prune_expired_locked(now, max_age=float(window_seconds))

            # Filter out timestamps outside the active window
            recent = [t for t in self._attempts[key] if t > cutoff]
            if recent:
                self._attempts[key] = recent
            elif key in self._attempts:
                # Evict key rather than leaving empty list to prevent memory leaks
                del self._attempts[key]

            if len(recent) >= max_attempts:
                # Calculate remaining seconds until oldest attempt in window expires
                oldest_in_window = recent[0]
                retry_after = max(1, int(oldest_in_window + window_seconds - now))
                return False, retry_after

            return True, 0

    def record_attempt(self, key: str) -> None:
        """Records an attempt timestamp under the specified key."""
        now = time.time()
        with self._lock:
            self._attempts[key].append(now)

    def check_and_record(
        self,
        key: str,
        max_attempts: int,
        window_seconds: int,
    ) -> Tuple[bool, int]:
        """Atomically checks limit and records attempt if allowed."""
        now = time.time()
        cutoff = now - window_seconds

        with self._lock:
            if len(self._attempts) > 1000:
                self._prune_expired_locked(now, max_age=float(window_seconds))

            recent = [t for t in self._attempts[key] if t > cutoff]
            if len(recent) >= max_attempts:
                self._attempts[key] = recent
                oldest_in_window = recent[0]
                retry_after = max(1, int(oldest_in_window + window_seconds - now))
                return False, retry_after

            recent.append(now)
            self._attempts[key] = recent
            return True, 0

    def reset(self, key: str) -> None:
        """Clears all recorded attempts for a key (e.g. on successful login)."""
        with self._lock:
            if key in self._attempts:
                del self._attempts[key]

    def clear_all(self) -> None:
        """Clears all entries across all keys (primarily for test suite isolation)."""
        with self._lock:
            self._attempts.clear()


# Global limiter instance
_limiter = InMemoryRateLimiter()


def get_rate_limiter() -> InMemoryRateLimiter:
    """Returns the global rate limiter instance."""
    return _limiter


def get_client_ip(request: Request) -> str:
    """Safely extracts client IP address from request without crashing."""
    if request.client and request.client.host:
        return request.client.host
    return "127.0.0.1"


def verify_login_rate_limit(request: Request, email: str) -> None:
    """Verifies that the client IP and email have not exceeded login attempt thresholds.
    
    Raises:
        HTTPException 429: If rate limit exceeded.
    """
    settings = get_settings()
    ip = get_client_ip(request)
    normalized_email = email.strip().lower() if email else "unknown"
    key = f"login:{ip}:{normalized_email}"

    allowed, retry_after = _limiter.check_limit(
        key=key,
        max_attempts=settings.rate_limit_login_attempts,
        window_seconds=settings.rate_limit_login_window_seconds,
    )

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed login attempts. Please retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def record_failed_login(request: Request, email: str) -> None:
    """Records a failed login attempt for rate-limiting."""
    ip = get_client_ip(request)
    normalized_email = email.strip().lower() if email else "unknown"
    _limiter.record_attempt(f"login:{ip}:{normalized_email}")


def reset_login_attempts(request: Request, email: str) -> None:
    """Resets failed login tracking upon successful authentication."""
    ip = get_client_ip(request)
    normalized_email = email.strip().lower() if email else "unknown"
    _limiter.reset(f"login:{ip}:{normalized_email}")


def verify_register_rate_limit(request: Request) -> None:
    """Verifies registration rate limit per client IP to prevent bulk automated account creation.
    
    Raises:
        HTTPException 429: If registration limit exceeded.
    """
    settings = get_settings()
    ip = get_client_ip(request)
    key = f"register:{ip}"

    allowed, retry_after = _limiter.check_limit(
        key=key,
        max_attempts=settings.rate_limit_register_attempts,
        window_seconds=settings.rate_limit_register_window_seconds,
    )

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Registration rate limit exceeded. Please retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def record_register_attempt(request: Request) -> None:
    """Records a registration attempt under the client IP."""
    ip = get_client_ip(request)
    _limiter.record_attempt(f"register:{ip}")


def _enforce_rate_limit(
    request: Request,
    bucket: str,
    max_attempts: int,
    window_seconds: int,
    current_user: Optional[User] = None,
) -> None:
    """Enforce per-user (or per-IP fallback) sliding-window rate limit."""
    if current_user is not None:
        key = f"{bucket}:user:{current_user.id}"
    else:
        key = f"{bucket}:ip:{get_client_ip(request)}"

    allowed, retry_after = _limiter.check_and_record(
        key=key,
        max_attempts=max_attempts,
        window_seconds=window_seconds,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {bucket}. Please retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def rate_limit_inference(
    request: Request,
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Rate-limit dependency for AI inference endpoints."""
    settings = get_settings()
    _enforce_rate_limit(
        request=request,
        bucket="inference",
        max_attempts=settings.rate_limit_inference_attempts,
        window_seconds=settings.rate_limit_inference_window_seconds,
        current_user=current_user,
    )


def rate_limit_evaluation(
    request: Request,
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Rate-limit dependency for dataset evaluation endpoints."""
    settings = get_settings()
    _enforce_rate_limit(
        request=request,
        bucket="evaluation",
        max_attempts=settings.rate_limit_evaluation_attempts,
        window_seconds=settings.rate_limit_evaluation_window_seconds,
        current_user=current_user,
    )


def rate_limit_decision(
    request: Request,
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Rate-limit dependency for authentication decision endpoints."""
    settings = get_settings()
    _enforce_rate_limit(
        request=request,
        bucket="decision",
        max_attempts=settings.rate_limit_decision_attempts,
        window_seconds=settings.rate_limit_decision_window_seconds,
        current_user=current_user,
    )


def rate_limit_reports(
    request: Request,
    current_user: User = Depends(get_current_active_user),
) -> None:
    """Rate-limit dependency for reports, history, and audit-log endpoints."""
    settings = get_settings()
    _enforce_rate_limit(
        request=request,
        bucket="reports",
        max_attempts=settings.rate_limit_reports_attempts,
        window_seconds=settings.rate_limit_reports_window_seconds,
        current_user=current_user,
    )
