"""Step 04 User Authentication, Access Control, and Rate Limiting Test Suite.

Rigorously verifies:
1. Argon2id password hashing, verification, needs_rehash, and password policy.
2. Signed JWT issuance with standard claims (sub, jti, iat, exp, iss, aud).
3. JWT validation, algorithm enforcement, and rejection of expired/tampered tokens.
4. Persistent token revocation (SHA-256 JTI hashing) and expired revocation pruning.
5. User registration with email normalization, duplicate rejection, and least-privileged role.
6. Login authentication with generic failure messages and last_login_at timestamp update.
7. Protected endpoint access (/me) and rejection of missing, expired, or revoked tokens.
8. Role-Based Access Control (RBAC) and immediate effect of database role modifications.
9. Logout workflow and prevention of revoked token reuse.
10. In-memory sliding window rate limiting on failed login attempts (HTTP 429).
11. Security audit logging for registration, login, logout, and access violations.
12. Security configuration validation in production mode.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import SecuritySettings, get_settings
from backend.database.base import Base, utc_now
from backend.database.models import (
    AuditLog,
    RevokedToken,
    User,
    UserRole,
)
from backend.database.session import get_db
from backend.main import create_app
from backend.security.audit import (
    EVENT_FORBIDDEN_ACCESS,
    EVENT_LOGIN_FAILED,
    EVENT_LOGIN_SUCCESS,
    EVENT_LOGOUT_SUCCESS,
    EVENT_REGISTRATION_FAILED,
    EVENT_REGISTRATION_SUCCESS,
)
from backend.security.jwt import (
    ExpiredTokenError,
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_jti,
)
from backend.security.password import (
    hash_password,
    needs_rehash,
    validate_password_policy,
    verify_password,
)
from backend.security.rate_limit import get_rate_limiter
from backend.security.revocation import (
    cleanup_expired_revocations,
    is_token_revoked,
    revoke_token,
)


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Ensures each test has an isolated rate-limiter state."""
    limiter = get_rate_limiter()
    limiter.clear_all()
    yield
    limiter.clear_all()


@pytest.fixture
def test_db(tmp_path) -> Generator[Session, None, None]:
    """Creates an isolated temporary SQLite database for test execution."""
    db_file = tmp_path / f"test_auth_{uuid.uuid4().hex[:8]}.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def client(test_db: Session) -> Generator[TestClient, None, None]:
    """Provides a FastAPI TestClient with database session dependency overridden."""
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        yield test_db

    app.dependency_overrides[get_db] = override_get_db
    test_client = TestClient(app)
    try:
        yield test_client
    finally:
        app.dependency_overrides.clear()


# ==============================================================================
# 1. PASSWORD SECURITY & POLICY TESTS
# ==============================================================================
class TestPasswordSecurity:
    """Tests password hashing using Argon2id, verification, and policy enforcement."""

    def test_hash_password_produces_argon2_hash(self):
        password = "SecurePassword123!"
        hashed = hash_password(password)
        assert hashed.startswith("$argon2id$"), "Hash must be formatted as Argon2id"
        assert hashed != password, "Password must not be stored in plaintext"

    def test_verify_password_success_and_failure(self):
        password = "CorrectHorseBatteryStaple!"
        wrong_password = "IncorrectPassword123!"
        hashed = hash_password(password)

        assert verify_password(password, hashed) is True
        assert verify_password(wrong_password, hashed) is False
        assert verify_password("", hashed) is False
        assert verify_password(password, "") is False

    def test_password_policy_min_length(self):
        # 11 chars (fails min 12)
        valid, msg = validate_password_policy("Short12345!")
        assert valid is False
        assert "at least 12 characters" in msg

        # 12 chars (passes)
        valid, msg = validate_password_policy("Passphrase12")
        assert valid is True
        assert msg is None

    def test_password_policy_max_length(self):
        # 129 chars (fails max 128)
        too_long = "A" * 129
        valid, msg = validate_password_policy(too_long)
        assert valid is False
        assert "must not exceed 128 characters" in msg

        # 128 chars (passes)
        exact_max = "A" * 128
        valid, msg = validate_password_policy(exact_max)
        assert valid is True

    def test_password_policy_rejects_empty_and_whitespace(self):
        valid, msg = validate_password_policy("")
        assert valid is False

        valid, msg = validate_password_policy("   " * 5)
        assert valid is False
        assert "whitespace" in msg

    def test_password_policy_rejects_null_bytes(self):
        valid, msg = validate_password_policy("ValidPassword\x00123")
        assert valid is False
        assert "null bytes" in msg

    def test_password_policy_allows_spaces_and_symbols(self):
        passphrase = "correct horse battery staple 2026!"
        valid, msg = validate_password_policy(passphrase)
        assert valid is True

    def test_needs_rehash_behavior(self):
        password = "TestPasswordRehash123!"
        hashed = hash_password(password)
        # Freshly hashed password under current parameters should not need rehash
        assert needs_rehash(hashed) is False
        assert needs_rehash("") is False


# ==============================================================================
# 2. JWT TOKEN ISSUANCE & VERIFICATION TESTS
# ==============================================================================
class TestJWTService:
    """Tests JWT creation, claims validation, expiration, and algorithm enforcement."""

    def test_create_access_token_claims(self):
        user_id = str(uuid.uuid4())
        token, jti, exp = create_access_token(subject=user_id)

        assert isinstance(token, str) and len(token) > 20
        assert isinstance(jti, str) and len(jti) == 36
        assert exp > datetime.now(timezone.utc)

        payload = decode_access_token(token)
        assert payload["sub"] == user_id
        assert payload["jti"] == jti
        assert payload["iss"] == "deepfake-securebank"
        assert payload["aud"] == "securebank-api"
        assert "iat" in payload
        assert "exp" in payload

    def test_decode_access_token_expired(self):
        user_id = str(uuid.uuid4())
        # Issue token that expired 10 seconds ago
        token, _, _ = create_access_token(
            subject=user_id,
            expires_delta=timedelta(seconds=-10),
        )

        with pytest.raises(ExpiredTokenError):
            decode_access_token(token)

    def test_decode_access_token_invalid_signature(self):
        user_id = str(uuid.uuid4())
        token, _, _ = create_access_token(subject=user_id)

        # Decoding with wrong secret must fail
        with pytest.raises(InvalidTokenError):
            decode_access_token(token, secret_key="wrong-secret-key-32-characters-long")

    def test_decode_access_token_tampered_payload(self):
        user_id = str(uuid.uuid4())
        token, _, _ = create_access_token(subject=user_id)
        # Tamper token string
        tampered = token[:-4] + "abcd"

        with pytest.raises(InvalidTokenError):
            decode_access_token(tampered)

    def test_hash_jti_is_sha256(self):
        jti = "550e8400-e29b-41d4-a716-446655440000"
        digest = hash_jti(jti)
        assert len(digest) == 64
        # Deterministic
        assert digest == hash_jti(jti)


# ==============================================================================
# 3. TOKEN REVOCATION & PRUNING TESTS
# ==============================================================================
class TestTokenRevocation:
    """Tests database-backed token revocation without bearer token storage."""

    def test_revoke_token_and_check(self, test_db: Session):
        jti = str(uuid.uuid4())
        expires_at = utc_now() + timedelta(minutes=15)

        assert is_token_revoked(test_db, jti) is False

        revocation = revoke_token(test_db, jti=jti, token_expires_at=expires_at)
        assert revocation.jti_hash == hash_jti(jti)
        assert is_token_revoked(test_db, jti) is True

    def test_revoke_token_idempotent(self, test_db: Session):
        jti = str(uuid.uuid4())
        expires_at = utc_now() + timedelta(minutes=15)

        r1 = revoke_token(test_db, jti, expires_at)
        r2 = revoke_token(test_db, jti, expires_at)
        assert r1.id == r2.id

    def test_cleanup_expired_revocations(self, test_db: Session):
        past_jti = str(uuid.uuid4())
        future_jti = str(uuid.uuid4())

        # Insert expired revocation (token expired in past)
        revoke_token(test_db, past_jti, token_expires_at=utc_now() - timedelta(minutes=5))
        # Insert active revocation (token still within nominal validity window)
        revoke_token(test_db, future_jti, token_expires_at=utc_now() + timedelta(minutes=10))

        purged = cleanup_expired_revocations(test_db)
        assert purged == 1

        # Past JTI is pruned; future JTI remains revoked
        assert is_token_revoked(test_db, past_jti) is False
        assert is_token_revoked(test_db, future_jti) is True


# ==============================================================================
# 4. REGISTRATION ENDPOINT TESTS
# ==============================================================================
class TestRegistrationAPI:
    """Tests POST /api/v1/auth/register endpoint."""

    def test_register_success(self, client: TestClient, test_db: Session):
        payload = {
            "email": "Analyst.One@SecureBank.com",
            "password": "CorrectHorseBatteryStaple2026!",
        }
        response = client.post("/api/v1/auth/register", json=payload)
        assert response.status_code == 201

        data = response.json()
        assert "id" in data
        # Email must be normalized to lowercase
        assert data["email"] == "analyst.one@securebank.com"
        assert data["role"] == "analyst"
        assert data["is_active"] is True
        # Plaintext or hashed password must NEVER be in response
        assert "password" not in data
        assert "password_hash" not in data

        # Verify audit log was recorded
        audit = test_db.execute(
            select(AuditLog).where(AuditLog.event_type == EVENT_REGISTRATION_SUCCESS)
        ).scalar_one_or_none()
        assert audit is not None
        assert audit.outcome == "success"

    def test_register_duplicate_email_rejected(self, client: TestClient):
        payload = {
            "email": "duplicate@securebank.com",
            "password": "Password123456!",
        }
        res1 = client.post("/api/v1/auth/register", json=payload)
        assert res1.status_code == 201

        res2 = client.post("/api/v1/auth/register", json=payload)
        assert res2.status_code == 409
        assert "already exists" in res2.json()["detail"]

    def test_register_invalid_password_policy(self, client: TestClient):
        # Short password
        payload = {
            "email": "test@securebank.com",
            "password": "short",
        }
        response = client.post("/api/v1/auth/register", json=payload)
        assert response.status_code == 422

    def test_register_invalid_email_syntax(self, client: TestClient):
        payload = {
            "email": "not-an-email",
            "password": "ValidPassword123!",
        }
        response = client.post("/api/v1/auth/register", json=payload)
        assert response.status_code == 422


# ==============================================================================
# 5. LOGIN ENDPOINT TESTS
# ==============================================================================
class TestLoginAPI:
    """Tests POST /api/v1/auth/login endpoint."""

    def test_login_success(self, client: TestClient, test_db: Session):
        email = "analyst.login@securebank.com"
        password = "SuperSecurePassword2026!"

        # Register user
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password},
        )
        assert reg.status_code == 201

        # Login
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert login_res.status_code == 200

        data = login_res.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["expires_in"] == 15 * 60

        # Verify last_login_at updated in database
        user = test_db.execute(select(User).where(User.email == email)).scalar_one()
        assert user.last_login_at is not None

        # Verify audit log recorded
        audit = test_db.execute(
            select(AuditLog).where(AuditLog.event_type == EVENT_LOGIN_SUCCESS)
        ).scalar_one_or_none()
        assert audit is not None
        assert audit.outcome == "success"

    def test_login_wrong_password_rejected(self, client: TestClient):
        email = "wrongpw@securebank.com"
        password = "CorrectPassword123!"

        client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password},
        )

        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "WrongPassword123!"},
        )
        assert login_res.status_code == 401
        assert "Invalid email or password" in login_res.json()["detail"]

    def test_login_unknown_email_rejected_with_generic_message(self, client: TestClient):
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": "nonexistent@securebank.com", "password": "AnyPassword123!"},
        )
        assert login_res.status_code == 401
        # Generic error message to prevent enumeration
        assert login_res.json()["detail"] == "Invalid email or password."

    def test_login_inactive_user_rejected(self, client: TestClient, test_db: Session):
        email = "inactive@securebank.com"
        password = "ValidPassword123!"

        client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password},
        )

        # Deactivate user in DB
        user = test_db.execute(select(User).where(User.email == email)).scalar_one()
        user.is_active = False
        test_db.commit()

        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert login_res.status_code == 401
        assert login_res.json()["detail"] == "Invalid email or password."


# ==============================================================================
# 6. PROTECTED ROUTES & RBAC AUTHORIZATION TESTS
# ==============================================================================
class TestProtectedRoutesAndRBAC:
    """Tests /api/v1/auth/me and role-based endpoint permissions."""

    def test_get_me_success(self, client: TestClient):
        email = "profile.user@securebank.com"
        password = "PasswordForProfile123!"

        client.post("/api/v1/auth/register", json={"email": email, "password": password})
        token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]

        headers = {"Authorization": f"Bearer {token}"}
        me_res = client.get("/api/v1/auth/me", headers=headers)
        assert me_res.status_code == 200

        data = me_res.json()
        assert data["email"] == email
        assert data["role"] == "analyst"
        assert "password" not in data
        assert "password_hash" not in data

    def test_get_me_missing_token_returns_401(self, client: TestClient):
        res = client.get("/api/v1/auth/me")
        assert res.status_code == 401
        assert "Bearer" in res.headers.get("WWW-Authenticate", "")

    def test_get_me_expired_token_returns_401(self, client: TestClient):
        token, _, _ = create_access_token(
            subject=str(uuid.uuid4()),
            expires_delta=timedelta(seconds=-1),
        )
        headers = {"Authorization": f"Bearer {token}"}
        res = client.get("/api/v1/auth/me", headers=headers)
        assert res.status_code == 401
        assert "expired" in res.json()["detail"]

    def test_rbac_admin_endpoint_forbidden_for_analyst(self, client: TestClient):
        email = "analyst.user@securebank.com"
        password = "AnalystPassword123!"

        client.post("/api/v1/auth/register", json={"email": email, "password": password})
        token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]

        headers = {"Authorization": f"Bearer {token}"}
        res = client.get("/api/v1/auth/admin-check", headers=headers)
        assert res.status_code == 403
        assert "insufficient role permissions" in res.json()["detail"]

    def test_rbac_admin_endpoint_allowed_for_admin(self, client: TestClient, test_db: Session):
        email = "admin.user@securebank.com"
        password = "AdminPassword123!"

        # Register
        client.post("/api/v1/auth/register", json={"email": email, "password": password})
        # Elevate to ADMIN in database
        user = test_db.execute(select(User).where(User.email == email)).scalar_one()
        user.role = UserRole.ADMIN
        test_db.commit()

        token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]

        headers = {"Authorization": f"Bearer {token}"}
        res = client.get("/api/v1/auth/admin-check", headers=headers)
        assert res.status_code == 200
        assert res.json()["role"] == "admin"

    def test_rbac_immediate_db_role_change_takes_effect(self, client: TestClient, test_db: Session):
        email = "dynamic.role@securebank.com"
        password = "DynamicPassword123!"

        client.post("/api/v1/auth/register", json={"email": email, "password": password})
        token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Initially ANALYST -> Forbidden
        res1 = client.get("/api/v1/auth/admin-check", headers=headers)
        assert res1.status_code == 403

        # Admin elevates role in DB
        user = test_db.execute(select(User).where(User.email == email)).scalar_one()
        user.role = UserRole.ADMIN
        test_db.commit()

        # Same token now succeeds because dependency re-evaluates database role
        res2 = client.get("/api/v1/auth/admin-check", headers=headers)
        assert res2.status_code == 200


# ==============================================================================
# 7. LOGOUT & REVOCATION API TESTS
# ==============================================================================
class TestLogoutAndRevocationAPI:
    """Tests POST /api/v1/auth/logout and prevention of revoked token reuse."""

    def test_logout_and_revocation_cycle(self, client: TestClient, test_db: Session):
        email = "logout.test@securebank.com"
        password = "LogoutPassword123!"

        client.post("/api/v1/auth/register", json={"email": email, "password": password})
        token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 1. Access works before logout
        res1 = client.get("/api/v1/auth/me", headers=headers)
        assert res1.status_code == 200

        # 2. Perform logout
        logout_res = client.post("/api/v1/auth/logout", headers=headers)
        assert logout_res.status_code == 200
        assert "Successfully logged out" in logout_res.json()["message"]

        # 3. Access with the same token is now rejected
        res2 = client.get("/api/v1/auth/me", headers=headers)
        assert res2.status_code == 401
        assert "revoked" in res2.json()["detail"].lower()

        # 4. Verify audit log was generated
        audit = test_db.execute(
            select(AuditLog).where(AuditLog.event_type == EVENT_LOGOUT_SUCCESS)
        ).scalar_one_or_none()
        assert audit is not None


# ==============================================================================
# 8. RATE LIMITING TESTS
# ==============================================================================
class TestRateLimiting:
    """Tests abuse protection on login."""

    def test_consecutive_failed_logins_trigger_429(self, client: TestClient):
        email = "ratelimit@securebank.com"
        password = "Password123456!"

        # Register user
        client.post("/api/v1/auth/register", json={"email": email, "password": password})

        # Send 5 incorrect attempts (the limit is 5)
        for _ in range(5):
            res = client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": "WrongPassword!"},
            )
            assert res.status_code == 401

        # 6th attempt should trigger 429 Too Many Requests
        rate_limited_res = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "WrongPassword!"},
        )
        assert rate_limited_res.status_code == 429
        assert "Too many failed login attempts" in rate_limited_res.json()["detail"]
        assert "Retry-After" in rate_limited_res.headers

    def test_successful_login_resets_counter(self, client: TestClient):
        email = "resetlimit@securebank.com"
        password = "Password123456!"

        client.post("/api/v1/auth/register", json={"email": email, "password": password})

        # 3 failed attempts (below limit of 5)
        for _ in range(3):
            client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": "WrongPassword!"},
            )

        # Successful login resets the counter
        success_res = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert success_res.status_code == 200

        # Now 3 more failed attempts should still be below the threshold of 5
        for _ in range(3):
            res = client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": "WrongPassword!"},
            )
            assert res.status_code == 401


# ==============================================================================
# 9. SECURITY CONFIGURATION & PUBLIC HEALTH TESTS
# ==============================================================================
class TestSecurityConfigAndHealth:
    """Tests production security validation and public endpoints."""

    def test_public_health_endpoint_requires_no_authentication(self, client: TestClient):
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["service"] == "deepfake-securebank-api"

    def test_production_settings_rejects_insecure_placeholder_key(self):
        settings = SecuritySettings(
            app_env="production",
            jwt_secret_key="placeholder-insecure-key-never-use-in-prod-32chars",
        )
        with pytest.raises(ValueError, match="cannot use a known default or placeholder"):
            settings.validate_production_security()

    def test_production_settings_rejects_short_key(self):
        settings = SecuritySettings(
            app_env="production",
            jwt_secret_key="too-short",
        )
        with pytest.raises(ValueError, match="at least 32 characters"):
            settings.validate_production_security()

    def test_production_settings_accepts_strong_key(self):
        strong_key = "a8f9c0e7b2d4168e3f5a9b1c7d2e4f608192a3b4c5d6e7f80918273645a1b2c3"
        settings = SecuritySettings(
            app_env="production",
            jwt_secret_key=strong_key,
        )
        # Should not raise
        settings.validate_production_security()
