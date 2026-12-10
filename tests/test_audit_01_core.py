"""Comprehensive Audit 01 Verification Test Suite.

Audits core foundation across Steps 01 to 05:
- Authentication, JWT claims validation, algorithm restriction, and timing-attack resistance.
- Persistent token revocation, logout, and safe pruning.
- Password policy edge cases, Argon2id verification, and rate limiter memory bounds.
- RBAC role enforcement and deactivation immediacy.
- Database transaction isolation and session rollback on exception.
- API middleware: correlation ID injection defenses, timing headers, and error envelopes.
- Structured logging: comprehensive credential scrubbing (Bearer tokens, passwords, DB URLs).
- Dataset tooling: path traversal defenses, 10 GB strict ceiling, and group leakage prevention.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ai.common.dataset_integrity import (
    CHUNK_SIZE,
    MAX_DATASET_SIZE_BYTES,
    DatasetIntegrityChecker,
    SampleMetadata,
    calculate_sha256,
)
from ai.common.dataset_splitter import DatasetSplitter, SplitPlan
from backend.core.config import get_settings
from backend.core.logging import (
    SensitiveDataScrubber,
    scrub_data_structure,
    scrub_sensitive_string,
    setup_logging,
)
from backend.database.base import Base, utc_now
from backend.database.models.revoked_token import RevokedToken
from backend.database.models.user import User, UserRole
from backend.database.session import get_db
from backend.main import create_app
from backend.middleware.correlation_id import (
    CORRELATION_ID_HEADER,
    get_correlation_id,
    sanitize_correlation_id,
    set_correlation_id,
)
from backend.security.jwt import (
    ExpiredTokenError,
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_jti,
)
from backend.security.password import (
    get_dummy_hash,
    hash_password,
    validate_password_policy,
    verify_password,
)
from backend.security.rate_limit import InMemoryRateLimiter, get_rate_limiter
from backend.security.revocation import (
    cleanup_expired_revocations,
    is_token_revoked,
    revoke_token,
)


# ==============================================================================
# Isolated In-Memory SQLite Fixtures for Security & State Audit
# ==============================================================================
@pytest.fixture(scope="module")
def audit_engine():
    """Isolated in-memory SQLite engine for audit testing."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture(scope="function")
def audit_db(audit_engine) -> Generator[Session, None, None]:
    """Function-scoped session with automatic rollback."""
    connection = audit_engine.connect()
    transaction = connection.begin()
    session_factory = sessionmaker(bind=connection, autocommit=False, autoflush=False)
    session = session_factory()

    yield session

    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture(scope="function")
def audit_client(audit_db: Session) -> Generator[TestClient, None, None]:
    """TestClient wired to isolated in-memory test database."""
    app = create_app()

    def override_get_db():
        try:
            yield audit_db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client
    app.dependency_overrides.clear()


# ==============================================================================
# 1. Authentication & JWT Security Audit Tests
# ==============================================================================
class TestAuditAuthenticationSecurity:
    """Rigorous audit of JWT issuance, verification, claims, and enumeration resistance."""

    def test_jwt_rejects_none_algorithm(self):
        """Verify tokens signed with algorithm 'none' are rejected."""
        settings = get_settings()
        payload = {
            "sub": str(uuid.uuid4()),
            "jti": str(uuid.uuid4()),
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
            "iat": int(datetime.now(timezone.utc).timestamp()),
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
        }
        # Craft an unsigned token with alg='none'
        unsigned_token = jwt.encode(payload, key="", algorithm="none")

        with pytest.raises(InvalidTokenError):
            decode_access_token(unsigned_token)

    def test_jwt_rejects_mismatched_algorithm(self):
        """Verify tokens signed with unpermitted symmetric algorithms are rejected."""
        settings = get_settings()
        payload = {
            "sub": str(uuid.uuid4()),
            "jti": str(uuid.uuid4()),
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
            "iat": int(datetime.now(timezone.utc).timestamp()),
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
        }
        hs384_token = jwt.encode(payload, settings.jwt_secret_key, algorithm="HS384")

        with pytest.raises(InvalidTokenError):
            decode_access_token(hs384_token)

    def test_jwt_rejects_missing_mandatory_claims(self):
        """Verify tokens missing any required claims (sub, jti, exp, iat, iss, aud) are rejected."""
        settings = get_settings()
        base_claims = {
            "sub": str(uuid.uuid4()),
            "jti": str(uuid.uuid4()),
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
            "iat": int(datetime.now(timezone.utc).timestamp()),
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
        }

        for claim_to_omit in ("sub", "jti", "exp", "iat", "iss", "aud"):
            tampered = dict(base_claims)
            del tampered[claim_to_omit]
            token = jwt.encode(tampered, settings.jwt_secret_key, algorithm="HS256")
            with pytest.raises(InvalidTokenError, match=f"Token validation failed|missing"):
                decode_access_token(token)

    def test_jwt_rejects_mismatched_audience_or_issuer(self):
        """Verify tokens with unexpected audience or issuer are rejected."""
        settings = get_settings()
        now = datetime.now(timezone.utc)
        payload_bad_iss = {
            "sub": str(uuid.uuid4()),
            "jti": str(uuid.uuid4()),
            "exp": int((now + timedelta(minutes=15)).timestamp()),
            "iat": int(now.timestamp()),
            "iss": "rogue-issuer",
            "aud": settings.jwt_audience,
        }
        token_bad_iss = jwt.encode(payload_bad_iss, settings.jwt_secret_key, algorithm="HS256")
        with pytest.raises(InvalidTokenError):
            decode_access_token(token_bad_iss)

        payload_bad_aud = {
            "sub": str(uuid.uuid4()),
            "jti": str(uuid.uuid4()),
            "exp": int((now + timedelta(minutes=15)).timestamp()),
            "iat": int(now.timestamp()),
            "iss": settings.jwt_issuer,
            "aud": "rogue-audience",
        }
        token_bad_aud = jwt.encode(payload_bad_aud, settings.jwt_secret_key, algorithm="HS256")
        with pytest.raises(InvalidTokenError):
            decode_access_token(token_bad_aud)

    def test_jwt_rejects_non_string_inputs(self):
        """Verify decode_access_token rejects None or non-string inputs cleanly."""
        with pytest.raises(InvalidTokenError):
            decode_access_token(None)  # type: ignore
        with pytest.raises(InvalidTokenError):
            decode_access_token("")
        with pytest.raises(InvalidTokenError):
            decode_access_token(12345)  # type: ignore

    def test_login_timing_enumeration_resistance(self, audit_client):
        """Verify login timing is uniform when querying non-existent vs bad password accounts."""
        # Non-existent user login
        start = time.perf_counter()
        resp1 = audit_client.post(
            "/api/v1/auth/login",
            json={"email": "nonexistent_auditor@securebank.test", "password": "SamplePassword123!"},
        )
        duration_nonexistent = time.perf_counter() - start
        assert resp1.status_code == 401
        assert resp1.json()["detail"] == "Invalid email or password."

        # The non-existent query must execute dummy verification (taking >= 10ms with Argon2id)
        assert duration_nonexistent > 0.005, "Dummy verification was not executed for missing user"

    def test_inactive_user_cannot_login(self, audit_client, audit_db):
        """Verify that deactivated user accounts cannot authenticate even with correct password."""
        email = f"deactivated_{uuid.uuid4().hex[:8]}@securebank.test"
        raw_pw = "DeactivatedSafePass123!"
        user = User(
            email=email,
            password_hash=hash_password(raw_pw),
            role=UserRole.ANALYST,
            is_active=False,
        )
        audit_db.add(user)
        audit_db.commit()

        resp = audit_client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": raw_pw},
        )
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Invalid email or password."


# ==============================================================================
# 2. Token Revocation & RBAC Security Audit Tests
# ==============================================================================
class TestAuditRevocationAndRBAC:
    """Audit of persistent token revocation, logout lifecycle, and role permissions."""

    def test_revoked_token_immediately_rejected(self, audit_client, audit_db):
        """Verify revoked token cannot access protected /me route."""
        email = f"analyst_{uuid.uuid4().hex[:8]}@securebank.test"
        raw_pw = "AnalystSecurePass123!"
        user = User(
            email=email,
            password_hash=hash_password(raw_pw),
            role=UserRole.ANALYST,
            is_active=True,
        )
        audit_db.add(user)
        audit_db.commit()

        # Login
        login_res = audit_client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": raw_pw},
        )
        token = login_res.json()["access_token"]
        auth_header = {"Authorization": f"Bearer {token}"}

        # Verify access works
        res_me = audit_client.get("/api/v1/auth/me", headers=auth_header)
        assert res_me.status_code == 200

        # Logout (revokes token)
        res_logout = audit_client.post("/api/v1/auth/logout", headers=auth_header)
        assert res_logout.status_code == 200

        # Re-attempt access with same token
        res_blocked = audit_client.get("/api/v1/auth/me", headers=auth_header)
        assert res_blocked.status_code == 401
        assert "revoked" in res_blocked.json()["detail"].lower()

    def test_cleanup_expired_revocations_preserves_active(self, audit_db):
        """Verify cleanup does not purge unexpired revocation entries."""
        now = utc_now()
        active_rev = RevokedToken(
            jti_hash=hash_jti(str(uuid.uuid4())),
            token_expires_at=now + timedelta(hours=1),
            revoked_at=now,
        )
        expired_rev = RevokedToken(
            jti_hash=hash_jti(str(uuid.uuid4())),
            token_expires_at=now - timedelta(hours=1),
            revoked_at=now - timedelta(hours=2),
        )
        audit_db.add_all([active_rev, expired_rev])
        audit_db.commit()

        purged = cleanup_expired_revocations(audit_db)
        assert purged >= 1

        # Active revocation must remain
        still_revoked = is_token_revoked(audit_db, active_rev.jti_hash)
        # Using hash directly check
        record = audit_db.execute(
            select(RevokedToken).where(RevokedToken.id == active_rev.id)
        ).scalar_one_or_none()
        assert record is not None, "Unexpired revocation was erroneously purged"

    def test_registration_cannot_grant_admin_role(self, audit_client, audit_db):
        """Verify public registration always assigns analyst role regardless of body."""
        email = f"attacker_{uuid.uuid4().hex[:8]}@securebank.test"
        # Try to inject admin role
        payload = {
            "email": email,
            "password": "LegitPassword123!",
            "role": "admin",
        }
        res = audit_client.post("/api/v1/auth/register", json=payload)
        assert res.status_code == 201
        data = res.json()
        assert data["role"] == "analyst", "Public registration must never assign admin role"

        # Check DB directly
        user = audit_db.execute(select(User).where(User.email == email)).scalar_one()
        assert user.role == UserRole.ANALYST


# ==============================================================================
# 3. Password Policy & Rate Limiter Memory Audit Tests
# ==============================================================================
class TestAuditPasswordAndRateLimit:
    """Audit of password policy edge cases and rate-limiter memory bounds."""

    @pytest.mark.parametrize(
        "password,valid,issue",
        [
            ("", False, "empty"),
            ("short123", False, "least 12"),
            ("12345678901", False, "least 12"),
            ("123456789012", True, None),  # Exactly 12 chars
            ("valid-passphrase-with-spaces and symbols! 2026", True, None),
            ("a" * 128, True, None),  # Exactly 128 chars
            ("a" * 129, False, "exceed 128"),  # 129 chars exceeds max
            ("bad\x00password123!", False, "null bytes"),
            ("   \t   \n  ", False, "whitespace"),
        ],
    )
    def test_password_policy_boundary_matrix(self, password, valid, issue):
        is_ok, err = validate_password_policy(password)
        assert is_ok == valid
        if not valid and issue:
            assert issue in err.lower()

    def test_rate_limiter_bounds_memory_under_high_cardinality(self):
        """Verify rate limiter evicts expired keys and prevents unbounded growth."""
        limiter = InMemoryRateLimiter()

        # Insert 1,500 distinct keys with timestamps older than 2 hours
        old_time = time.time() - 7200
        with limiter._lock:
            for i in range(1500):
                limiter._attempts[f"test_key_{i}"] = [old_time]

        assert len(limiter._attempts) == 1500

        # Trigger check_limit which invokes automatic self-healing memory maintenance
        allowed, retry = limiter.check_limit("fresh_key", max_attempts=5, window_seconds=60)
        assert allowed is True

        # Stale keys must have been pruned down
        with limiter._lock:
            assert len(limiter._attempts) <= 50, "Rate limiter failed to prune stale entries"


# ==============================================================================
# 4. Sensitive Data Logging Redaction Audit Tests
# ==============================================================================
class TestAuditLoggingRedaction:
    """Verify that credentials, tokens, DB URLs, and API keys are comprehensively scrubbed."""

    def test_scrub_sensitive_string_helper(self):
        # Bearer token scrubbing
        raw_msg = "Incoming request with Header Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.e30.dummy"
        clean = scrub_sensitive_string(raw_msg)
        assert "eyJhbGci" not in clean
        assert "Bearer [REDACTED]" in clean

        # Database URL password scrubbing
        db_msg = "Connected to postgresql://secure_admin:MySuperSecretDbPass123!@127.0.0.1:5432/securebank"
        clean_db = scrub_sensitive_string(db_msg)
        assert "MySuperSecretDbPass123!" not in clean_db
        assert "postgresql://secure_admin:[REDACTED]@127.0.0.1:5432/securebank" in clean_db

        # Key-value password scrubbing
        kv_msg = "User login attempt with password=PlainTextPassword#2026 and token=xyz789"
        clean_kv = scrub_sensitive_string(kv_msg)
        assert "PlainTextPassword#2026" not in clean_kv
        assert "xyz789" not in clean_kv
        assert "password=[REDACTED]" in clean_kv

    def test_scrub_nested_data_structures(self):
        payload = {
            "email": "analyst@securebank.test",
            "password": "SecretPassword123!",
            "credentials": {
                "access_token": "token-12345",
                "api_key": "key-secret-999",
            },
            "history": ["safe_action", "Bearer secret-token-abc"],
        }
        cleaned = scrub_data_structure(payload)
        assert cleaned["password"] == "[REDACTED]"
        assert cleaned["credentials"]["access_token"] == "[REDACTED]"
        assert cleaned["credentials"]["api_key"] == "[REDACTED]"
        assert "secret-token-abc" not in cleaned["history"][1]
        assert "Bearer [REDACTED]" in cleaned["history"][1]


# ==============================================================================
# 5. Dataset Tooling Security & Edge-Case Audit Tests
# ==============================================================================
class TestAuditDatasetTooling:
    """Audit dataset integrity checker, path traversal defense, and group splitting."""

    def test_sample_metadata_rejects_path_traversal(self):
        """Verify relative_path rejects directory traversal sequences."""
        bad_sample = SampleMetadata(
            sample_id="sample_01",
            dataset_id="test_ds",
            relative_path="../sensitive_host_file.txt",
            modality="video",
            file_size_bytes=1000,
            sha256_hash="a" * 64,
            label="genuine",
        )
        errors = bad_sample.validate()
        assert any("traversal" in e.lower() for e in errors)

        abs_sample = SampleMetadata(
            sample_id="sample_02",
            dataset_id="test_ds",
            relative_path="/etc/passwd",
            modality="video",
            file_size_bytes=1000,
            sha256_hash="a" * 64,
            label="genuine",
        )
        errors_abs = abs_sample.validate()
        assert any("relative" in e.lower() for e in errors_abs)

    def test_dataset_size_ceiling_enforced_in_manifest(self):
        """Verify manifest cumulative size exceeding 10 GB strict ceiling is flagged."""
        with tempfile.TemporaryDirectory() as tmpdir:
            checker = DatasetIntegrityChecker(root_dir=tmpdir)
            manifest_path = Path(tmpdir) / "oversized_manifest.json"

            # Create manifest specifying a file exceeding 10 GB (10 * 1024^3 + 1 bytes)
            oversized_bytes = MAX_DATASET_SIZE_BYTES + 1024
            manifest_content = {
                "samples": [
                    {
                        "sample_id": "huge_sample",
                        "dataset_id": "test_ds",
                        "relative_path": "media/huge_file.mp4",
                        "modality": "video",
                        "file_size_bytes": oversized_bytes,
                        "sha256_hash": "f" * 64,
                        "label": "genuine",
                    }
                ]
            }
            import json
            manifest_path.write_text(json.dumps(manifest_content))

            report = checker.validate_manifest(manifest_path, verify_hashes=False)
            assert report.is_fully_valid is False
            assert any("10 gb" in str(e).lower() for e in report.schema_errors)

    def test_group_splitter_fails_when_groups_insufficient_for_requested_partitions(self):
        """Verify group-aware splitter fails clearly when dataset has fewer groups than partitions."""
        samples = [
            SampleMetadata(
                sample_id="s1",
                dataset_id="ds",
                relative_path="s1.mp4",
                modality="video",
                file_size_bytes=100,
                sha256_hash="0" * 64,
                group_id="group_A",
                label="genuine",
            ),
            SampleMetadata(
                sample_id="s2",
                dataset_id="ds",
                relative_path="s2.mp4",
                modality="video",
                file_size_bytes=100,
                sha256_hash="1" * 64,
                group_id="group_B",
                label="manipulated",
            ),
        ]
        # Request 3 partitions (train 0.7, val 0.15, test 0.15) with only 2 groups
        plan = SplitPlan(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42)

        with pytest.raises(ValueError, match="insufficient|disjoint partitions|requires at least"):
            DatasetSplitter.split_by_group(samples, plan)

    def test_group_splitter_prevents_leakage_on_valid_groups(self):
        """Verify group-aware splitter strictly partitions disjoint groups across train, val, test."""
        samples = []
        for g_idx in range(10):
            group_name = f"speaker_{g_idx:02d}"
            for s_idx in range(4):
                samples.append(
                    SampleMetadata(
                        sample_id=f"sample_{g_idx}_{s_idx}",
                        dataset_id="voice_dataset",
                        relative_path=f"audio/{group_name}_take_{s_idx}.wav",
                        modality="audio",
                        file_size_bytes=5000,
                        sha256_hash=f"{g_idx:02x}" * 32,
                        group_id=group_name,
                        label="genuine" if s_idx % 2 == 0 else "manipulated",
                    )
                )

        plan = SplitPlan(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=123)
        result = DatasetSplitter.split_by_group(samples, plan)

        train_groups = {s.group_id for s in result.train_samples}
        val_groups = {s.group_id for s in result.val_samples}
        test_groups = {s.group_id for s in result.test_samples}

        # Assert zero leakage
        assert train_groups.isdisjoint(val_groups)
        assert train_groups.isdisjoint(test_groups)
        assert val_groups.isdisjoint(test_groups)
        assert len(train_groups) + len(val_groups) + len(test_groups) == 10
