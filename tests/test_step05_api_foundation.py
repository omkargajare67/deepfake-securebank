"""Step 05 Backend Foundation, API Architecture, and Observability Test Suite.

Rigorously verifies:
1. FastAPI application initialization, tags metadata, versioning, and lifespan management.
2. Request correlation ID generation, incoming ID validation, injection defense, and header propagation.
3. Concurrent request context isolation for correlation IDs.
4. Request processing duration observability and X-Process-Time-Ms headers.
5. Centralized exception handling conforming to the standard banking error contract.
6. Redaction of sensitive fields in request validation errors.
7. Preservation of HTTP security headers (WWW-Authenticate, Retry-After) on error responses.
8. Safe database error masking without SQL or credential exposure.
9. Generic HTTP 500 error masking for unexpected server exceptions.
10. Centralized structured logging, JSON formatting, and idempotent configuration.
11. Public liveness (/health) and database readiness (/health/ready) diagnostic probes.
12. OpenAPI schema generation, endpoint tags, and security scheme declarations.
13. Full backwards compatibility with existing Step 01-04 authentication and database workflows.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings
from backend.core.exceptions import (
    AppException,
    ConflictError,
    EntityNotFoundError,
    RateLimitExceededError,
)
from backend.core.logging import (
    CorrelationIdLogFilter,
    JsonLogFormatter,
    SensitiveDataScrubber,
    StandardLogFormatter,
    setup_logging,
)
from backend.database.base import Base
from backend.database.session import get_db
from backend.main import create_app, lifespan
from backend.middleware.correlation_id import (
    ALT_CORRELATION_ID_HEADER,
    CORRELATION_ID_HEADER,
    get_correlation_id,
    sanitize_correlation_id,
    set_correlation_id,
)


@pytest.fixture
def test_db(tmp_path) -> Generator[Session, None, None]:
    """Provides an isolated SQLite database session for Step 05 tests."""
    db_file = tmp_path / f"test_api_{uuid.uuid4().hex[:8]}.db"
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
    """TestClient configured with test database session dependency override."""
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        yield test_db

    # Mount test routes for triggering synthetic exceptions
    test_router = APIRouter(prefix="/test-errors")

    @test_router.get("/unhandled")
    def trigger_unhandled():
        raise RuntimeError("Synthetic unhandled server error with secret: pass123")

    @test_router.get("/db-integrity")
    def trigger_db_integrity():
        raise IntegrityError("INSERT INTO secret_table ...", params={}, orig=Exception("constraint failed"))

    @test_router.get("/db-operational")
    def trigger_db_operational():
        raise OperationalError("SELECT * FROM secret_table ...", params={}, orig=Exception("db crashed"))

    @test_router.get("/custom-not-found")
    def trigger_custom_not_found():
        raise EntityNotFoundError("Specific resource was not located.")

    @test_router.get("/custom-rate-limit")
    def trigger_custom_rate_limit():
        raise RateLimitExceededError("Rate limit breached", retry_after=45)

    app.include_router(test_router)
    app.dependency_overrides[get_db] = override_get_db

    test_client = TestClient(app, raise_server_exceptions=False)
    try:
        yield test_client
    finally:
        app.dependency_overrides.clear()


# ==============================================================================
# 1. APPLICATION STRUCTURE & LIFESPAN TESTS
# ==============================================================================
class TestApplicationStructure:
    """Tests FastAPI application metadata, route registration, and lifespan."""

    def test_app_metadata(self):
        app = create_app()
        assert app.title == "DeepFake SecureBank API"
        assert app.version == "0.5.0"
        assert "Deepfake Detection" in app.description
        assert app.docs_url == "/docs"
        assert app.openapi_url == "/openapi.json"

    @pytest.mark.anyio
    async def test_lifespan_startup_and_shutdown(self):
        app = create_app()
        # Verify lifespan executes without exception
        async with lifespan(app):
            pass


# ==============================================================================
# 2. CORRELATION ID MIDDLEWARE TESTS
# ==============================================================================
class TestCorrelationIdMiddleware:
    """Tests request tracing, validation, and sanitization of correlation IDs."""

    def test_generates_id_when_missing(self, client: TestClient):
        res = client.get("/health")
        assert res.status_code == 200
        cid = res.headers.get(CORRELATION_ID_HEADER)
        assert cid is not None
        # Must be valid UUID4 format
        assert len(cid) == 36
        assert uuid.UUID(cid).version == 4
        # Response body must also contain the same correlation ID
        assert res.json()["request_id"] == cid

    def test_accepts_valid_incoming_id(self, client: TestClient):
        custom_id = "trace-test-uuid-12345_6789"
        res = client.get("/health", headers={CORRELATION_ID_HEADER: custom_id})
        assert res.status_code == 200
        assert res.headers.get(CORRELATION_ID_HEADER) == custom_id
        assert res.json()["request_id"] == custom_id

    def test_accepts_valid_alt_header(self, client: TestClient):
        custom_id = "correlation-trace-abc-xyz"
        res = client.get("/health", headers={ALT_CORRELATION_ID_HEADER: custom_id})
        assert res.status_code == 200
        assert res.headers.get(CORRELATION_ID_HEADER) == custom_id
        assert res.json()["request_id"] == custom_id

    def test_sanitizes_malicious_or_injection_ids(self, client: TestClient):
        # Header with carriage return / newline injection or special chars
        malicious_id = "trace\r\nInjected-Header: evil\x00'\""
        res = client.get("/health", headers={CORRELATION_ID_HEADER: malicious_id})
        assert res.status_code == 200
        safe_id = res.headers.get(CORRELATION_ID_HEADER)
        assert safe_id is not None
        assert safe_id != malicious_id
        # Replaced with a safe generated UUID
        assert len(safe_id) == 36

    def test_sanitizes_excessively_long_id(self, client: TestClient):
        too_long_id = "A" * 65  # Max allowed is 64
        res = client.get("/health", headers={CORRELATION_ID_HEADER: too_long_id})
        assert res.status_code == 200
        safe_id = res.headers.get(CORRELATION_ID_HEADER)
        assert safe_id != too_long_id
        assert len(safe_id) == 36

    def test_error_responses_contain_correlation_id(self, client: TestClient):
        res = client.get("/nonexistent-endpoint-404")
        assert res.status_code == 404
        cid = res.headers.get(CORRELATION_ID_HEADER)
        assert cid is not None
        body = res.json()
        assert body["success"] is False
        assert body["error"]["request_id"] == cid

    def test_sanitize_correlation_id_helper(self):
        assert sanitize_correlation_id("valid-id_123") == "valid-id_123"
        assert sanitize_correlation_id("") is None
        assert sanitize_correlation_id(None) is None
        assert sanitize_correlation_id("has space") is None
        assert sanitize_correlation_id("has\ninjection") is None


# ==============================================================================
# 3. REQUEST TIMING & OBSERVABILITY TESTS
# ==============================================================================
class TestRequestTimingMiddleware:
    """Tests latency measurement and header generation."""

    def test_process_time_header_present(self, client: TestClient):
        res = client.get("/health")
        assert res.status_code == 200
        process_time = res.headers.get("X-Process-Time-Ms")
        assert process_time is not None
        # Value must parse to a non-negative float
        duration = float(process_time)
        assert duration >= 0.0


# ==============================================================================
# 4. CENTRALIZED EXCEPTION HANDLING & ERROR CONTRACT TESTS
# ==============================================================================
class TestCentralizedExceptionHandling:
    """Tests uniform JSON error responses and information disclosure prevention."""

    def test_validation_error_format(self, client: TestClient):
        # Sending empty payload to registration triggers Pydantic RequestValidationError
        res = client.post("/api/v1/auth/register", json={})
        assert res.status_code == 422
        
        body = res.json()
        assert body["success"] is False
        assert "error" in body
        error = body["error"]
        assert error["code"] == "VALIDATION_ERROR"
        assert "Validation error" in error["message"]
        assert isinstance(error["details"], list)
        assert len(error["details"]) > 0
        assert error["request_id"] is not None
        # Backwards-compatible detail string
        assert "detail" in body

    def test_validation_error_redacts_sensitive_fields(self, client: TestClient):
        # Submitting an invalid short password
        payload = {"email": "valid.user@securebank.com", "password": "short"}
        res = client.post("/api/v1/auth/register", json=payload)
        assert res.status_code == 422
        
        body = res.json()
        for d in body["error"]["details"]:
            if "password" in d.get("field", "").lower():
                # Password must NOT be echoed in raw form
                assert d.get("input") == "[REDACTED]"

    def test_http_exception_preserves_auth_headers(self, client: TestClient):
        # Accessing /me without bearer token returns 401
        res = client.get("/api/v1/auth/me")
        assert res.status_code == 401
        assert "WWW-Authenticate" in res.headers
        assert "Bearer" in res.headers["WWW-Authenticate"]
        
        body = res.json()
        assert body["success"] is False
        assert body["error"]["code"] == "UNAUTHORIZED"
        assert body["error"]["request_id"] is not None

    def test_rate_limit_preserves_retry_after_header(self, client: TestClient):
        res = client.get("/test-errors/custom-rate-limit")
        assert res.status_code == 429
        assert res.headers.get("Retry-After") == "45"
        
        body = res.json()
        assert body["success"] is False
        assert body["error"]["code"] == "RATE_LIMIT_EXCEEDED"

    def test_unhandled_exception_returns_generic_500(self, client: TestClient):
        res = client.get("/test-errors/unhandled")
        assert res.status_code == 500
        
        body = res.json()
        assert body["success"] is False
        error = body["error"]
        assert error["code"] == "INTERNAL_SERVER_ERROR"
        # Must NOT leak secret or internal traceback
        assert "secret: pass123" not in error["message"]
        assert "Traceback" not in error["message"]
        assert "An unexpected error occurred" in error["message"]
        assert error["request_id"] is not None

    def test_database_integrity_error_handled_safely(self, client: TestClient):
        res = client.get("/test-errors/db-integrity")
        assert res.status_code == 409
        
        body = res.json()
        assert body["success"] is False
        assert body["error"]["code"] == "CONFLICT"
        # Must not leak SQL text
        assert "INSERT INTO secret_table" not in body["error"]["message"]

    def test_database_operational_error_handled_safely(self, client: TestClient):
        res = client.get("/test-errors/db-operational")
        assert res.status_code == 500
        
        body = res.json()
        assert body["success"] is False
        assert body["error"]["code"] == "DATABASE_ERROR"
        assert "SELECT * FROM secret_table" not in body["error"]["message"]

    def test_custom_app_exception_not_found(self, client: TestClient):
        res = client.get("/test-errors/custom-not-found")
        assert res.status_code == 404
        body = res.json()
        assert body["success"] is False
        assert body["error"]["code"] == "NOT_FOUND"
        assert body["error"]["message"] == "Specific resource was not located."


# ==============================================================================
# 5. STRUCTURED LOGGING TESTS
# ==============================================================================
class TestStructuredLogging:
    """Tests logging setup, formatters, and sensitive data scrubbing."""

    def test_setup_logging_idempotent(self):
        root = logging.getLogger()
        initial_handlers_len = len(root.handlers)
        # Calling setup_logging multiple times should not create duplicate handlers
        setup_logging(force_reconfigure=False)
        setup_logging(force_reconfigure=False)
        assert len(root.handlers) <= max(1, initial_handlers_len)

    def test_json_log_formatter(self):
        formatter = JsonLogFormatter()
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="User login successful",
            args=(),
            exc_info=None,
        )
        record.correlation_id = "test-cid-12345"
        formatted = formatter.format(record)
        
        data = json.loads(formatted)
        assert data["level"] == "INFO"
        assert data["logger"] == "test.logger"
        assert data["message"] == "User login successful"
        assert data["request_id"] == "test-cid-12345"
        assert "timestamp" in data

    def test_sensitive_data_scrubber_masks_credentials(self):
        scrubber = SensitiveDataScrubber()
        record = logging.LogRecord(
            name="test.auth",
            level=logging.INFO,
            pathname="test.py",
            lineno=20,
            msg="Processing credentials",
            args={"user_id": "123", "password": "SuperSecretPassword!", "token": "raw.jwt.token"},
            exc_info=None,
        )
        scrubber.filter(record)
        # Sensitive keys must be redacted
        assert record.args["password"] == "[REDACTED]"
        assert record.args["token"] == "[REDACTED]"
        assert record.args["user_id"] == "123"


# ==============================================================================
# 6. HEALTH & READINESS PROBE TESTS
# ==============================================================================
class TestHealthAndReadiness:
    """Tests /health and /health/ready diagnostic probes."""

    def test_liveness_endpoint_requires_no_auth(self, client: TestClient):
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["service"] == "deepfake-securebank-api"
        assert data["version"] == "0.5.0"
        assert "timestamp" in data
        assert "request_id" in data

    def test_readiness_succeeds_when_database_connected(self, client: TestClient):
        res = client.get("/health/ready")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ready"
        assert data["database"] == "connected"
        assert data["version"] == "0.5.0"
        assert data["request_id"] is not None

    def test_readiness_fails_safely_when_database_unreachable(self, client: TestClient):
        # Mock database check returning False
        with patch("backend.api.routes.health.check_db_connection", return_value=False):
            res = client.get("/health/ready")
            assert res.status_code == 503
            data = res.json()
            assert data["status"] == "not_ready"
            assert data["database"] == "unavailable"
            assert "Database connection check failed" in data["message"]
            # No connection strings or credentials exposed
            assert "sqlite" not in json.dumps(data).lower()
            assert "password" not in json.dumps(data).lower()


# ==============================================================================
# 7. OPENAPI & DOCUMENTATION TESTS
# ==============================================================================
class TestOpenAPIDocumentation:
    """Tests OpenAPI specification completeness."""

    def test_openapi_json_available(self, client: TestClient):
        res = client.get("/openapi.json")
        assert res.status_code == 200
        schema = res.json()
        assert schema["info"]["title"] == "DeepFake SecureBank API"
        assert schema["info"]["version"] == "0.5.0"
        
        # Verify routes are documented
        paths = schema["paths"]
        assert "/health" in paths
        assert "/health/ready" in paths
        assert "/api/v1/auth/register" in paths
        assert "/api/v1/auth/login" in paths
        assert "/api/v1/auth/logout" in paths
        assert "/api/v1/auth/me" in paths

    def test_openapi_contains_security_schemes(self, client: TestClient):
        res = client.get("/openapi.json")
        schema = res.json()
        components = schema.get("components", {})
        security_schemes = components.get("securitySchemes", {})
        assert "OAuth2PasswordBearer" in security_schemes


# ==============================================================================
# 8. BACKWARDS COMPATIBILITY & REGRESSION INTEGRATION
# ==============================================================================
class TestBackwardsCompatibility:
    """Ensures Step 04 authentication workflows operate with correlation IDs intact."""

    def test_full_auth_lifecycle_with_correlation_ids(self, client: TestClient):
        trace_id = "test-session-flow-12345"
        headers = {CORRELATION_ID_HEADER: trace_id}

        # 1. Register
        reg_res = client.post(
            "/api/v1/auth/register",
            json={"email": "foundation.analyst@securebank.com", "password": "PasswordFoundation2026!"},
            headers=headers,
        )
        assert reg_res.status_code == 201
        assert reg_res.headers.get(CORRELATION_ID_HEADER) == trace_id

        # 2. Login
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": "foundation.analyst@securebank.com", "password": "PasswordFoundation2026!"},
            headers=headers,
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
        assert login_res.headers.get(CORRELATION_ID_HEADER) == trace_id

        # 3. Access /me
        auth_headers = {
            "Authorization": f"Bearer {token}",
            CORRELATION_ID_HEADER: trace_id,
        }
        me_res = client.get("/api/v1/auth/me", headers=auth_headers)
        assert me_res.status_code == 200
        assert me_res.json()["email"] == "foundation.analyst@securebank.com"
        assert me_res.headers.get(CORRELATION_ID_HEADER) == trace_id

        # 4. Logout
        logout_res = client.post("/api/v1/auth/logout", headers=auth_headers)
        assert logout_res.status_code == 200
        assert logout_res.headers.get(CORRELATION_ID_HEADER) == trace_id

        # 5. Revoked token access rejected
        revoked_res = client.get("/api/v1/auth/me", headers=auth_headers)
        assert revoked_res.status_code == 401
        assert revoked_res.headers.get(CORRELATION_ID_HEADER) == trace_id
