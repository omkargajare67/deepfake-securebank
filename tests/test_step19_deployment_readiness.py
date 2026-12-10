"""Deployment readiness and configuration validation tests for Step 19."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.config import get_settings, load_settings
from backend.main import create_app


class TestStep19ProductionConfigValidation:
    def test_production_rejects_debug_wildcard_cors_and_weak_secret(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APP_ENV", "production")
        monkeypatch.setenv("JWT_SECRET_KEY", "x" * 40 + "_aB9!kLmN2pQrStUvWxYz")
        monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com")

        # 1. Rejects DEBUG=true in production
        monkeypatch.setenv("DEBUG", "true")
        with pytest.raises(ValueError, match="DEBUG"):
            load_settings()

        # 2. Rejects wildcard CORS in production
        monkeypatch.setenv("DEBUG", "false")
        monkeypatch.setenv("ALLOWED_ORIGINS", "*")
        with pytest.raises(ValueError, match="CORS"):
            load_settings()

        # 3. Rejects placeholder secret in production
        monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com")
        monkeypatch.setenv("JWT_SECRET_KEY", "change-this-placeholder-to-32-chars-minimum")
        with pytest.raises(ValueError, match="placeholder"):
            load_settings()

        # 4. Valid production config succeeds
        monkeypatch.setenv("JWT_SECRET_KEY", "9fK2mP7qR4tV8wX1zB5cE3gH6jL0nQ2sU4yA7dF9hJ")
        settings = load_settings()
        assert settings.app_env == "production"
        assert settings.debug is False


class TestStep19HealthAndReadiness:
    def test_liveness_and_readiness_endpoints_safe(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APP_ENV", "test")
        get_settings.cache_clear()
        app = create_app()
        client = TestClient(app)

        r_live = client.get("/health")
        assert r_live.status_code == 200
        assert r_live.json()["status"] == "healthy"

        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200
        body = r_ready.json()
        assert body["status"] == "ready"
        assert body["database"] == "connected"
        assert body["capabilities"]["decision_engine"] == "ready"
        assert body["capabilities"]["experimental_only"] is True
        assert "sqlite://" not in r_ready.text
        assert "password" not in r_ready.text.lower()

        # Simulate DB failure -> 503 without leaking credentials
        monkeypatch.setattr(
            "backend.api.routes.health.check_db_connection",
            lambda engine=None: False,
        )
        r_fail = client.get("/health/ready")
        assert r_fail.status_code == 503
        assert r_fail.json()["status"] == "not_ready"
        assert r_fail.json()["database"] == "unavailable"
        get_settings.cache_clear()


class TestStep19DeploymentArtifactsStaticChecks:
    def test_container_and_dependency_files_present_and_safe(self) -> None:
        root = Path(__file__).resolve().parent.parent

        dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
        assert "USER securebank" in dockerfile
        assert '"--workers", "1"' in dockerfile
        assert "HEALTHCHECK" in dockerfile

        dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")
        for excluded in [".env", "datasets/", "models/", "storage/", "logs/", "tests/"]:
            assert excluded in dockerignore

        compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
        assert "JWT_SECRET_KEY" in compose
        assert "healthcheck:" in compose

        reqs = (root / "requirements.txt").read_text(encoding="utf-8")
        for pkg in ["fastapi", "uvicorn", "sqlalchemy", "alembic"]:
            assert pkg in reqs

        reqs_ml = (root / "requirements-ml.txt").read_text(encoding="utf-8")
        for pkg in ["numpy", "scipy", "scikit-learn", "joblib"]:
            assert pkg in reqs_ml

        env_ex = (root / ".env.example").read_text(encoding="utf-8")
        assert "RATE_LIMIT_INFERENCE_ATTEMPTS" in env_ex
        assert "change-this-insecure-placeholder" in env_ex
