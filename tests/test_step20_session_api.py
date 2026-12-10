"""Backend regression tests for Step 20 minimal session create/list API endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings
from backend.database.base import Base
from backend.database.models.user import User, UserRole
from backend.database.session import get_db
from backend.main import create_app
from backend.security.jwt import create_access_token
from backend.security.password import hash_password
from backend.security.rate_limit import get_rate_limiter


@pytest.fixture
def isolated_session_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[Dict[str, object], None, None]:
    get_rate_limiter().clear_all()
    db_path = tmp_path / "test_step20_sessions.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    db = TestingSessionLocal()
    try:
        user_a = User(
            email="sess_a@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        user_b = User(
            email="sess_b@securebank.test",
            password_hash=hash_password("SecurePass123!"),
            role=UserRole.ANALYST,
            is_active=True,
        )
        db.add_all([user_a, user_b])
        db.commit()
        db.refresh(user_a)
        db.refresh(user_b)

        tok_a, _, _ = create_access_token(subject=str(user_a.id), custom_claims={"role": "analyst"})
        tok_b, _, _ = create_access_token(subject=str(user_b.id), custom_claims={"role": "analyst"})
        yield {"client": client, "tok_a": tok_a, "tok_b": tok_b}
    finally:
        get_rate_limiter().clear_all()
        db.close()
        app.dependency_overrides.clear()
        get_settings.cache_clear()


def test_session_create_and_rbac_list(isolated_session_env: Dict[str, object]) -> None:
    client: TestClient = isolated_session_env["client"]  # type: ignore[assignment]
    tok_a: str = isolated_session_env["tok_a"]  # type: ignore[assignment]
    tok_b: str = isolated_session_env["tok_b"]  # type: ignore[assignment]

    assert client.post("/api/v1/sessions", json={}).status_code == 401

    r_create = client.post(
        "/api/v1/sessions",
        json={"verification_type": "video_kyc", "session_reference": "KYC-UI-001"},
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert r_create.status_code == 201
    assert r_create.json()["data"]["session_reference"] == "KYC-UI-001"

    r_list_a = client.get("/api/v1/sessions", headers={"Authorization": f"Bearer {tok_a}"})
    assert r_list_a.status_code == 200
    assert r_list_a.json()["data"]["total"] == 1

    r_list_b = client.get("/api/v1/sessions", headers={"Authorization": f"Bearer {tok_b}"})
    assert r_list_b.status_code == 200
    assert r_list_b.json()["data"]["total"] == 0
