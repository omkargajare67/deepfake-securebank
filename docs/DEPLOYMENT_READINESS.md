# Step 19: Deployment and Production Readiness Engineering

## Overview

This document describes the reproducible runtime environment, container configuration, secret validation, database lifecycle, health/readiness probes, process-local rate-limit topology, logging, and media-storage safeguards for the DeepFake SecureBank backend.

> **Important:** Preparing the backend for controlled deployment does **not** certify the AI models, liveness heuristics, or authentication decision outcomes for production biometric authentication. All AI modality and fusion models remain experimental, uncalibrated, and not production-approved.

---

## 1. Supported Environment & Dependencies

- **Supported Python:** Python `3.12` (verified on `3.12.10`, Windows 11, CPU-first, ~16 GB RAM).
- **Dependency Manifests:** [`requirements.txt`](file:///D:/EDI/requirements.txt) (core API/DB) and [`requirements-ml.txt`](file:///D:/EDI/requirements-ml.txt) (CPU-first ML & test runtime)
  - Core API & DB: `fastapi>=0.110.0`, `uvicorn[standard]>=0.29.0`, `sqlalchemy>=2.0.0`, `alembic>=1.13.0`, `pydantic>=2.6.0`, `pwdlib[argon2]>=0.2.0`, `pyjwt>=2.8.0`, `python-multipart>=0.0.9`, `python-dotenv>=1.0.0`.
  - CPU-First ML Runtime (`requirements-ml.txt`): `numpy>=1.26.0`, `scipy>=1.12.0`, `scikit-learn>=1.4.0`, `joblib>=1.3.0`, `httpx>=0.27.0`.
  - Optional/future drivers (`psycopg2-binary`, `asyncpg`, `opencv-python-headless`, `torch`, `mediapipe`) are documented in `requirements.txt` and not required for core API startup.
- **Local Setup (Windows PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements-ml.txt
  copy .env.example .env
  uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
  ```

---

## 2. Containerization (Static Configuration)

- **Files:** [`Dockerfile`](file:///D:/EDI/Dockerfile), [`.dockerignore`](file:///D:/EDI/.dockerignore), [`docker-compose.yml`](file:///D:/EDI/docker-compose.yml)
- **Design:**
  - Base image: `python:3.12-slim` (CPU-only, non-root user `securebank`).
  - `.dockerignore` excludes `.env`, `.git`, `tests/`, `datasets/`, `models/`, `storage/`, `logs/`, `*.db`, and virtual environments.
  - `Dockerfile` runs `uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1`.
  - `docker-compose.yml` configures `JWT_SECRET_KEY` via required environment substitution, mounts `./storage` and `./logs`, sets CPU/memory caps (`2.0` CPUs, `4G` RAM), and wires `/health/ready`.
- **Verification Limitation:** Docker CLI is not installed in this Windows development environment; container files were validated by static inspection and [`tests/test_step19_deployment_readiness.py`](file:///D:/EDI/tests/test_step19_deployment_readiness.py), and an actual image build was **not** executed.

---

## 3. Environment & Secret Configuration

- Template: [`.env.example`](file:///D:/EDI/.env.example) (placeholder values only; never commit `.env`).
- Startup validation (`SecuritySettings.validate_production_security` in [`backend/core/config.py`](file:///D:/EDI/backend/core/config.py)) enforces in `APP_ENV=production`:
  - `DEBUG` must be `false`.
  - `ALLOWED_ORIGINS` cannot contain wildcard `"*"`.
  - `JWT_SECRET_KEY` must be at least 32 characters and must not match known placeholder substrings (`change-this`, `placeholder`, `dev-insecure`, `secret`, `admin`, `123456`).

---

## 4. Database Deployment Readiness

- **Engine & Pooling ([`backend/database/session.py`](file:///D:/EDI/backend/database/session.py)):**
  - Local development: SQLite with `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL` (`timeout=30.0`).
  - PostgreSQL deployments: `pool_pre_ping=True`, `pool_size=10`, `max_overflow=20`, `pool_timeout=30`, `pool_recycle=1800`.
- **Migrations:** Alembic configuration is in [`alembic.ini`](file:///D:/EDI/alembic.ini) and `backend/database/alembic/`. Run `alembic upgrade head` prior to starting production containers; application startup does **not** silently drop or reset database tables.

---

## 5. Health & Readiness Endpoints

- **Liveness (`GET /health`):** Dependency-free check returning `200 OK` when the ASGI process is alive.
- **Readiness (`GET /health/ready`):** Checks relational DB connectivity (`check_db_connection`) and returns `503 Service Unavailable` if unreachable without leaking connection strings or stack traces. Reports non-blocking `capabilities` (`decision_engine: "ready"`, `reports_history: "ready"`, and safe artifact presence indicators for optional experimental models without running inference).

---

## 6. Rate-Limit Topology & Limitations

- `InMemoryRateLimiter` ([`backend/security/rate_limit.py`](file:///D:/EDI/backend/security/rate_limit.py)) is **process-local and in-memory**. Counters reset on process restart and are not shared across multiple workers or hosts.
- Consequently, [`Dockerfile`](file:///D:/EDI/Dockerfile) configures `--workers 1`. Multi-worker or multi-host horizontal scaling requires replacing or augmenting `InMemoryRateLimiter` with a centralized store (e.g., Redis) or upstream API gateway rate limiting.

---

## 7. Logging, Secret Handling, and Media Storage

- **Logging ([`backend/core/logging.py`](file:///D:/EDI/backend/core/logging.py)):** JSON formatting in production with correlation IDs and `scrub_sensitive_string` / `scrub_data_structure` masking bearer tokens, DB credentials, passwords, and keys. Operational logs are kept separate from append-only `AuditLog` records.
- **Media Storage:** Configurable via `MEDIA_STORAGE_ROOT` and `UPLOAD_TEMP_DIR`, enforcing Step 06/18 upload size, duration, extension, and path-traversal protections; raw `storage_key` and filesystem paths are never exposed in API responses or packaged in containers.
- **Shutdown:** FastAPI `lifespan` logs clean startup and shutdown events; single-worker Uvicorn handles graceful termination on `SIGTERM`/`SIGINT`.
