# DeepFake SecureBank — API Architecture Specification

**Document Version:** 1.0.0  
**Status:** Completed (Step 05)  
**Security & Reliability Standard:** Banking API Architecture  
**Framework:** FastAPI 0.142+ / Starlette / Uvicorn / Pydantic v2 / SQLAlchemy 2.x

---

## 1. System Overview & Package Layout

DeepFake SecureBank provides a modular, reliable, and observable ASGI application structured to decouple HTTP concerns, security enforcement, database persistence, and future multimodal AI inference:

```
backend/
├── main.py                 # Canonical ASGI application entrypoint & lifespan factory
├── core/                   # Core platform configuration, logging, and error handling
│   ├── config.py           # Typed environment settings & production secret validation
│   ├── logging.py          # Structured JSON / Text logging with correlation ID filters
│   └── exceptions.py       # Centralized error handlers & domain exception hierarchy
├── middleware/             # HTTP middleware pipeline
│   ├── correlation_id.py   # Request tracing & X-Request-ID propagation
│   └── timing.py           # Request latency profiling & X-Process-Time-Ms headers
├── api/                    # API route controllers
│   └── routes/
│       ├── health.py       # Public liveness (/health) and database readiness (/health/ready)
│       ├── auth.py         # Registration, login, token revocation, profile, and RBAC
│       ├── media.py        # Video/audio upload, metadata inspection, listing, and deletion
│       └── video_analysis.py # Video deepfake inference, result retrieval, and session listing
├── services/               # Core application and infrastructure services
│   ├── storage.py          # StorageBackend contract and sandboxed LocalStorageBackend
│   ├── media_probe.py      # Magic-byte validation, sandboxed FFprobe, metadata extraction
│   ├── media_upload.py     # Streaming upload ingestion, chunking, and compensation
│   └── video_inference.py  # Video analysis lifecycle orchestration and persistence
├── schemas/                # Pydantic v2 validation contracts
│   ├── auth.py             # User credentials, JWT tokens, and profile responses
│   ├── media.py            # Media metadata, asset envelopes, and capability responses
│   ├── video_inference.py  # Inference predictions, model capabilities, and list responses
│   └── common.py           # Standard success envelopes (APIResponse) and error payloads
├── security/               # Cryptographic and authentication services
│   ├── password.py         # Memory-hard Argon2id hashing & password policy
│   ├── jwt.py              # HMAC-SHA256 token issuance & claim verification
│   ├── revocation.py       # Persistent database-backed token revocation
│   ├── dependencies.py     # FastAPI auth & dynamic RBAC dependencies
│   ├── rate_limit.py       # Sliding-window abuse limiter
│   └── audit.py            # High-assurance security event auditing
└── database/               # Relational persistence & migrations
    ├── base.py             # Declarative base & UTC timezone decorators
    ├── session.py          # Configurable engine & thread-safe sessionmakers
    ├── models/             # Core domain entities (users, KYC sessions, media assets, etc.)
    └── alembic/            # Versioned database migration history (001, 002, 003)
```

---

## 2. Middleware Architecture & Execution Ordering

The middleware stack is registered in an intentional, nested sequence to ensure security and observability invariants across all execution paths:

```
[Incoming HTTP Request]
          │
          ▼
┌────────────────────────────────────────────────────────┐
│ 1. CorrelationIdMiddleware (Outermost)                 │
│    - Extracts or generates X-Request-ID (UUID4)        │
│    - Sanitizes against injection attacks               │
│    - Binds ID to contextvars.ContextVar for isolation  │
└────────────────────────────────────────────────────────┘
          │
          ▼
┌────────────────────────────────────────────────────────┐
│ 2. RequestTimingMiddleware                             │
│    - Starts high-resolution monotonic timer (perf_counter)
│    - Calculates processing duration in milliseconds   │
│    - Emits sanitized access log with request_id        │
│    - Attaches X-Process-Time-Ms to outgoing response   │
└────────────────────────────────────────────────────────┘
          │
          ▼
┌────────────────────────────────────────────────────────┐
│ 3. CORSMiddleware (Innermost)                          │
│    - Enforces configured ALLOWED_ORIGINS whitelist     │
│    - Prevents wildcard origins with credentialed flows │
│    - Handles HTTP OPTIONS pre-flight checks            │
└────────────────────────────────────────────────────────┘
          │
          ▼
   [Route Handler / API Endpoint]
```

---

## 3. Standard API Response Contracts

### 3.1 Standard Success Envelope
General endpoints follow the standardized response contract defined in `backend.schemas.common.APIResponse`:

```json
{
  "success": true,
  "data": {
    "user_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "role": "analyst"
  },
  "message": "Operation completed successfully.",
  "request_id": "c58a5a2d-5b22-4219-84f6-04f2d52b42d6"
}
```

*Note:* Standard OAuth2 bearer token responses (`POST /api/v1/auth/login`) intentionally retain standard top-level fields (`access_token`, `token_type`, `expires_in`) to preserve standard OAuth2 client interoperability.

### 3.2 Standard Error Envelope
All framework validation errors, domain exceptions, database failures, and unhandled errors produce a uniform error structure defined in `backend.schemas.common.ErrorResponse`:

```json
{
  "success": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Validation error on field 'email': Invalid email address format",
    "details": [
      {
        "field": "email",
        "message": "Invalid email address format: invalid-user",
        "type": "value_error",
        "input": "invalid-user"
      }
    ],
    "request_id": "c58a5a2d-5b22-4219-84f6-04f2d52b42d6"
  },
  "detail": "Validation error on field 'email': Invalid email address format"
}
```

---

## 4. Health, Liveness, and Readiness Diagnostics

DeepFake SecureBank differentiates between container liveness and infrastructure readiness:

| Endpoint | Probe Type | Purpose | Dependencies Checked | Failure Code |
| :--- | :--- | :--- | :--- | :--- |
| `GET /health` | Liveness | Verifies ASGI web process is running | None (in-memory) | N/A (200 OK) |
| `GET /health/ready` | Readiness | Verifies database connectivity | Relational database (`SELECT 1`) | 503 Service Unavailable |

*Security Rule:* Neither probe exposes internal connection strings, database credentials, or detailed SQL exception messages.

---

## 5. Video Deepfake Inference & Forensic APIs

Added in Step 09 (`backend/api/routes/video_analysis.py`), these endpoints provide biometric video authenticity analysis:

| Method | Endpoint | Auth | Purpose | Primary Responses |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/media/capabilities/video-model` | Public | Discloses model availability, version, and approval status | 200 OK |
| `POST` | `/api/v1/media/{asset_id}/analyze/video` | JWT | Executes forensic analysis on stored video asset | 200 OK, 400, 403, 503 |
| `GET` | `/api/v1/video-analyses/{analysis_id}` | JWT | Retrieves stored forensic analysis result (IDOR-protected) | 200 OK, 403, 404 |
| `GET` | `/api/v1/sessions/{session_id}/video-analyses` | JWT | Lists video analysis history for KYC session (paginated) | 200 OK, 403, 404 |

---

## 6. OpenAPI Specification & Interactive Documentation

* **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`
* **ReDoc Documentation:** `http://127.0.0.1:8000/redoc`
* **Raw OpenAPI Specification:** `http://127.0.0.1:8000/openapi.json`
* **Security Scheme:** Pre-configured with standard `OAuth2PasswordBearer` scheme allowing seamless interactive authorization testing in the Swagger UI.

---

## 6. Local Development & Server Execution

Start the local development server with auto-reload:
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Execute the full automated test suite:
```powershell
python -m pytest tests/ -v
```

---

## 7. Mandatory Dataset Limit (Engineering Policy)

> [!IMPORTANT]
> **Strict Limit: 10 GB Maximum Per Dataset**  
> No single dataset acquired in future steps (specifically Steps 07 and 10) may exceed 10 GB. This limit must be preserved across all configuration and preprocessing workflows.
