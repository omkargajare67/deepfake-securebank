# Step 20: Frontend and Final Integration

## Overview

The DeepFake SecureBank frontend is a React + TypeScript + Vite single-page application located in [`frontend/`](file:///D:/EDI/frontend/package.json). It integrates with the FastAPI backend (`/api/v1/*`, `/health`, `/health/ready`) and accurately surfaces experimental/uncalibrated AI disclaimers, abstention-first policy decisions, and record-conflict warnings.

> **Important:** Completing the frontend integration does **not** certify the AI models, liveness heuristics, or authentication outcomes for production biometric authentication.

---

## 1. Setup & Local Startup

### Backend (Single-Worker)
Because `InMemoryRateLimiter` is process-local and not shared across multiple workers or hosts, run Uvicorn with a single worker (`--workers 1`):
```powershell
alembic upgrade head
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Frontend
```powershell
cd D:\EDI\frontend
copy .env.example .env
npm install
npm run dev
```
- Environment configuration: [`frontend/.env.example`](file:///D:/EDI/frontend/.env.example) (`VITE_API_BASE_URL=http://127.0.0.1:8000`). Never place backend secrets in `VITE_*` variables.

---

## 2. Implemented Screens & Architecture

- **API Client ([`client.ts`](file:///D:/EDI/frontend/src/api/client.ts)):** Centralized fetch wrapper attaching Bearer JWT tokens, supporting JSON and `multipart/form-data`, handling `401`, `403`, `404`, `422`, `429` (`Retry-After`), and `5xx` without exposing stack traces.
- **Auth Context ([`AuthContext.tsx`](file:///D:/EDI/frontend/src/context/AuthContext.tsx)) & [`ProtectedRoute.tsx`](file:///D:/EDI/frontend/src/components/ProtectedRoute.tsx):** Manages sessionStorage token, `/api/v1/auth/me`, and `/api/v1/auth/logout`.
- **Screens:**
  1. `LoginPage` (`/login`) — Sign-in and analyst registration.
  2. `DashboardPage` (`/`) — `/health`, `/health/ready` (DB readiness + capability flags), recent sessions, recent decisions.
  3. `NewSessionPage` (`/sessions/new`) — Creates a verification session via `POST /api/v1/sessions`.
  4. `SessionWorkflowPage` (`/sessions/:sessionId`) — Validates uploads against `/api/v1/media/capabilities`, submits video/audio, triggers modality & fusion analyses, evaluates policy decisions, and displays experimental/uncalibrated/abstention states clearly.
  5. `DecisionsPage` (`/decisions`) — Paginated decision history with status filtering.
  6. `SessionReportPage` (`/sessions/:sessionId/report`) — Persisted session report, modality evidence, `INCONCLUSIVE_RECORD_CONFLICT` alerts, and scoped audit events.
  7. `ErrorPage` — Safe 403/404 handling.

---

## 3. Known Limitations

- Frontend tests (`vitest`) use mocked `fetch` responses; live end-to-end browser automation (Playwright/Cypress) against a running backend server was not executed in this environment.
- Docker image build was not verified locally because Docker CLI is unavailable.
- Rate limiting remains process-local (`--workers 1`).
- AI modality and fusion models remain experimental, uncalibrated, and not production-approved.
