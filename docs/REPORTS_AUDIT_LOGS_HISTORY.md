# Step 17: Reports, Audit Logs, and History

## Overview

Step 17 provides read-only, RBAC-scoped APIs for querying authentication decision history, verification session history, sanitized append-only audit logs, and structured JSON authentication assessment reports built strictly from persisted database and audit records.

## Implemented Components

- **Schemas:** [`backend/schemas/reports.py`](file:///D:/EDI/backend/schemas/reports.py)
- **Service Layer:** [`backend/services/reports.py`](file:///D:/EDI/backend/services/reports.py) (`ReportsAndHistoryService`)
- **API Routes:** [`backend/api/routes/reports.py`](file:///D:/EDI/backend/api/routes/reports.py) (mounted under `/api/v1` in [`backend/main.py`](file:///D:/EDI/backend/main.py))
- **Tests:** [`tests/test_step17_reports_history.py`](file:///D:/EDI/tests/test_step17_reports_history.py)

## API Endpoints

### 1. Decision History
- `GET /api/v1/decisions`
- Query parameters: `session_id`, `decision_status` (`APPROVED`, `REJECTED`, `ABSTAIN`, `REVIEW_REQUIRED`, `STEP_UP_REQUIRED`), `start_date`, `end_date`, `skip` (`>= 0`), `limit` (`1..100`).
- Enforces ownership/RBAC (`admin`, `officer`, `auditor` see all; `analyst` sees only owned sessions' decisions), validates date ranges (`start_date <= end_date`, span `<= 365` days), and returns deterministic newest-first ordering (`created_at DESC, id DESC`).

### 2. Verification Session History
- `GET /api/v1/sessions/{session_id}/history`
- Returns session lifecycle timestamps/status, media asset counts and types (without `storage_key`, `original_filename`, or filesystem paths), per-modality `evidence_availability`, persisted `AnalysisResult` summaries, `AuthenticationDecision` summaries, and sanitized `AuditLog` events.
- Enforces session ownership/RBAC and records `UNAUTHORIZED_RESOURCE_ACCESS` with `resource_reference=str(session_id)` on denied access.

### 3. Audit-Log Access
- `GET /api/v1/audit-logs`
- Query parameters: `resource_reference`, `event_type`, `start_date`, `end_date`, `skip`, `limit` (`1..100`).
- Append-only retrieval; never modifies or deletes `AuditLog` entries.
- Redacts sensitive keys (`storage_key`, `password`, `token`, `otp`, `secret`, `authorization`, `raw_audio`, `frames`, `file_path`, `local_path`, `original_filename`) via `sanitize_audit_details` and recursive key scrubbing.
- Emits a non-recursive `AUDIT_HISTORY_ACCESSED` audit entry after the read query completes.

### 4. Structured Authentication Assessment Report
- `GET /api/v1/sessions/{session_id}/report`
- Generates a structured JSON assessment report strictly from already-persisted `VerificationSession`, `MediaAsset`, `AnalysisResult`, `AuthenticationDecision`, and `AuditLog` records.
- Does **not** re-run AI inference or mutate/overwrite existing decisions or analyses.
- Preserves `ABSTAIN`, `REVIEW_REQUIRED`, `STEP_UP_REQUIRED`, `APPROVED`, or `REJECTED` verbatim, or returns `NO_DECISION_AVAILABLE` if no persisted decision exists.
- Labels experimental, uncalibrated, and non-production-approved evidence explicitly in `is_experimental`, `is_calibrated`, `is_production_approved`, `limitations`, and `disclaimer`.
- Records `AUTHENTICATION_REPORT_GENERATED` with `resource_reference=str(session_id)`.

## Limitations
- Reports are JSON-only (no PDF export library is configured in the environment).
- Underlying AI modality and fusion outputs remain experimental and uncalibrated; reports do not independently guarantee identity or absence of fraud.
