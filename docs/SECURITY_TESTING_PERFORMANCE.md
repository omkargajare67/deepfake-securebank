# Step 18: Security, Testing, and Performance Hardening

## Overview

Step 18 addresses the security, integrity, and governance findings from Audit 3 (`docs/AUDIT_3_STEPS_11_15.md`), hardens Step 17 decision-snapshot consistency and audit-log authorization, and establishes bounded resource controls and regression tests.

> **Important:** Passing automated tests on synthetic fixtures does **not** certify real-world deepfake/fraud detection accuracy, probability calibration, or production readiness.

---

## 1. Audit 3 Remediations

### A. Rate Limiting (`AUDIT-03-SEC-01`)
- **Implementation:** [`backend/security/rate_limit.py`](file:///D:/EDI/backend/security/rate_limit.py) (`InMemoryRateLimiter.check_and_record`, `rate_limit_inference`, `rate_limit_evaluation`, `rate_limit_decision`, `rate_limit_reports`) and validated settings in [`backend/core/config.py`](file:///D:/EDI/backend/core/config.py).
- **Protected Endpoints:**
  - Inference (`rate_limit_inference`, default `30 / 60s`): `POST /api/v1/media/{asset_id}/analyze/video`, `/analyze/audio`, `/analyze/liveness`, `POST /api/v1/sessions/{session_id}/analyze/behaviour`, `/analyze/fusion`.
  - Evaluation (`rate_limit_evaluation`, default `5 / 300s`): `POST /api/v1/audio-evaluations`.
  - Decisions (`rate_limit_decision`, default `30 / 60s`): `POST /api/v1/sessions/{session_id}/decision`.
  - Reports & History (`rate_limit_reports`, default `60 / 60s`): `GET /api/v1/decisions`, `GET /api/v1/sessions/{session_id}/history`, `GET /api/v1/audit-logs`, `GET /api/v1/sessions/{session_id}/report`.
- **Behavior:** Per-user keys (`{bucket}:user:{user_id}`) isolate authenticated users from one another, with IP fallback (`{bucket}:ip:{ip}`) if unauthenticated; exceeded limits return `429 Too Many Requests` with a `Retry-After` header. Credentials, headers, and raw media are never logged.
- **Limitations:** Counters are **in-memory and process-local**; they reset on process restart and do not synchronize across multiple worker processes or hosts. Distributed deployments require a shared store (e.g., Redis) or upstream API gateway rate limiting (Step 19+).

### B. Audit-Event Linkage (`AUDIT-03-INT-01`)
- Updated `record_auth_audit_event(...)` calls across [`backend/services/audio_inference.py`](file:///D:/EDI/backend/services/audio_inference.py), [`backend/services/liveness.py`](file:///D:/EDI/backend/services/liveness.py), [`backend/services/behaviour.py`](file:///D:/EDI/backend/services/behaviour.py), and [`backend/services/fusion.py`](file:///D:/EDI/backend/services/fusion.py) to populate `resource_reference=str(session.id)` (or `dataset_id` for dataset evaluation) on session-scoped unauthorized access and fusion computation events without altering historical audit records.

### C. Fusion Risk-Score Semantics (`AUDIT-03-FUS-01`)
- [`backend/services/fusion.py`](file:///D:/EDI/backend/services/fusion.py) now persists `AnalysisResult.risk_score = None` whenever `is_calibrated=False` (experimental uncalibrated fusion).
- [`backend/database/models/analysis_result.py`](file:///D:/EDI/backend/database/models/analysis_result.py) column comments and [`backend/schemas/fusion.py`](file:///D:/EDI/backend/schemas/fusion.py) descriptions clarify that `aggregate_risk_indicator` is an uncalibrated experimental indicator, not a fraud probability, and legacy rows must be checked via `details_json['is_calibrated']`.

### D. Fusion Minimum Evidence & Consensus (`AUDIT-03-FUS-02`)
- [`backend/schemas/fusion.py`](file:///D:/EDI/backend/schemas/fusion.py) (`FusionAnalysisRequest`) defaults `min_valid_modalities` to `2` so single-modality requests abstain with `inconclusive_insufficient_evidence` by default.
- [`ai/fusion/schemas.py`](file:///D:/EDI/ai/fusion/schemas.py) and [`ai/fusion/engine.py`](file:///D:/EDI/ai/fusion/engine.py) track `is_multimodal_consensus` (`True` only when `valid_count >= 2` and `coverage_ratio >= 0.50`) and explicitly label exploratory single-modality runs as partial and non-consensus.

### E. Facial Liveness Input Bounds & Limitations (`AUDIT-03-LIV-01`)
- [`ai/liveness/face_quality.py`](file:///D:/EDI/ai/liveness/face_quality.py) validates frame tensor shape, minimum dimensions (`>= 8x8`), channel count (`3`), and finiteness (`np.isfinite`), bounds evaluation to at most `64` frames and `50` connected components per frame, and converts invalid/non-finite inputs to `DECODE_FAILED` (`INCONCLUSIVE`, never fraud).
- **Known Limitation:** YCbCr skin-chrominance thresholds remain sensitive to warm-toned backgrounds, lighting, and skin-tone variation; this heuristic is experimental only and not production anti-spoofing.

---

## 2. Step 17 Report & Audit Integrity Hardening

- **Decision-Snapshot Consistency:** [`backend/services/reports.py`](file:///D:/EDI/backend/services/reports.py) checks whether the linked `AUTHENTICATION_DECISION_EVALUATED` audit snapshot conflicts with the authoritative persisted `AuthenticationDecision.decision` outcome (`approve`, `reject`, `manual_review`). On conflict, `generate_session_report` returns `report_status="INCONCLUSIVE_RECORD_CONFLICT"` with `DECISION_SNAPSHOT_CONFLICT` and `risk_score_100=None` without mutating either record.
- **Audit-Log Authorization:** Non-privileged `analyst` users cannot retrieve another user's audit events by guessing `resource_reference`; queries are strictly scoped to `actor_user_id == current_user.id` or owned session/decision references.
- **Query & Resource Bounds:** `list_decision_history` uses SQL `.offset(skip).limit(limit)` when unfiltered by `decision_status` and caps filtered scans at `1000` rows; all list endpoints enforce `limit <= 100`.

---

## 3. Test & Verification Results (Synthetic Fixtures Only)

| Command | Scope | Result | Warnings | Duration |
|---|---|---|---|---|
| `pytest` (baseline before edits) | Steps 01–17, Audits 1–2 | **451 passed, 0 failed, 0 skipped** | 2 (`StarletteDeprecationWarning`, Step 08 `ConvergenceWarning`) | `54.01s` |
| `pytest tests/test_step18_security_performance.py -v` | Step 18 Focused | **8 passed, 0 failed, 0 skipped** | 1 (`StarletteDeprecationWarning`) | `7.81s` |
| `pytest tests/test_step12_... test_step18_... -v` | Steps 12–18 Regression | **67 passed, 0 failed, 0 skipped** | 1 (`StarletteDeprecationWarning`) | `20.55s` |
| `pytest` (full post-edit suite) | Full Suite (Steps 01–18, Audits 1–2) | **459 passed, 0 failed, 0 skipped** | 2 (`StarletteDeprecationWarning`, Step 08 `ConvergenceWarning`) | `62.08s` |

---

## 4. Remaining Risks & Deferred Work

- **No Real Datasets or Calibrated Models:** All AI models and fusion/liveness baselines remain synthetic or experimental; real-world accuracy and calibration are unverified.
- **Process-Local Rate Limiter:** Must be backed by Redis/API Gateway in multi-worker production (Step 19).
- **Liveness Detector:** Structural face detection (`opencv`/`mediapipe`) and PAD calibration remain deferred until approved dependencies and datasets are available.
- **Audit 4:** Scheduled only after Step 20.
