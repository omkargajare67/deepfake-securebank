# DeepFake SecureBank — Behavioural Signal Analysis

**Document Version:** 1.0.0  
**Status:** Completed Experimental Baseline (Step 14)  
**Scope:** Privacy-Minimized Session Activity Feature Extraction, Explainable Rule-Based Scoring, and FastAPI Persistence.

---

## 1. Executive Summary & Privacy Principles

Step 14 implements a privacy-conscious behavioural signal analysis subsystem under `ai/behaviour/` and integrates it into the FastAPI backend.

> **PRIVACY & LIMITATIONS NOTICE:**  
> This subsystem collects **no** keystrokes, mouse traces, screen recordings, passwords, OTPs, form contents, or persistent behavioural biometric profiles. It computes aggregate session-level timing and outcome features exclusively from existing server-side database records. All outputs are **experimental, uncalibrated heuristic signals** (`is_experimental=true`, `is_calibrated=false`, `is_production_approved=false`) and do not prove fraud or impersonation.

---

## 2. Authorized Data Sources & Feature Derivations

All features are derived strictly from existing server-side entities scoped to the target `VerificationSession` (bounded to `max_events = 500`):

1. **Session Duration (`session_duration_seconds`)**
   - **Source:** `VerificationSession.created_at`, `completed_at`, and bounded session event timestamps.
   - **Transformation:** Elapsed seconds $\ge 0$ between earliest and latest session event.
   - **Interpretation:** Ultra-short sessions ($< 1.0\text{s}$ across $\ge 3$ events) suggest automated scripted submission.
   - **Limitations / False Positives:** Fast pre-recorded legitimate client uploads.
2. **Inter-Event Timing (`mean_interval_seconds`, `min_interval_seconds`, `std_interval_seconds`)**
   - **Source:** Sorted timestamps across `VerificationSession`, `MediaAsset`, `AnalysisResult` (excluding prior behaviour records), and session-scoped `AuditLog` entries (`resource_reference == str(session_id)`).
   - **Transformation:** Consecutive positive time deltas $\Delta t_i$.
   - **Limitations / False Positives:** Concurrent legitimate video/audio uploads.
3. **Burst Activity (`max_burst_events`)**
   - **Source:** Sliding $2.0\text{s}$ window over sorted event timestamps.
   - **Transformation:** Maximum event count within any $2.0\text{s}$ window; triggers contribution at $\ge 5$ events.
   - **Limitations / False Positives:** Parallel API calls from responsive clients.
4. **Failure & Retry Ratios (`failed_event_count`, `failure_ratio`, `failed_media_count`)**
   - **Source:** `AuditLog.outcome`, `MediaAsset.processing_status == FAILED`, `AnalysisResult.status == FAILED`.
   - **Transformation:** `failed_event_count / events_analyzed`.
   - **Limitations / False Positives:** Poor network connectivity or accidental invalid uploads.

*Note: Audio-visual speech synchrony and client-side kinematic telemetry are not collected in the current backend and are documented as future optional extensions requiring explicit consent and schemas.*

---

## 3. Scoring Method & Result Contract

`BehaviourScorer` (`experimental_rules_v1`) produces:
- `INCONCLUSIVE` (`behaviour_score = null`) when `events_analyzed < 2` or events are malformed.
- `ANOMALOUS` when uncalibrated `behaviour_score >= 0.60`.
- `NORMAL` when `behaviour_score <= 0.35`.
- `INCONCLUSIVE` in `(0.35, 0.60)`.

Every response includes `features_used`, per-feature `feature_explanations`, `is_experimental=true`, `is_calibrated=false`, `is_production_approved=false`, and an explicit disclaimer.

---

## 4. API Endpoints (`/api/v1`)

| Method | Path | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/media/capabilities/behaviour` | Public | Safe capability status |
| `POST` | `/api/v1/sessions/{session_id}/analyze/behaviour` | Owner or `admin`/`officer`/`auditor` | Compute and persist session behavioural assessment (`AnalysisType.BEHAVIOUR`) |
| `GET` | `/api/v1/behaviour-analyses/{analysis_id}` | Owner or `admin`/`officer`/`auditor` | Retrieve persisted behavioural analysis |
| `GET` | `/api/v1/sessions/{session_id}/behaviour-analyses` | Owner or `admin`/`officer`/`auditor` | List session behavioural analyses (`skip`, `limit` 1–100) |

---

## 5. Security & Authorization Controls

- **Server-Side Computation Only:** Client-supplied scores, features, or sensitive fields are ignored (`extra="ignore"`).
- **IDOR & RBAC:** Session ownership and `ADMIN`/`OFFICER`/`AUDITOR` roles are enforced with `AuditLog` recording on unauthorized attempts.
- **Database Integrity:** Uses `AnalysisResult` (`AnalysisType.BEHAVIOUR`, `fake_probability=None`) with transaction rollback on commit errors.

---

## 6. Running Synthetic Tests

```powershell
# Focused Step 14 tests (synthetic event fixtures only):
pytest tests/test_step14_behavioural.py -v

# Full regression suite:
pytest
```
