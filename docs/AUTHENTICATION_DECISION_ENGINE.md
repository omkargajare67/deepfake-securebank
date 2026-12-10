# DeepFake SecureBank — Authentication Decision Engine

**Document Version:** 1.0.0  
**Status:** Completed Policy & Abstention Subsystem (Step 16)  
**Scope:** Evidence Validation, Calibration & Approval Guards, Abstention Policy, Audit Logging, and FastAPI Integration.

---

## 1. Executive Summary & Mandatory Safety Policy

Step 16 implements the Authentication Decision Engine (`ai/decision/` and `backend/services/decision.py`, `backend/api/routes/decision.py`).

> **MANDATORY SAFETY NOTICE:**  
> Because current Video, Audio, Facial Liveness, Behavioural, and Fusion outputs are **experimental, uncalibrated, and not production-approved**, this engine operates strictly as a **policy evaluation and abstention subsystem**. Automated `APPROVED` and `REJECTED` outcomes are disabled for uncalibrated/experimental evidence; the system defaults to `ABSTAIN`, `REVIEW_REQUIRED`, or `STEP_UP_REQUIRED`.

---

## 2. Architecture & Modules

- [`ai/decision/schemas.py`](../ai/decision/schemas.py): `DecisionStatus` (`APPROVED`, `REJECTED`, `ABSTAIN`, `REVIEW_REQUIRED`, `STEP_UP_REQUIRED`), `SafeNextAction`, `EvidenceQuality`, `DecisionPolicyConfig`, `EvidenceItem`, `EvidenceValidationResult`, `AuthenticationDecisionAssessment`.
- [`ai/decision/validator.py`](../ai/decision/validator.py): `EvidenceValidator` — validates session match, `completed` status, non-`INCONCLUSIVE` class, freshness (`max_evidence_age_seconds=900s`), finite score bounds `[0, 1]`, multimodal consensus (`min_valid_modalities=2`, `min_coverage_ratio=0.50`), and calibration/approval flags (`is_synthetic=False`, `is_experimental=False`, `is_calibrated=True`, `is_production_approved=True`).
- [`ai/decision/engine.py`](../ai/decision/engine.py): `AuthenticationDecisionEngine` — deterministic policy evaluation and abstention engine.

---

## 3. Audit 3 Mitigations Applied in Step 16

- **`AUDIT-03-FUS-01`:** Never treats `AnalysisResult.risk_score` as a calibrated probability. Sets `AuthenticationDecision.risk_score = None` whenever evidence is uncalibrated or not production-approved.
- **`AUDIT-03-FUS-02`:** Enforces `min_valid_modalities = 2` and `min_coverage_ratio = 0.50` so partial single-modality fusion cannot satisfy multimodal consensus.
- **`AUDIT-03-INT-01`:** Passes `resource_reference=str(session_id)` on unauthorized decision access audit events and `resource_reference=str(decision.id)` on `AUTHENTICATION_DECISION_EVALUATED`.
- **`AUDIT-03-SEC-01`:** General endpoint rate limiting remains scheduled for Step 18 security hardening.

---

## 4. Decision Status Semantics & Persistence

| `DecisionStatus` | DB `DecisionOutcome` | Condition | `SafeNextAction` |
| :--- | :--- | :--- | :--- |
| `APPROVED` | `approve` | All production, calibration, freshness, and multimodal consensus checks pass AND `risk <= 0.25` | `none_finalized` |
| `REJECTED` | `reject` | All production, calibration, freshness, and multimodal consensus checks pass AND `risk >= 0.75` | `none_finalized` |
| `REVIEW_REQUIRED` | `manual_review` | Borderline calibrated risk OR elevated experimental signal (`prefer_review_on_elevated_experimental=True`) | `manual_human_review` |
| `STEP_UP_REQUIRED` | `manual_review` | Evidence untrusted/insufficient AND `step_up_available=True` | `independent_step_up_verification` |
| `ABSTAIN` | `manual_review` | Default safe abstention when evidence is missing, partial, stale, synthetic, experimental, or uncalibrated | `manual_human_review` |

---

## 5. API Endpoints (`/api/v1`)

| Method | Path | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/media/capabilities/decision` | Public | Safe decision engine capability & policy status |
| `POST` | `/api/v1/sessions/{session_id}/decision` | Owner or `admin`/`officer`/`auditor` | Evaluate session evidence and persist `AuthenticationDecision` |
| `GET` | `/api/v1/decisions/{decision_id}` | Owner or `admin`/`officer`/`auditor` | Retrieve persisted decision and its `AuditLog` snapshot |
| `GET` | `/api/v1/sessions/{session_id}/decisions` | Owner or `admin`/`officer`/`auditor` | List session decisions (`skip`, `limit` 1–100) |

---

## 6. Prerequisites Before Automated Production Decisions

1. Authorized real datasets acquired ($\le 10$ GiB each) and real-data models trained for Video, Audio, and Liveness.
2. Formal probability calibration (temperature/Platt/isotonic scaling) verified on held-out benchmarks (`is_calibrated=True`).
3. Empirical multimodal fusion calibration and security sign-off (`is_production_approved=True`).
