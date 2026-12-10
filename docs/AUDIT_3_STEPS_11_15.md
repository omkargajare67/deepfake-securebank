# DEEPFAKE SECUREBANK — AUDIT 3 OF 4: AI MODALITIES & MULTIMODAL FUSION (STEPS 11–15)

**Audit Scope:** Steps 11 through 15  
**Audit Milestone:** Audit 3 of 4 (Steps 11–15 Checkpoint)  
**Verdict:** **PASS WITH FINDINGS** *(Does not imply production readiness, real-world accuracy, or probability calibration)*  
**Audit Date:** 2026-12-04  
**Environment:** Windows 11, Python 3.12.10, Pytest 9.1.1, SQLite 3, FastAPI

---

## 1. Audit Scope & Methodology

This audit independently inspected the implementation, schemas, services, routes, persistence models, configuration, documentation, and test suites for:
- **Step 11:** Audio Deepfake Model Training Pipeline (`ai/audio/preprocessing/`, `ai/audio/training/`, `ai/audio/evaluation/`, `scripts/train_audio_model.py`)
- **Step 12:** Audio Inference and Evaluation API (`ai/audio/inference/`, `ai/audio/evaluation/dataset_evaluator.py`, `backend/schemas/audio_inference.py`, `backend/services/audio_inference.py`, `backend/api/routes/audio_analysis.py`)
- **Step 13:** Facial Liveness Detection (`ai/liveness/`, `backend/schemas/liveness.py`, `backend/services/liveness.py`, `backend/api/routes/liveness.py`)
- **Step 14:** Behavioural Signal Analysis (`ai/behaviour/`, `backend/schemas/behaviour.py`, `backend/services/behaviour.py`, `backend/api/routes/behaviour.py`)
- **Step 15:** Multimodal Intelligence and Risk Engine (`ai/fusion/`, `backend/schemas/fusion.py`, `backend/services/fusion.py`, `backend/api/routes/fusion.py`)

**Verification Epistemics:**
- **Verified by Code Inspection:** Static review of source modules, ORM models, route definitions, and error handlers.
- **Verified by Test Execution:** Execution of focused Steps 11–15 tests (`75 passed`) and the full regression suite (`435 passed`).
- **Not Verifiable in Current Environment:** Real-world deepfake/spoof/presentation-attack/fraud detection accuracy, cross-dataset generalization, and probability calibration (no authorized real datasets or production-approved model weights exist locally).

---

## 2. Repository & Test Baseline

- **Git Status:** Uncommitted working tree with Steps 01–15 implemented; no GitHub remote, commit, or push configured.
- **Focused Steps 11–15 Suite:** `75 passed, 1 warning in 23.56s`
- **Full Regression Suite:** `435 passed, 2 warnings in 48.71s`

---

## 3. Findings Register (By Severity)

| ID | Severity | Step | Component & Evidence | Finding Description | Recommended Remediation |
|---|---|---|---|---|---|
| **AUDIT-03-SEC-01** | **Medium** | Steps 12–15 | `backend/api/routes/audio_analysis.py`, `liveness.py`, `behaviour.py`, `fusion.py`; `backend/security/rate_limit.py` | **Missing Rate Limiting on Inference & Evaluation Endpoints:** Rate limiting is enforced on `/auth/login` and `/auth/register`, but not on `POST /analyze/audio`, `POST /audio-evaluations`, `POST /analyze/liveness`, `POST /analyze/behaviour`, or `POST /analyze/fusion`. Repeated requests could cause CPU contention on the 16 GB host. | Add a per-user/IP sliding-window rate limiter dependency for inference and evaluation routes. |
| **AUDIT-03-INT-01** | **Medium** | Cross-Step (12–15) | `backend/services/behaviour.py` (`_collect_sanitized_session_events`, L121–133); `backend/services/audio_inference.py` (L132); `liveness.py` (L125); `fusion.py` (L147) | **`AuditLog.resource_reference` Omitted on Unauthorized Access Events:** `BehaviourBackendService` queries `AuditLog.resource_reference == str(session.id)`, but modality services call `record_auth_audit_event(...)` without setting `resource_reference=str(session.id)` (embedding `session_id` only in `details`). Those unauthorized-attempt audit events are therefore missed by the behavioural audit-log query. | Pass `resource_reference=str(session.id)` in all session/asset `record_auth_audit_event` calls across Steps 12–15. |
| **AUDIT-03-FUS-01** | **Medium** | Step 15 | `backend/services/fusion.py` (L171–186); `backend/database/models/analysis_result.py` (L109) | **Uncalibrated `risk_score` Stored in `AnalysisResult.risk_score`:** `FusionBackendService` persists `risk_score = round(indicator * 100.0, 2)` with `fake_probability=None`, while the ORM column comment describes `risk_score` as `"Calibrated modality risk score [0.0, 100.0]"`. Step 16 could misinterpret an uncalibrated indicator as calibrated if it does not check `details_json["is_calibrated"]`. | Ensure Step 16 (and any consumers) explicitly check `details_json["is_calibrated"]` before relying on `risk_score`, or store `risk_score=None` when `is_calibrated=False`. |
| **AUDIT-03-FUS-02** | **Medium** | Step 15 | `ai/fusion/schemas.py` (`FusionConfig.min_valid_modalities = 1`); `ai/fusion/engine.py` (L62–88) | **Single-Modality Fusion Permitted (`min_valid_modalities = 1`):** When only 1 biometric modality (e.g., Video, Audio, or Liveness) is valid, weight renormalization scales its effective weight to `1.0` and returns `experimental_assessment_available`. Although `data_quality_status="partial"` and `coverage_ratio=0.25` are returned, consumers ignoring `data_quality_status` could mistake a single-modality score for multimodal consensus. | Consider requiring `min_valid_modalities >= 2` for multimodal consensus in production policy, or having Step 16 enforce minimum `coverage_ratio`. |
| **AUDIT-03-LIV-01** | **Medium** | Step 13 | `ai/liveness/face_quality.py` (`_detect_components_in_frame`, L43–55) | **YCbCr Skin-Chrominance Fragility:** Because `cv2` and `mediapipe` are not installed, face detection uses fixed YCbCr thresholds (`cb in [77, 127]`, `cr in [133, 173]`). Warm-toned backgrounds, wood/beige walls, or non-standard lighting can produce false face detections or `MULTIPLE_FACES`/`NO_FACE` outcomes. | Introduce a structural face detector (e.g., `mediapipe` or `opencv` Haar/DNN) once dependencies are approved, and calibrate on real PAD benchmarks. |
| **AUDIT-03-FUS-03** | **Low** | Step 15 | `ai/fusion/schemas.py` (`FusionConfig.weights`: `video=0.35`, `liveness=0.20`, `behaviour=0.10`) | **Correlated Video/Liveness Channel & Non-Comparable Behavioural Scale:** Video Deepfake and Facial Liveness both inspect the same video capture (`0.55` combined weight), and Behavioural timing/burst scores measure operational pacing rather than media manipulation. | Documented as experimental priors; replace with empirically learned fusion/calibration on real multimodal data before production. |
| **AUDIT-03-BEH-01** | **Low** | Step 14 | `ai/behaviour/scorer.py` (`BehaviourScorer.score`, L38–78) | **Heuristic False Positives Under Normal Concurrency/Retries:** Parallel video+audio uploads or transient mobile connectivity drops can trigger `max_burst_events >= 5` or `failure_ratio > 0.25`. | Tune thresholds on real anonymized session telemetry before any non-experimental use. |
| **AUDIT-03-AUD-01** | **Low** | Step 12 | `backend/services/audio_inference.py` (`evaluate_registered_dataset`, L369) | **Hardcoded Default Audio Dataset Root Fallback:** `d_root = Path("datasets/raw/audio")` is not yet configurable via `SecuritySettings`. | Add `audio_dataset_root` to `SecuritySettings` in `backend/core/config.py`. |
| **AUDIT-03-DATA-01** | **Informational** | Steps 11–15 | `datasets/raw/`, `models/audio/`, `models/liveness/` | **No Real Datasets or Calibrated Models Present:** All Steps 11–15 models/baselines are synthetic or experimental; real-world accuracy is unverified. | Acquire authorized datasets (e.g., ASVspoof 2019 LA $\le 10$ GiB) and perform real training + calibration prior to production approval. |

---

## 4. Step-by-Step Verification Summary

### 4.1 Steps 11 & 12 — Audio Training & Inference API
- **Verified by Code Inspection & Test Execution:**
  - `AudioFeatureExtractor` (`ai/audio/preprocessing/feature_extractor.py`): deterministic LFCC (120-dim) and Log-Mel extraction; rejects empty, NaN/Inf, invalid sample rates, and corrupt payloads; pads very short clips; never modifies source audio.
  - `AudioDatasetLoader`: enforces `MAX_DATASET_SIZE_BYTES = 10,737,418,240`, path containment, canonical labels (`genuine -> 0`, `spoof -> 1`), and `verify_speaker_disjointness`.
  - `AudioDeepfakeClassifier.validate_and_load`: verifies path containment, required files, config/feature_config compatibility, and SHA-256 checksum **before** `joblib.load()`.
  - `AudioModelManager`: caches by `(name, version, checksum_sha256, allow_experimental)` and invalidates stale cache entries when weights change. Rejects synthetic/unapproved models when `allow_experimental=False`.
  - Backend endpoints enforce auth, ownership/RBAC, safe error envelopes, and privileged-only `/audio-evaluations` with `^[a-zA-Z0-9_\-]+$` manifest ID validation.
  - **Baseline Status:** Software pipeline only; no real-data-trained audio model exists.

### 4.2 Step 13 — Facial Liveness Detection
- **Verified by Code Inspection & Test Execution:**
  - Reuses `VideoFrameExtractor` with `allow_cache=False` (no retained frames on disk; `gc.collect()` cleanup).
  - Enforces bounded sampling (`2–32` frames) and `max_video_duration_seconds`.
  - Handles `no_face`, `multiple_faces`, `tiny_face`, `blurry`, `poor_lighting`, `inconsistent`, empty, and corrupt videos safely without fabricating a score (`INCONCLUSIVE`, `liveness_score=None`).
  - No face identity recognition or face embeddings are implemented or persisted.
  - Optional `LivenessModelLoader` does not imply a trained model exists; experimental heuristic outputs are marked `is_experimental=True`, `is_calibrated=False`, `is_production_approved=False`.

### 4.3 Step 14 — Behavioural Signal Analysis
- **Verified by Code Inspection & Test Execution:**
  - Collects only server-side metadata (`VerificationSession`, `MediaAsset`, `AnalysisResult` excluding `BEHAVIOUR`, and session-scoped `AuditLog` timestamps/outcomes); zero keystrokes, passwords, OTPs, or PII.
  - Bounded (`max_events=500`), deterministic sorting of out-of-order events, safe handling of malformed events, and `INCONCLUSIVE` when `< 2` valid events exist.
  - Server ignores client-supplied scores/sensitive fields (`extra="ignore"`) and enforces IDOR/RBAC.

### 4.4 Step 15 — Multimodal Fusion & Specific Risk Questions
1. **`min_valid_modalities = 1`:** Yes, a single valid biometric modality (Video `0.35`, Audio `0.35`, or Liveness `0.20`) produces `experimental_assessment_available`, clearly labeled `data_quality_status = "partial"` and `coverage_ratio = 0.25`. Only Behaviour alone (`0.10 < min_active_weight=0.20`) abstains. *(Tracked in `AUDIT-03-FUS-02`.)*
2. **`risk_score = indicator * 100` alongside `fake_probability=None`:** Yes, there is a medium risk if Step 16 reads `AnalysisResult.risk_score` without checking `details_json["is_calibrated"]`. *(Tracked in `AUDIT-03-FUS-01`.)*
3. **Weight renormalization:** Weights are renormalized solely across valid modalities (`eff_w = cfg_w / active_weight_sum`). Missing evidence is surfaced via `coverage_ratio`, `data_quality_status`, and per-modality `availability`, though callers looking only at the scalar score must still inspect `coverage_ratio`.
4. **Video & Liveness independence:** Not fully independent—both inspect the same video file. Their combined default weight (`0.55`) is documented as an experimental prior. *(Tracked in `AUDIT-03-FUS-03`.)*
5. **Behavioural vs deepfake comparability:** They measure materially different phenomena (session pacing vs media manipulation); linear combination is an experimental placeholder only. *(Tracked in `AUDIT-03-FUS-03`.)*
6. **Indirect impact of failed/missing modalities:** Verified by code inspection and tests (`test_missing_modalities_never_treated_as_fraud_and_renormalized`, `test_failed_and_inconclusive_modalities_excluded_with_reasons`): missing/failed/inconclusive modalities are excluded with `effective_weight = 0.0` and never imputed as `0.0` or `1.0`.
7. **API & documentation consistency:** Endpoints, schemas, and `docs/MULTIMODAL_FUSION_RISK_ENGINE.md` match the implementation.

---

## 5. Cross-Step Integration, Security & Persistence

- **Enums & `AnalysisResult` Isolation:** `AnalysisType.VIDEO`, `AUDIO`, `LIVENESS`, `BEHAVIOUR`, and `MULTIMODAL` are cleanly separated; fusion reads latest per-modality rows without mutating or overwriting prior modality records.
- **Transactions & Rollback:** All four backend services (`audio_inference`, `liveness`, `behaviour`, `fusion`) wrap `db.commit()` with `db.rollback()` on failure (verified by unit tests).
- **Pagination & IDOR:** All session listing endpoints clamp `limit` to `[1, 100]` and `skip >= 0`, enforce ownership or `ADMIN`/`OFFICER`/`AUDITOR` roles, and return sanitized error envelopes without filesystem paths.

---

## 6. Test Execution Results

| Command | Scope | Result | Warnings | Duration |
|---|---|---|---|---|
| `pytest tests/test_step11_audio_training.py tests/test_step12_audio_inference.py tests/test_step13_facial_liveness.py tests/test_step14_behavioural.py tests/test_step15_multimodal_fusion.py -v` | Steps 11–15 Focused | **75 passed, 0 failed** | 1 (`StarletteDeprecationWarning` for `httpx`) | 23.56s |
| `pytest` | Full Suite (Steps 01–15, Audits 1–2) | **435 passed, 0 failed** | 2 (`StarletteDeprecationWarning`, Step 08 `ConvergenceWarning`) | 48.71s |

---

## 7. Verified Strengths

1. Strong defense-in-depth across Steps 11–15: SHA-256 pre-load verification, path containment, IDOR checks, sanitized error envelopes, and server-side-only score computation.
2. Consistent experimental/calibration governance: every subsystem explicitly flags `is_experimental=True`, `is_calibrated=False`, and `is_production_approved=False`.
3. Clean abstention (`INCONCLUSIVE`) and non-imputation of missing/failed/inconclusive modalities in Liveness, Behaviour, and Fusion.
4. Zero regressions across all 435 automated tests.

---

## 8. Overall Audit Verdict & Step 16 Readiness

- **Verdict:** **PASS WITH FINDINGS** (0 Critical, 0 High, 5 Medium, 3 Low, 1 Informational).
- **Step 16 Readiness:** **READY WITH CONDITIONS.** Step 16 (Authentication Decision Engine) may proceed, provided it:
  1. Explicitly checks `is_calibrated`, `is_production_approved`, `data_quality_status`, and `coverage_ratio` rather than treating `AnalysisResult.risk_score` as a calibrated fraud probability (`AUDIT-03-FUS-01`, `AUDIT-03-FUS-02`).
  2. Addresses `AUDIT-03-SEC-01` (endpoint rate limiting) and `AUDIT-03-INT-01` (`resource_reference` in audit events) before production hardening (Step 18).
