# DeepFake SecureBank — Multimodal Intelligence & Risk Engine

**Document Version:** 1.0.0  
**Status:** Completed Experimental Baseline (Step 15)  
**Scope:** Deterministic Weighted Multimodal Fusion, Modality Normalization, Abstention Logic, Explainability, and FastAPI Integration.

---

## 1. Executive Summary & Experimental Status

Step 15 implements the multimodal fusion subsystem under `ai/fusion/` and integrates it into the FastAPI backend (`backend/schemas/fusion.py`, `backend/services/fusion.py`, `backend/api/routes/fusion.py`). It consumes existing persisted `AnalysisResult` records for Video Deepfake, Audio Deepfake, Facial Liveness, and Behavioural Signal analyses without rerunning those models.

> **EXPERIMENTAL BASELINE NOTICE:**  
> Because no real-data-trained or calibrated models are deployed for the underlying modalities, this fusion engine operates strictly as an **experimental baseline** (`is_experimental=true`, `is_calibrated=false`, `is_production_approved=false`). The `aggregate_risk_indicator` is **not** a calibrated real-world fraud probability and **must not** be used to make automated authentication decisions.

---

## 2. Modality Input Schemas & Score Normalization

`ModalityNormalizer` (`ai/fusion/normalizer.py`) validates and maps each modality's persisted output into a uniform risk-direction indicator $\in [0.0, 1.0]$:

| Modality (`AnalysisType`) | Source Field | Raw Score Meaning | Normalized Risk Indicator |
| :--- | :--- | :--- | :--- |
| **Video** (`video`) | `fake_probability` | Probability of manipulation $[0, 1]$ | `fake_probability` |
| **Audio** (`audio`) | `fake_probability` | Probability of spoof $[0, 1]$ | `fake_probability` |
| **Liveness** (`liveness`) | `details_json["liveness_score"]` | Heuristic liveness $[0, 1]$ (higher = more live) | `1.0 - liveness_score` |
| **Behaviour** (`behaviour`) | `details_json["behaviour_score"]` | Heuristic anomaly $[0, 1]$ (higher = more anomalous) | `behaviour_score` |

---

## 3. Missing, Failed, Invalid & Inconclusive Handling

Every modality is classified into one of five states (`ModalityAvailability`):
- `valid`: Completed analysis with finite score in $[0.0, 1.0]$ and non-`INCONCLUSIVE` class.
- `missing`: No `AnalysisResult` exists for the session. **Never** treated as fraud evidence or normal score.
- `failed`: `AnalysisStatus.FAILED`. Excluded with reason.
- `inconclusive`: `predicted_class == "INCONCLUSIVE"`. Excluded with reason.
- `invalid`: Non-completed state (`pending`), missing score, `NaN`/`Inf`, or out-of-range score. Excluded with reason.

---

## 4. Fusion Method, Configurable Weights & Abstention

`MultimodalFusionEngine` (`experimental_weighted_fusion_v1`):
- **Default Weights:** `video = 0.35`, `audio = 0.35`, `liveness = 0.20`, `behaviour = 0.10` (summing to `1.0`). Video and Liveness share the video channel, so Liveness receives a lower weight (`0.20`) to avoid over-weighting a single capture channel, while Behavioural signals (`0.10`) act as a supporting context indicator.
- **Weight Renormalization:** Weights are renormalized **only** over `valid` modalities: $w_{\text{eff}, i} = w_i / \sum_{j \in \text{valid}} w_j$.
- **Abstention Rules:**
  - If all present modalities are `failed` or `invalid` $\rightarrow$ `inconclusive_unreliable_inputs` (`aggregate_risk_indicator = null`).
  - If `valid_count < min_valid_modalities` (`1`) OR `active_weight_sum < min_active_weight` (`0.20`) $\rightarrow$ `inconclusive_insufficient_evidence` (`aggregate_risk_indicator = null`). This prevents a low-weight auxiliary signal like Behaviour (`0.10`) from producing an assessment when all biometric modalities are absent.
- **Signal Bands:**
  - `aggregate_risk_indicator < 0.35` $\rightarrow$ `low_risk_signal`
  - `0.35 <= aggregate_risk_indicator < 0.65` $\rightarrow$ `moderate_risk_signal`
  - `aggregate_risk_indicator >= 0.65` $\rightarrow$ `elevated_risk_signal`

---

## 5. Explainability & Persistence

Every `FusionAssessment` records per-modality `ModalityContribution` entries (`availability`, `contributed`, `exclusion_reason`, `normalized_risk_indicator`, `configured_weight`, `effective_weight`, `weighted_contribution`, `is_synthetic`, `is_experimental`, `is_calibrated`, `explanation`) and overall `reasons`.

Assessments are persisted as immutable `AnalysisResult` rows (`AnalysisType.MULTIMODAL`, `fake_probability=None`, `risk_score=round(indicator * 100, 2)` when available) without modifying prior modality rows, with `AuditLog` event `MULTIMODAL_FUSION_COMPUTED` and `db.rollback()` on commit failure.

---

## 6. API Endpoints (`/api/v1`)

| Method | Path | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/media/capabilities/fusion` | Public | Safe fusion capability status |
| `POST` | `/api/v1/sessions/{session_id}/analyze/fusion` | Owner or `admin`/`officer`/`auditor` | Fuse persisted modality results for session |
| `GET` | `/api/v1/fusion-analyses/{analysis_id}` | Owner or `admin`/`officer`/`auditor` | Retrieve persisted fusion assessment |
| `GET` | `/api/v1/sessions/{session_id}/fusion-analyses` | Owner or `admin`/`officer`/`auditor` | List session fusion assessments (`skip`, `limit` 1–100) |

---

## 7. Production Prerequisites

Before production use, the system requires:
1. Real-data-trained Video, Audio, and Liveness models on authorized benchmarks.
2. Held-out probability calibration (temperature/Platt/isotonic scaling) per modality.
3. Empirical fusion weight & threshold optimization on a real multimodal validation dataset.
