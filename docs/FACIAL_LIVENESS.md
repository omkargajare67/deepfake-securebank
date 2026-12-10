# DeepFake SecureBank — Facial Liveness Detection

**Document Version:** 1.0.0  
**Status:** Completed Experimental Baseline (Step 13)  
**Scope:** CPU-Compatible Video Frame Sampling, Face Quality Verification, Temporal Liveness Signals, Experimental Scoring, and FastAPI Persistence.

---

## 1. Executive Summary & Limitations Notice

Step 13 implements a modular facial liveness detection subsystem under `ai/liveness/` and exposes authenticated FastAPI endpoints for analyzing stored video assets.

> **IMPORTANT LIMITATION NOTICE:**  
> This subsystem currently operates as an **experimental, uncalibrated heuristic baseline** (`is_experimental=true`, `is_calibrated=false`, `is_production_approved=false`). A `LIVE` result does **not** prove the video is authentic, does **not** identify or match the account holder, and cannot defeat advanced replay, deepfake, or 3D mask attacks without a formally trained and calibrated presentation-attack detection (PAD) model.

---

## 2. Architecture & Module Responsibilities

- [`ai/liveness/schemas.py`](../ai/liveness/schemas.py): `LivenessStatus` (`LIVE`, `SPOOF`, `INCONCLUSIVE`), `FaceQualityStatus`, `LivenessConfig`, `FaceBox`, `FaceQualityReport`, `LivenessFeatureVector`, `LivenessAssessment`.
- [`ai/liveness/face_quality.py`](../ai/liveness/face_quality.py): `FaceQualityAnalyzer` — CPU-only YCbCr skin-region connected-component detection (`scipy.ndimage`), verifying single-face presence, minimum area ratio, Laplacian blur variance, illumination bounds, and bounding-box consistency across frames.
- [`ai/liveness/features.py`](../ai/liveness/features.py): `LivenessFeatureExtractor` — Extracts temporal appearance consistency, natural micro-variation, motion smoothness, 2D FFT high-frequency texture ratio, and luminance flicker from transient in-memory crops.
- [`ai/liveness/scorer.py`](../ai/liveness/scorer.py): `LivenessScorer` & `LivenessModelLoader` — Integrity-checked optional model loader (`models/liveness/`, SHA-256 + path containment) with experimental heuristic baseline fallback when `require_trained_model=False`.
- [`ai/liveness/service.py`](../ai/liveness/service.py): `FacialLivenessService` — Reuses `VideoFrameExtractor` (`allow_cache=False`) with storage containment, bounded sampling, and explicit RAM cleanup (`gc.collect()`).
- [`ai/liveness/evaluation.py`](../ai/liveness/evaluation.py): `LivenessEvaluator` — Summary metrics (`LIVE`/`SPOOF`/`INCONCLUSIVE` counts, decisive accuracy, inconclusive rate).

---

## 3. Input Requirements, Sampling & Quality Statuses

- **Sampling:** Uniformly samples `num_frames` (default `12`, bounded `2–32`) resized to `160x160` RGB float32.
- **Duration Limit:** Enforces `max_video_duration_seconds` (`300.0s`).
- **Quality Statuses:**
  - `ok`: Single usable face region across $\ge 50\%$ of sampled frames.
  - `no_face`, `multiple_faces`, `tiny_face`, `blurry`, `poor_lighting`, `inconsistent`, `decode_failed` $\rightarrow$ returns `liveness_status = INCONCLUSIVE` with `liveness_score = null`.

---

## 4. Liveness Signals & Score Interpretation

1. **Temporal Consistency:** Consecutive face-crop correlation.
2. **Natural Micro-Variation:** Root-mean-square frame-to-frame difference; near-zero variation (`< 0.006`) flags static/photo-like inputs as `SPOOF`.
3. **Motion Smoothness:** Penalizes abrupt replay-loop jumps.
4. **High-Frequency Texture Ratio:** 2D FFT high-frequency energy ratio on face ROI.
5. **Luminance Flicker:** Temporal standard deviation of face luminance.

- `liveness_score >= 0.55` $\rightarrow$ `LIVE`
- `liveness_score <= 0.35` $\rightarrow$ `SPOOF`
- `0.35 < liveness_score < 0.55` or quality failure $\rightarrow$ `INCONCLUSIVE`

*Note: `liveness_score` is an uncalibrated heuristic score, NOT a probability.*

---

## 5. API Endpoints (`/api/v1`)

| Method | Path | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/media/capabilities/liveness` | Public | Safe capability status without filesystem paths |
| `POST` | `/api/v1/media/{asset_id}/analyze/liveness` | Owner or `admin`/`officer`/`auditor` | Run facial liveness analysis on a video `MediaAsset` |
| `GET` | `/api/v1/liveness-analyses/{analysis_id}` | Owner or `admin`/`officer`/`auditor` | Retrieve persisted `AnalysisResult` (`AnalysisType.LIVENESS`) |
| `GET` | `/api/v1/sessions/{session_id}/liveness-analyses` | Owner or `admin`/`officer`/`auditor` | List session liveness analyses (`skip`, `limit` 1–100) |

---

## 6. Security & Privacy Controls

- **No Face Recognition / No Biometric Embeddings:** Only transient bounding-box statistics and aggregate temporal signals are computed in memory; no face crops or embeddings are persisted or logged.
- **Zero Frame Retention:** `VideoFrameExtractor` runs with `allow_cache=False`, and frame buffers are deleted with `gc.collect()` after scoring.
- **Path Containment & IDOR:** Media resolved exclusively via `LocalStorageBackend`; cross-user access returns `403 Forbidden` and logs an audit event.
- **Sanitized Errors:** Internal FFmpeg paths and tracebacks are never exposed in HTTP responses.

---

## 7. Running Synthetic Tests

```powershell
# Focused Step 13 tests (synthetic fixtures only; does not prove real-world accuracy):
pytest tests/test_step13_facial_liveness.py -v

# Full regression suite:
pytest
```
