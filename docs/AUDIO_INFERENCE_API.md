# DeepFake SecureBank — Audio Inference & Evaluation API

**Document Version:** 1.0.0  
**Status:** Completed Engineering Specification (Step 12)  
**Scope:** Audio Deepfake Inference Service, Integrity-Verified Model Caching, Authenticated REST Endpoints, Registered Dataset Evaluation, and Database Persistence.

---

## 1. Executive Summary & Real-Data Status

Step 12 integrates the Step 11 audio feature extractor (`AudioFeatureExtractor`), integrity-checked model artifact loader (`AudioDeepfakeClassifier.validate_and_load()`), and evaluator (`AudioModelEvaluator`) into the FastAPI backend.

> **TRANSPARENCY NOTICE:**  
> No real-data-trained or production-approved audio deepfake model exists in `models/audio/`. When no approved model is available, the API returns `MODEL_NOT_AVAILABLE` (`HTTP 503`) or `EXPERIMENTAL_MODEL_REJECTED` (`HTTP 400`). Synthetic models are strictly isolated and marked `is_synthetic: true`, `is_experimental: true`, `is_calibrated: false`, `is_production_approved: false`.

---

## 2. API Endpoints & Authentication

All endpoints are mounted under `/api/v1`:

| Method | Path | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/media/capabilities/audio-model` | Public | Safe capability status (availability, version, approval, calibration) without filesystem paths |
| `POST` | `/api/v1/media/{asset_id}/analyze/audio` | Bearer JWT (Owner or `admin`/`officer`/`auditor`) | Run audio deepfake inference on an uploaded audio `MediaAsset` |
| `GET` | `/api/v1/audio-analyses/{analysis_id}` | Bearer JWT (Owner or `admin`/`officer`/`auditor`) | Retrieve an immutable audio `AnalysisResult` |
| `GET` | `/api/v1/sessions/{session_id}/audio-analyses` | Bearer JWT (Owner or `admin`/`officer`/`auditor`) | List audio analyses for a verification session (`skip`, `limit` bounded 1–100) |
| `POST` | `/api/v1/audio-evaluations` | Bearer JWT (`admin`, `officer`, `auditor` only) | Evaluate active audio model against a registered manifest in `datasets/manifests/` |

---

## 3. Request & Response Examples

### 3.1 Analyze Audio Asset (`POST /api/v1/media/{asset_id}/analyze/audio`)

**Request Body (optional):**
```json
{
  "allow_experimental": true,
  "target_model_name": "audio_deepfake_detector",
  "target_model_version": "1.0.0"
}
```
*(Client-supplied model filesystem paths are ignored; models are resolved strictly from `AUDIO_MODEL_DIR`.)*

**Response (`200 OK`):**
```json
{
  "success": true,
  "data": {
    "analysis_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "session_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "media_asset_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
    "modality": "audio",
    "prediction": "FAKE",
    "predicted_class": "spoof",
    "spoof_probability": 0.87421,
    "genuine_probability": 0.12579,
    "decision_threshold": 0.5,
    "model_name": "audio_deepfake_detector",
    "model_version": "1.0.0",
    "model_checksum": "<64-char-sha256>",
    "is_synthetic": true,
    "is_experimental": true,
    "is_calibrated": false,
    "is_production_approved": false,
    "analysis_status": "completed",
    "execution_time_ms": 14.2,
    "created_at": "2026-12-03T18:10:00Z",
    "disclaimer": "Model prediction only; does not conclusively prove a recording is genuine or manipulated. Verify is_calibrated and is_production_approved before any operational reliance."
  },
  "message": "Audio deepfake analysis completed successfully.",
  "request_id": "..."
}
```

### 3.2 Registered Dataset Evaluation (`POST /api/v1/audio-evaluations`)

**Request Body:**
```json
{
  "dataset_id": "asvspoof2019_la",
  "split_name": "test",
  "allow_experimental": false
}
```
`dataset_id` is validated against `^[a-zA-Z0-9_\-]+$` and resolved strictly within `DATASET_MANIFESTS_DIR`. Arbitrary filesystem paths are rejected with `422 Unprocessable Content`.

---

## 4. Model Artifact Requirements & Caching

`AudioModelManager` (`ai/audio/inference/model_loader.py`) enforces:
1. **Path Containment:** Package directories must resolve strictly inside `AUDIO_MODEL_DIR`.
2. **Required Package Files:** `model.joblib`, `config.json`, `feature_config.json`, `label_map.json`, `metadata.json`.
3. **Pre-Load Checksum Verification:** SHA-256 of `model.joblib` is verified against `metadata.json["checksum_sha256"]` before `joblib.load()`.
4. **Checksum-Keyed Caching:** Loaded models are cached in memory under `(model_name, model_version, checksum_sha256, allow_experimental)`. If weights on disk change, stale cache entries for that model/version are automatically invalidated.
5. **Synthetic Isolation:** Models with `is_synthetic: true`, `is_experimental: true`, or `is_production_approved: false` are rejected when `allow_experimental=false`.

---

## 5. Error Codes

| HTTP Status | Error Code | Condition |
| :--- | :--- | :--- |
| `400` | `EXPERIMENTAL_MODEL_REJECTED` | Only synthetic/experimental models exist and `allow_experimental=false` |
| `400` | `MEDIA_VALIDATION_ERROR` | Media asset is not in `READY` or `PROCESSED` state |
| `401` | `UNAUTHORIZED` | Missing, expired, or revoked JWT token |
| `403` | `FORBIDDEN` | IDOR violation (not session owner and not `admin`/`officer`/`auditor`) or non-privileged role on `/audio-evaluations` |
| `404` | `NOT_FOUND` | Asset, analysis, session, or registered manifest not found |
| `415` | `UNSUPPORTED_MEDIA_TYPE` | Target asset is not `MediaType.AUDIO` |
| `422` | `AUDIO_INFERENCE_ERROR` | Corrupt/empty audio or feature extraction failure (persists `AnalysisStatus.FAILED`) |
| `422` | `MODEL_VALIDATION_ERROR` | Model checksum mismatch, missing files, or path traversal |
| `503` | `MODEL_NOT_AVAILABLE` | No validated audio model artifact found |

---

## 6. Running Tests

```powershell
# Focused Step 12 tests (uses synthetic fixtures only):
pytest tests/test_step12_audio_inference.py -v

# Full regression suite:
pytest
```

---

## 7. Known Limitations

1. **No Real-Data Model:** No real audio dataset has been acquired or used for training; all inference tests use synthetic fixtures.
2. **Uncalibrated Probabilities:** `is_calibrated` is `false`; raw classifier probabilities must not be treated as calibrated fraud risk scores.
3. **Sequential Steps:** Multimodal fusion (Step 15) and authentication decisions (Step 16) are not yet implemented.
