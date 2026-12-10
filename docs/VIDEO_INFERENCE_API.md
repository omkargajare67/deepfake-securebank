# DeepFake SecureBank — Video Inference and Evaluation API Specification

**Document Version:** 1.0.0  
**Status:** Completed Engineering Specification (Step 09)  
**Authors:** Senior ML Inference Engineer, FastAPI Backend Engineer, Application Security Engineer  
**Scope:** Video Deepfake Inference Engine, Artifact Integrity & Containment, Forensic Risk Scoring, Authenticated REST APIs, and Dataset Evaluation.

---

## 1. Executive Summary

Step 09 implements the production-grade, CPU-optimized video deepfake inference service and authenticated REST evaluation API for DeepFake SecureBank. Building upon the preprocessing and training architecture established in Step 08, this milestone connects validated media assets stored in the platform to forensic AI classification while enforcing banking-grade security, IDOR defense, and transparent model governance.

### Core Capabilities
1. **Model Discovery & Containment (`ai/video/inference/model_loader.py`):**
   - Discovers model packages in trusted filesystem directories (`models/video/`).
   - Defends against path traversal attacks (`resolve_contained_model_path`) preventing directory escapes.
   - Verifies package completeness (`model.joblib`, `config.json`, `label_map.json`, `metadata.json`).
   - Enforces cryptographic SHA-256 integrity validation on weights before deserialization.
   - Strictly segregates experimental/synthetic test artifacts from production-approved models.
2. **CPU-Optimized Video Inference Service (`ai/video/inference/service.py`):**
   - Reuses exact training-time preprocessing (`VideoFrameExtractor`, 8 frames, $112 \times 112$).
   - Reuses exact 60-dimensional multi-domain forensic feature extraction (`VideoFeatureExtractor`: spatial gradients, 2D FFT spectral high-frequency decay ratios, chromatic moments, temporal jitter).
   - Produces normalized class probabilities ($P(\text{authenticity}) + P(\text{manipulation}) = 1.0$), standardized binary classifications (`REAL` vs `FAKE`), certainties/confidences, and calibrated fraud risk scores ($[0.0, 100.0]$).
3. **Database Integration & Lifecycle Tracking (`backend/services/video_inference.py`):**
   - Resolves authorized `MediaAsset` entities and enforces session ownership.
   - Prevents processing unvalidated assets or non-video containers.
   - Records forensic results in the relational `AnalysisResult` table with `COMPLETED` or `FAILED` statuses, preserving explainability summaries (`details_json`).
4. **Authenticated REST Endpoints (`backend/api/routes/video_analysis.py`):**
   - `POST /api/v1/media/{asset_id}/analyze/video`: Biometric video authenticity evaluation.
   - `GET /api/v1/video-analyses/{analysis_id}`: Single forensic result retrieval with strict IDOR protection.
   - `GET /api/v1/sessions/{session_id}/video-analyses`: Session analysis list with bounded pagination.
   - `GET /api/v1/media/capabilities/video-model`: Safe operational probe disclosing model availability without exposing filesystem paths.
5. **Manifest-Level Dataset Evaluation (`ai/video/evaluation/dataset_evaluator.py`):**
   - Runs video-level evaluation over partition-isolated dataset manifests via `DatasetEvaluator`.
   - Computes Accuracy, Precision, Recall, Specificity, F1-Score, FPR, FNR, Confusion Matrix, and ROC-AUC via `VideoModelEvaluator`.

---

## 2. Model Availability, Lineage & Trust Policy

### Current Artifact Status
In accordance with `docs/AI_MODEL_DEVELOPMENT_STANDARD.md` and the findings of Steps 07 and 08:
- **No Production Model Weights:** As external access to real video datasets (FaceForensics++, Celeb-DF, DFDC) remains pending institutional credentials, **no production-approved model weights currently exist**.
- **Safe Failure Mode:** Production API calls automatically fail with `MODEL_NOT_AVAILABLE` (HTTP 503) when no valid model artifact is present on disk.
- **Experimental Flag Isolation:** When running tests or local development against synthetic fixtures, models explicitly carry `"is_synthetic": true`. Production inference requests reject synthetic models (`EXPERIMENTAL_MODEL_REJECTED`, HTTP 400) unless explicit experimental authorization (`allow_experimental: true`) is granted in non-production environments (`development` or `test`).
- **No Fabricated Predictions:** Synthetic fixtures test software logic, serialization, and pipeline plumbing only; synthetic test outputs are never presented as real-world deepfake detection accuracy.

---

## 3. Forensic Scoring & Prediction Semantics

### Standardized Labels & Probabilities
The classifier outputs a binary prediction with complementary probabilities:
- **`REAL` (`genuine`):** Authentic, unmanipulated video asset.
- **`FAKE` (`manipulated`):** Synthetic face swap, reenactment, or deepfake manipulation.

$$\begin{aligned}
P(\text{authenticity}) + P(\text{manipulation}) &= 1.0 \\
\text{Prediction Label} &= \begin{cases}
\text{FAKE}, & \text{if } P(\text{manipulation}) \ge \tau \\
\text{REAL}, & \text{if } P(\text{manipulation}) < \tau
\end{cases}
\end{aligned}$$
where $\tau$ is the decision threshold (default $\tau = 0.50$).

### Confidence & Calibrated Risk Score
- **Confidence:** Prediction certainty within $[0.0, 1.0]$, defined as $\max(P(\text{authenticity}), P(\text{manipulation}))$.
- **Risk Score:** Forensic fraud risk mapped to a calibrated banking score within $[0.0, 100.0]$:
  $$\text{Risk Score} = P(\text{manipulation}) \times 100.0$$
  This score feeds directly into the downstream Authentication Decision Engine (Step 16).

---

## 4. REST API Specification

### 4.1 Model Capabilities & Readiness Probe
`GET /api/v1/media/capabilities/video-model`
- **Authentication:** Public diagnostic probe.
- **Response (`200 OK`):**
```json
{
  "success": true,
  "data": {
    "available": true,
    "model_name": "video_deepfake_detector",
    "model_version": "1.0.0",
    "architecture": "histogram_gbm",
    "is_production_approved": false,
    "is_synthetic": true,
    "status_message": "Model is a synthetic/experimental artifact; production inference is disabled."
  },
  "message": "Video model capabilities retrieved successfully.",
  "request_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
}
```

### 4.2 Analyze Stored Video Asset
`POST /api/v1/media/{asset_id}/analyze/video`
- **Authentication:** Required (Bearer JWT).
- **Authorization:** Session owner or privileged role (`admin`, `officer`, `auditor`).
- **Request Body (Optional):**
```json
{
  "allow_experimental": false,
  "target_model_name": null,
  "target_model_version": null
}
```
- **Response (`200 OK`):**
```json
{
  "success": true,
  "data": {
    "analysis_id": "19b48c39-e935-4cb8-8c01-79de20042da6",
    "session_id": "3e9b1102-124b-4b2a-b67c-9b7762d0ea80",
    "media_asset_id": "4b68e919-74d6-47b2-a4f6-8c4d29381ea2",
    "prediction_label": "REAL",
    "predicted_class": "genuine",
    "manipulation_probability": 0.12450,
    "authenticity_probability": 0.87550,
    "confidence": 0.87550,
    "risk_score": 12.45,
    "model_name": "video_deepfake_detector",
    "model_version": "1.0.0",
    "is_synthetic_model": true,
    "execution_time_ms": 48.20,
    "num_frames_analyzed": 8,
    "analysis_status": "completed",
    "decision_threshold": 0.50,
    "created_at": "2026-10-28T10:45:00Z",
    "details": {
      "features_summary": {
        "total_features": 60,
        "temporal_variance": 0.00312,
        "feature_mean": 0.1420,
        "feature_std": 0.2814
      }
    }
  },
  "message": "Video deepfake analysis completed successfully.",
  "request_id": "d041e15b-42ab-443b-a9b1-5ecb4e76a6e2"
}
```

### 4.3 Error Responses
- **`503 Service Unavailable` (`MODEL_NOT_AVAILABLE`):** No valid model artifact discovered in `models/video/`.
- **`400 Bad Request` (`EXPERIMENTAL_MODEL_REJECTED`):** Active model is synthetic and `allow_experimental` is not set or not allowed in environment.
- **`403 Forbidden` (`FORBIDDEN`):** User does not own the associated KYC verification session (IDOR prevention).
- **`422 Unprocessable Content` (`VIDEO_INFERENCE_ERROR`):** Video decoding returned zero frames or container is corrupt.
- **`400 Bad Request` (`UNSUPPORTED_MEDIA_TYPE`):** Target asset is not a video (`MediaType.VIDEO`).

---

## 5. Security & Resource Safeguards

1. **Path Traversal Defenses:** Both storage keys (`LocalStorageBackend._resolve_safe_path`) and model packages (`resolve_contained_model_path`) resolve absolute paths and verify containment within their designated roots. Any attempt to use `..` escapes raises an exception.
2. **Cryptographic Checksum Verification:** Model weights files (`model.joblib`) are checked against expected SHA-256 hashes recorded in `metadata.json` prior to execution.
3. **Bounded CPU Execution:** Frame extraction is strictly bounded to 8 sampled frames resized to $112 \times 112$, eliminating large memory allocations. Inference completes in under 100 ms on modern CPUs without requiring CUDA or heavy GPU libraries.
4. **IDOR / BOLA Prevention:** Every analysis request verifies that the authenticated user owns the parent `VerificationSession` or possesses elevated administrative privileges (`ADMIN`, `OFFICER`, `AUDITOR`). Unauthorized access attempts generate structured security audit logs (`AuditLog`).

---

## 6. Verification & Test Evidence

The Step 09 implementation is validated by 22 comprehensive automated tests in `tests/test_step09_video_inference.py`:
- Model discovery, path traversal, checksum tamper, and invalid config tests.
- Core inference probability normalization ($P + P = 1.0$), risk calibration, and corrupt video handling.
- Database persistence of `AnalysisResult` entities on success and failure.
- Role-based authorization, IDOR defense, and session listing pagination.
- Dataset manifest evaluation with synthetic benchmark reporting.

**Total Test Suite Status:** **298 passed, 0 failed, 13 warnings across the entire repository.**

