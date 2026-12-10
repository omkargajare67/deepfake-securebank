# DeepFake SecureBank — Audio Deepfake Model Training Pipeline

**Document Version:** 1.0.0  
**Status:** Completed Engineering Specification (Step 11)  
**Scope:** Audio Feature Extraction (LFCC / Log-Mel), Speaker-Disjoint Dataset Loading, CPU-First Classifier Training, Forensic Evaluation, Artifact Governance, and Experiment Tracking.

---

## 1. Executive Summary & Real-Data Status

Step 11 implements the reproducible audio deepfake model training pipeline under `ai/audio/preprocessing/`, `ai/audio/training/`, `ai/audio/evaluation/`, and `scripts/train_audio_model.py`.

> **TRANSPARENCY NOTICE:**  
> No real external audio dataset (such as ASVspoof 2019 LA or WaveFake) has been downloaded or acquired in Step 11. All pipeline execution and tests in Step 11 were verified against procedurally generated synthetic WAV fixtures. Synthetic smoke-test metrics verify software correctness only and **must never** be presented as real-world deepfake detection accuracy.

---

## 2. Architecture & Hardware Constraints

Designed for CPU-first execution on Windows 11 (Python 3.12, ~16 GB RAM, no CUDA GPU):
- **Streaming Feature Extraction:** Bounded batches (`batch_size=16`) with explicit `gc.collect()` to prevent RAM exhaustion.
- **CPU Thread Bounding:** Tree-based ensembles enforce `n_jobs=1` to avoid uncontrolled thread oversubscription.
- **No Heavy Deep Learning Dependency:** Runs cleanly using `numpy`, `scipy`, `scikit-learn`, `soundfile`, `librosa`, and `joblib`.

---

## 3. Feature Extraction (`ai/audio/preprocessing/feature_extractor.py`)

### 3.1 Primary Representation: LFCC
Linear Frequency Cepstral Coefficients (`feature_type="lfcc"`) preserve uniform high-frequency spectral resolution where neural vocoders leave subtle artifacts:
1. **Decoding & Standardization:** Decodes `.wav`/`.flac`/`.mp3`/`.ogg`/`.m4a` without modifying source files; downmixes to mono; resamples deterministically (`scipy.signal.resample_poly`) to $16,000\text{ Hz}$; clips to $[-1.0, 1.0]$; applies peak normalization ($0.95$ headroom).
2. **Framing & STFT:** Pre-emphasis ($\alpha=0.97$), $25\text{ ms}$ Hann window, $10\text{ ms}$ hop, $N_{\text{FFT}}=512$. Short clips ($<25\text{ ms}$) are zero-padded to 1 frame.
3. **Linear Filter Bank & DCT:** $40$ linearly spaced triangular filters ($0 - 8000\text{ Hz}$), log energy, DCT-II retaining $20$ cepstral coefficients.
4. **Deltas & Pooling:** Appends $\Delta$ and $\Delta\Delta$ ($60$ frame dims) and pools `mean` + `std` across time to yield a fixed **$120$-dimensional** finite vector.

### 3.2 Secondary & Future Representations
- **Implemented:** `feature_type="log_mel"` ($2 \times n\_filters$ pooled Log-Mel features via `librosa.filters.mel`).
- **Deferred (Future):** CQCC and raw-waveform neural networks (RawNet2/Wav2Vec2) are documented as future GPU-scaled extensions.

---

## 4. Dataset Loader & Leakage Prevention (`ai/audio/training/dataset.py`)

`AudioDatasetLoader` consumes Step 10 `AudioDatasetManifest` files and enforces:
- **10 GiB Ceiling:** Rejects any dataset exceeding `MAX_DATASET_SIZE_BYTES = 10,737,418,240` bytes.
- **Canonical Labels:** `genuine` $\rightarrow 0$, `spoof` $\rightarrow 1$ (never inferred from filenames).
- **Path Containment:** Rejects `..`, leading slashes, and Windows drive letters.
- **Speaker-Disjointness:** Calls `verify_speaker_disjointness` across `train`, `val`, and `test` partitions.
- **Explicit Failure Reporting:** Missing or corrupt files fail explicitly (`strict=True`) or are recorded in `failed_samples`.

---

## 5. Model Architecture & Training Pipeline (`ai/audio/training/`)

### 5.1 Supported CPU Backbones (`AudioDeepfakeClassifier`)
- `logistic` (default baseline): L2-regularized Logistic Regression.
- `random_forest`: Bounded-depth Random Forest (`n_jobs=1`).
- `extra_trees`: Extremely Randomized Trees (`n_jobs=1`).
- `histogram_gbm`: Histogram-based Gradient Boosting.

### 5.2 Leakage-Free Training Workflow (`AudioModelTrainer`)
1. Verify speaker-disjointness across splits.
2. Extract features independently for `train`, `val`, and `test`.
3. Fit `StandardScaler` and classifier **only** on `train`.
4. Select operating threshold **only** on `val` (`default`, `eer`, or `youden`).
5. Evaluate `test` only when explicitly requested (`--evaluate-test`).
6. Stage artifacts atomically in a temporary directory; clean up staging on failure and record `FAILED` status.

---

## 6. Evaluation Metrics (`ai/audio/evaluation/evaluator.py`)

`AudioModelEvaluator` computes:
- Confusion Matrix `[[TN, FP], [FN, TP]]`
- Accuracy, Precision, Recall, Specificity, F1-Score
- **Biometric Metrics:** Equal Error Rate (**EER**), False Acceptance Rate (**FAR** = $\text{FN}/(\text{FN}+\text{TP})$), False Rejection Rate (**FRR** = $\text{FP}/(\text{FP}+\text{TN})$)
- ROC-AUC and EER return `None` when fewer than 2 ground-truth classes are present.
- `is_calibrated` is explicitly `False` until formal calibration is implemented.

---

## 7. Artifact Governance & Experiment Tracking

### 7.1 Artifact Package (`models/audio/`)
- Production models: `models/audio/v_<version>_<arch>/`
- **Synthetic Isolation:** Synthetic models are saved under `models/audio/experimental_synthetic/` with `is_synthetic: true`, `is_experimental: true`, and `is_production_approved: false`.
- Package contents: `model.joblib`, `config.json`, `feature_config.json`, `label_map.json`, `metadata.json` (with `checksum_sha256`).
- `AudioDeepfakeClassifier.validate_and_load()` verifies path containment, required files, schema compatibility, feature dimensions, and SHA-256 checksum **before** calling `joblib.load()`.

### 7.2 Experiment Tracking (`experiments/audio/<run_id>/experiment_record.json`)
Logs `experiment_id`, `status` (`SUCCEEDED`/`FAILED`), `model_version`, `dataset_manifest`, `dataset_hash`, `training_config`, `feature_config`, `random_seed`, timestamps, duration, metrics, `threshold`, `artifact_location`, `artifact_checksum`, and `is_synthetic`.

---

## 8. CLI Usage (`scripts/train_audio_model.py`)

```powershell
# Synthetic smoke test (temporary fixtures, isolated experimental artifact):
python scripts/train_audio_model.py --synthetic-smoke-test --evaluate-test

# Real dataset training (when authorized dataset is available):
python scripts/train_audio_model.py `
  --manifest datasets/manifests/asvspoof2019_la_manifest.json `
  --dataset-dir datasets/raw/audio/asvspoof2019_la `
  --dataset-id asvspoof2019_la `
  --model-type logistic --threshold-method eer --evaluate-test
```

---

## 9. Handoff to Step 12 & Production Prerequisites

- **Belongs to Step 12:** Audio inference service (`ai/audio/inference/`), FastAPI audio analysis endpoints, and `AnalysisResult` persistence.
- **Required Before Production Approval:** Acquisition of an authorized real dataset (e.g., ASVspoof 2019 LA $\le 10\text{ GiB}$), real-data training & cross-dataset evaluation (e.g., WaveFake), probability calibration, and formal security/EER sign-off.
