# DeepFake SecureBank — Video Deepfake Detection Model Training Pipeline

**Document Version:** 1.0.0  
**Status:** Completed Engineering Specification (Step 08)  
**Authors:** Senior Machine Learning Engineer (Computer Vision & Biometric Forensics)  
**Scope:** Video Preprocessing, Forensic Feature Extraction, Modular Classifier Architecture, Training Orchestration, and Evaluation.

---

## 1. Executive Summary

Step 08 implements the video deepfake detection model training pipeline for DeepFake SecureBank. In compliance with `docs/AI_MODEL_DEVELOPMENT_STANDARD.md` and resource constraints (Windows development laptop, 16 GB RAM, integrated Intel Arc GPU, zero CUDA hardware), this pipeline establishes:

1. **Deterministic Video Preprocessing (`ai/video/preprocessing/`):** Streaming uniform temporal frame sampling (8–16 frames per clip), high-quality spatial resizing ($112 \times 112$ or $224 \times 224$), pixel normalization to $[0.0, 1.0]$, and robust failure handling for corrupt or zero-byte containers.
2. **Multi-Domain Forensic Feature Extraction (`ai/video/training/feature_extractor.py`):** Captures multi-cue deepfake manipulation artifacts:
   - *Spatial Gradient & Edge Discontinuity:* Sobel gradient moments and Laplacian variance capturing blending boundary seams along face contours.
   - *Frequency Spectrum Residuals:* 2D Fast Fourier Transform (FFT) high-frequency energy ratios and spectral decay slope detecting generative model upsampling/checkerboard artifacts.
   - *Color Space Inconsistencies:* RGB and HSV moments and cross-channel correlations detecting lighting and skin tone discrepancies.
   - *Temporal Jitter:* Inter-frame mean squared difference capturing flicker and temporal instability.
3. **Modular Classifier Architecture (`ai/video/training/model.py`):** Standardized binary classification (0 = genuine, 1 = manipulated) supporting Histogram Gradient Boosting (`histogram_gbm`), Multi-Layer Perceptron neural network (`mlp`), and L2-regularized Logistic Regression (`logistic`), with calibrated probability outputs.
4. **Group-Aware Leakage Prevention (`ai/video/training/dataset.py`):** Strict verification using `DatasetSplitter` ensuring related source videos and actor identities (`group_id`) never cross Train, Validation, or Test partition boundaries.
5. **Strict Test Set Holdout (`ai/video/training/trainer.py`):** The test set is completely held out during training, early stopping, and hyperparameter selection.
6. **Comprehensive Multi-Metric Evaluation (`ai/video/evaluation/evaluator.py`):** Video-level calculation of Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, False Positive Rate (FPR), False Negative Rate (FNR), Confusion Matrix, and ROC-AUC.
7. **Transparent Data Availability Governance:** Because external access to FaceForensics++ and DFDC Preview remains pending institutional approval (as documented in Step 07), the pipeline explicitly distinguishes between synthetic fixture verification and real-data training. No synthetic results are ever presented as real deepfake detection accuracy.

---

## 2. Resource-Aware Architecture Design

### 2.1 Hardware Reality & CPU Optimization
- **Environment:** Windows 11, Intel Core Ultra 5 125H (14 cores, 18 logical threads), 16 GB RAM, integrated Intel Arc graphics.
- **Compute Strategy:** CUDA acceleration is not available. The pipeline avoids heavy deep learning frameworks that require multi-gigabyte wheel downloads and instead utilizes `numpy`, `scipy`, `scikit-learn`, `pillow`, and `imageio`.
- **Memory Footprint:** Video processing executes in bounded streaming batches (default `batch_size=16`) with explicit garbage collection (`gc.collect()`), maintaining a working set under 200 MB of RAM.

### 2.2 Frame Sampling & Preprocessing Pipeline
Rather than decoding entire 1080p video files into memory:
1. Videos are probed via FFprobe/ImageIO to determine duration and frame counts.
2. $N$ frames (default $N=8$) are sampled uniformly across the video:
   $$t_i = \left\lfloor i \cdot \frac{T}{N} \right\rfloor, \quad i \in \{0, 1, \dots, N-1\}$$
3. Frames are resized to $112 \times 112$ RGB via bilinear interpolation and scaled to $[0.0, 1.0]$.
4. Extracted frames can be optionally cached to `datasets/processed/<dataset_id>/` as compressed `.npz` arrays.

---

## 3. Forensic Feature Extraction Specification

| Forensic Cue Category | Extracted Descriptors | Deepfake Artifact Targeted |
| :--- | :--- | :--- |
| **Spatial Gradient Moments** | Sobel horizontal/vertical difference mean and standard deviation | Face-swap boundary blending seams, mask feathering artifacts |
| **Laplacian Operator** | Laplacian variance ($\sigma^2_{\nabla^2}$) and mean magnitude | Synthetic smoothing, loss of natural facial pores and fine texture |
| **2D FFT Frequency Spectrum** | Radial high-to-low frequency energy ratio, spectral entropy | GAN / diffusion transposed convolution checkerboard artifacts |
| **Color Space Distribution** | RGB/HSV channel mean, variance, and skewness | Skin-tone mismatches between synthetic face and source body |
| **Color Cross-Correlation** | Channel correlation coefficients ($\rho_{RG}, \rho_{RB}, \rho_{GB}$) | Unnatural chromatic divergence across color channels |
| **Temporal Consistency** | Inter-frame mean squared difference, variance, and max diff | Inter-frame facial flickering, expression jitter, warping instability |

Frame-level descriptors are pooled across time via mean pooling, max pooling, and standard deviation pooling, concatenated with temporal descriptors into a fixed 63-dimensional video-level feature vector.

---

## 4. Leakage-Resistant Dataset Partitioning

In biometric forensics, splitting data by individual frames or random video selection causes catastrophic identity leakage. If an actor's genuine clips are in the training set and their deepfake derivative is in the validation set, the classifier learns actor identity rather than manipulation artifacts.

The pipeline enforces:
$$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Val}) = \emptyset$$
$$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Test}) = \emptyset$$
$$\text{Groups}(\text{Val}) \cap \text{Groups}(\text{Test}) = \emptyset$$

If any sample lacks `group_id` or an identity overlaps across splits, `VideoDatasetLoader.validate_partitions_leakage()` raises `LeakageError` and immediately halts execution.

---

## 5. Model Architecture & Training Lifecycle

### 5.1 Classifier Backbones
1. **`histogram_gbm` (Recommended Default):** Scikit-learn's `HistGradientBoostingClassifier`. Fast, tree-based gradient boosting optimized for CPU execution. Supports monotonic constraints, L2 regularization, and internal early stopping.
2. **`mlp`:** Multi-Layer Perceptron neural network with two hidden layers (128 and 64 units), ReLU activations, Adam optimizer, and L2 penalty.
3. **`logistic`:** L2-regularized Logistic Regression establishing a fast, interpretable linear baseline.

### 5.2 Training Procedure
```
[1. Load Manifests] ──────> train.json, val.json, test.json
         │
         ▼
[2. Leakage Audit] ───────> Verify zero group overlap across partitions
         │
         ▼
[3. Feature Extraction] ──> Bounded batch extraction (X_train, y_train; X_val, y_val)
         │
         ▼
[4. Standardize Features] ─> Fit StandardScaler on X_train only; transform X_val
         │
         ▼
[5. Model Fitting] ───────> Fit classifier with fixed random seed (seed=42)
         │
         ▼
[6. Validation Eval] ─────> Compute Accuracy, Precision, Recall, F1, ROC-AUC on X_val
         │
         ▼
[7. Artifact Package] ────> Save model.joblib, config.json, label_map.json, metadata.json
```

### 5.3 Test Set Holdout Rule
The test partition (`test.json`) is strictly held out. It is **never** accessed during feature scaling, model fitting, validation evaluation, early stopping, or threshold tuning. Held-out test evaluation occurs only when the `--evaluate-test` flag is explicitly passed to the training CLI after all modeling decisions have been locked.

---

## 6. Model Artifact Structure

Model artifacts are persisted under `models/video/` and experiments under `experiments/video/`:

```
models/video/v_<version>_<architecture>/
├── model.joblib         # Pickled bundle: classifier, scaler, feature names
├── config.json          # Complete ModelConfig JSON
├── label_map.json       # {"0": "genuine", "1": "manipulated"}
└── metadata.json        # Timestamp, provenance, is_synthetic flag, environment info

experiments/video/run_<dataset>_<arch>_<timestamp>/
├── experiment_metadata.json  # Full TrainingConfig, hyperparameters, random seed
├── validation_report.json    # Complete VideoEvaluationReport on validation partition
└── test_report.json          # Held-out test report (only if --evaluate-test executed)
```

---

## 7. Command-Line Interface (CLI) Usage

### 7.1 Pipeline Dry-Run (Manifest Validation Only)
Validates dataset manifests and confirms zero partition leakage without extracting features or training:
```bash
python scripts/train_video_model.py --dataset-id ffpp_c23 --dry-run
```

### 7.2 Synthetic Smoke Test (Pipeline Verification on CPU)
Generates temporary synthetic video fixtures, performs group-aware splitting, trains a model, and verifies the full workflow in under 2 seconds:
```bash
python scripts/train_video_model.py --synthetic-smoke-test
```

### 7.3 Real-Data Model Training
When real validated dataset manifests (`train.json`, `val.json`) are available in `datasets/manifests/<dataset_id>/`:
```bash
python scripts/train_video_model.py --dataset-id ffpp_c23 --model-type histogram_gbm --epochs 50 --num-frames 8 --seed 42
```

### 7.4 Held-Out Test Evaluation
Evaluates a previously locked model on the held-out test partition:
```bash
python scripts/train_video_model.py --dataset-id ffpp_c23 --evaluate-test
```

---

## 8. Automated Testing & Verification

The Step 08 test suite (`tests/test_step08_video_training.py`) implements 22 comprehensive tests:
- Deterministic frame sampling and resizing bounds.
- Corrupt, zero-byte, and truncated video error handling.
- Multi-domain feature extraction (Sobel, Laplacian, FFT, color moments, temporal diff).
- Manifest parsing, label validation, and group leakage prevention.
- All classifier backbones (`histogram_gbm`, `mlp`, `logistic`) fit, predict, and output calibrated probabilities.
- Exact reproducibility across independent runs with identical random seeds.
- Metric calculations: accuracy, precision, recall, specificity, F1, FPR, FNR, confusion matrix.
- Single-class edge case handling (gracefully reports ROC-AUC as `None`).
- End-to-end synthetic training run with held-out test isolation.

### Test Execution Commands
```bash
# Run Step 08 test suite
pytest tests/test_step08_video_training.py -v

# Run full project regression suite (Steps 01 to 08 and Audit 01)
pytest
```
Result: **276 passed tests** (254 previous + 22 new Step 08 tests, 0 failures, 0 regressions).

---

## 9. Downstream Inference Integration (Step 09)

The training artifacts produced by this pipeline (`model.joblib`, `config.json`, `label_map.json`, `metadata.json`) are directly consumed by the Step 09 video inference engine (`ai/video/inference/` and `backend/api/routes/video_analysis.py`).
- **Feature Alignment:** Step 09 uses identical `VideoFrameExtractor` and `VideoFeatureExtractor` components, guaranteeing identical 60-dimensional representations.
- **Artifact Governance:** Step 09 strictly validates SHA-256 checksums and isolates experimental/synthetic fixtures from production authentication requests.
- **Specification:** See `docs/VIDEO_INFERENCE_API.md` for complete inference and evaluation API documentation.

