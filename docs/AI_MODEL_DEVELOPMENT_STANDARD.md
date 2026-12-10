# AI Model Development Standard

## Project: DeepFake SecureBank
**Document Version:** 1.0.0  
**Status:** Mandatory Engineering Standard (Adopted Step 01)  
**Scope:** Video Deepfake Detection, Audio Spoofing Detection, Facial Liveness, Behavioural Biometrics, and Multimodal Risk Fusion.

---

## 1. Executive Summary & Objective

DeepFake SecureBank is designed for high-assurance banking authentication and Video KYC (Know Your Customer). In financial cybersecurity, false negatives (granting an attacker access with synthetic media) lead to severe financial and regulatory harm, while false positives (blocking legitimate banking customers) degrade trust and customer retention.

Our primary technical objective is to develop genuinely capable, robustly evaluated AI models that generalize reliably to unseen genuine and manipulated media. Models that merely minimize empirical training loss, overfit to benchmark-specific compression signatures, or produce uncalibrated overconfident predictions are unacceptable for production banking security.

> **CRITICAL COMPLIANCE NOTICE:**  
> The existence of this engineering standard does not imply that subsequent models automatically satisfy these requirements. Every model trained in Steps 08, 11, 13, 14, and 15 must independently present documented experimental evidence demonstrating conformance with every section below before approval for integration.

---

## 2. Standard A: Dataset Quality, Provenance & Integrity

### 2.1 Provenance & Permitted Usage
1. **Authorized Sources Only:** Every dataset must originate from verified academic, governmental, or legally licensed industrial repositories (e.g., FaceForensics++, DFDC preview subsets, Celeb-DF v2, ASVspoof 2019/2021). Scraping uncontrolled web media without licensing, copyright verification, and ethical consent is strictly forbidden.
2. **Data Manifests:** Every raw and processed dataset must possess an immutable manifest in `datasets/manifests/` detailing:
   - Source URL / DOI / institutional repository.
   - License type and commercial/evaluation permissions.
   - Acquisition timestamp and SHA-256 checksums of the downloaded archives.
   - Specific split partitioning criteria.

### 2.2 Data Integrity, Inspection & Cleaning
1. **Label Audit:** Labels (`genuine` vs `manipulated`/`deepfake`, attack categories, acoustic spoofing types) must be verified against metadata. Synthetic artifacts in ground-truth labels (mislabeled frames, inversion errors) must be audited on sampled validation sets.
2. **File Integrity:** Corrupted video containers, truncated audio streams, or zero-byte frames must never be silently ignored or skipped during ingestion. Every pipeline failure must log the file path, error traceback, and exact reason to `logs/data_ingestion_audit.log`.
3. **Class Balance:** Video KYC datasets typically encounter an extreme class imbalance in real-world deployments (overwhelming genuine traffic with rare high-consequence attacks). Baseline distributions must be documented, and strategies such as focal loss, weighted cross-entropy, or hard negative mining must be formalized in training plans.

### 2.3 Strict Partitioning & Leakage Prevention
1. **Identity & Source Separation:** No subject identity, speaker identity, or source video recording may span more than one partition (Train, Validation, or Test). Splitting by raw frame count or by contiguous video chunks from the same session causes severe data leakage, artificially inflating validation accuracy.
2. **Environment & Device Disjointness:** Where metadata permits, capture sensors (e.g., specific webcam models, microphones) and background acoustic environments must be partitioned to prevent models from learning background artifacts instead of facial or vocal manipulation cues.
3. **Immutable Test Set:** A dedicated hold-out test set must be sealed upon dataset preprocessing and never touched during hyperparameter tuning, model architecture selection, or threshold calibration.

---

## 3. Standard B: Model Training, Baselines & Reproducibility

### 3.1 Measurable Baselines Before Complex Architectures
1. **Heuristic & Classical Baselines:** Prior to training deep neural networks, benchmark simpler baselines (e.g., classical frequency analysis via FFT / DCT for video artifacts; LFCC/MFCC with GMM-UBM or shallow CNN for audio).
2. **Standard Architectures First:** Evaluate standard, well-characterized backbones (e.g., EfficientNet-B0, MobileNetV3, ResNet-18) before attempting custom attention mechanisms or complex temporal models.
3. **Transfer Learning Governance:** Pretrained weights (e.g., ImageNet, VGGFace2, Wav2Vec 2.0) are permitted only when weights are obtained from verified sources with open weights licensing. Pretrained feature extractors must be evaluated for domain shift prior to full fine-tuning.

### 3.2 Experiment Tracking & Hyperparameter Logging
1. **Determinism & Seeds:** Random seeds for Python `random`, `numpy`, and deep learning backends (`torch` / `tensorflow`) must be set explicitly and recorded for every experiment run.
2. **Configuration As Code:** Hyperparameters (learning rates, weight decay, optimizers, learning rate schedules, batch sizes, data augmentation chains) must be stored as immutable YAML/JSON configuration files in `experiments/configs/`.
3. **Resource & Hardware Profiling:** Training configurations must account for available local compute (Intel Core Ultra 5 125H, 16 GB system RAM, integrated graphics) or designated cloud training hardware. Peak RAM, CPU utilization, batch memory footprint, and training duration must be logged to avoid OOM crashes.

### 3.3 Checkpoint Management & Validation Criteria
1. **Criterion-Driven Checkpointing:** Models must be checkpointed based on a predefined validation metric (e.g., minimum validation loss or maximum validation F1/ROC-AUC at a target operating point), rather than training step count alone.
2. **Early Stopping:** Rigorous early stopping protocols must be configured to prevent overfitting to training artifacts.
3. **Reproducibility Package:** Every saved model checkpoint must include the exact commit hash, preprocessing parameter dictionary, and optimizer state.

---

## 4. Standard C: Rigorous Evaluation & Decision Calibration

### 4.1 Multi-Metric Assessment Matrix
Evaluating deepfake detection systems solely on accuracy is deceptive and prohibited. Every evaluation report must calculate and present:
1. **Binary Confusion Matrix:** True Positives (TP), False Positives (FP), True Negatives (TN), False Negatives (FN).
2. **Discrimination Metrics:**
   - Precision (Positive Predictive Value), Recall (Sensitivity / Detection Rate), Specificity (True Negative Rate).
   - Macro and Micro F1-Scores.
   - Area Under the ROC Curve (ROC-AUC) and Precision-Recall Curve (PR-AUC).
3. **Biometric Security Metrics:**
   - **Equal Error Rate (EER):** The threshold where False Acceptance Rate (FAR) equals False Rejection Rate (FRR).
   - **BPCER (Bona Fide Presentation Classification Error Rate / False Rejection Rate)** at fixed low APCER (Attack Presentation Classification Error Rate).
   - **APCER at fixed BPCER <= 1% and <= 0.1%:** Critical for banking security, determining the rate of synthetic penetration at acceptable customer friction levels.

### 4.2 Latency & Resource Profiling
1. **Inference Latency:** Measure p50, p95, and p99 execution latencies per video frame, per video chunk, and per audio segment on the target deployment hardware (CPU and optional GPU).
2. **Throughput & Memory Consumption:** Profile memory consumption under continuous multi-request inference to guarantee absence of memory leaks and stability under load.

### 4.3 Subgroup & Condition Disaggregation
1. **Demographic & Environmental Invariance:** Assess performance disaggregated across demographic subgroups (skin tone, gender, age where annotated) and environmental variations (low lighting, motion blur, acoustic background noise, lossy compression).
2. **Uncertainty Quantification:** Models must output confidence distributions. Extreme predictions (probabilities near 0 or 1 on ambiguous samples) must be treated as uncalibrated until temperature scaling or Platt scaling has been formally applied.

---

## 5. Standard D: Model Robustness & Adversarial Defense

### 5.1 Defense Against Shortcut Learning
Deep neural networks easily latch onto spurious correlations (e.g., social media re-encoding artifacts, specific video frame resolutions, camera sensor signatures, boundary blending seams).
1. **Perturbation Robustness Testing:** Test sets must undergo synthetic degradation suites (Gaussian noise, spatial downsampling, H.264/H.265 compression at varying CRFs, acoustic reverb, MP3 compression) to assess performance drop-off under real-world network transmission constraints.
2. **Cross-Manipulation Evaluation:** Video models trained on face-swap techniques (e.g., DeepFake, FaceSwap) must be evaluated on unseen reenactment methods (e.g., Face2Face, NeuralTextures) and diffusion-based generation (e.g., Sora/Runway clips). Generalization drop must be explicitly quantified.

### 5.2 Decoupled Modality Analysis
1. **Independent Sub-Models:** Video frame analysis, temporal video consistency, audio spoofing detection, active/passive liveness, and behavioural signals must remain strictly decoupled modules with independent outputs and audit logs.
2. **Gated Multimodal Fusion:** The multimodal fusion engine (Step 15) must not allow a high confidence score in one modality (e.g., pristine high-definition video) to silently override a clear manipulation flag detected in another modality (e.g., synthetic vocoder acoustic artifacts).

---

## 6. Standard E: Model Versioning, Artifact Governance & Lifecycle

### 6.1 Versioning Scheme
Models must follow Semantic Model Versioning (`v<Major>.<Minor>.<Patch>`):
- **Major:** Fundamental change in model architecture, feature input specification, or modality scope (e.g., switching from 2D CNN to 3D Spatio-Temporal Transformer).
- **Minor:** Retraining on updated/expanded dataset splits or substantial hyperparameter tuning resulting in metric improvements.
- **Patch:** Retrained weights with identical architecture and preprocessing to address minor edge-case calibrations.

### 6.2 Artifact Governance & Storage
1. **Exclusion from Git:** Binary weights (`.keras`, `.pt`, `.onnx`, `.tflite`, `.h5`) must NEVER be committed directly to Git repository branches. They must be tracked via external artifact repositories, cloud object storage, or model registries with SHA-256 validation.
2. **Model Card Requirement:** Every released model must be accompanied by a standardized Model Card (`models/<modality>/README.md`) containing:
   - Model version, commit SHA, and training date.
   - Intended use and operational constraints.
   - Complete architectural parameters.
   - Training dataset manifests and split hashes.
   - Benchmark evaluation metrics (ROC-AUC, EER, APCER@BPCER).
   - Known vulnerabilities, blind spots, and failure modes.

### 6.3 Preprocessing Synchronization
Inference modules must load the exact preprocessing pipeline (normalization means/stds, color space conversions, audio sample rates, FFT window lengths) paired with the specific model version to eliminate train-serve skew.

---

## 7. Step 08 Implementation Conformance

The video model training pipeline implemented in Step 08 (`ai/video/training/`, `ai/video/preprocessing/`, `ai/video/evaluation/`) adheres strictly to this standard:
1. **Classical & Heuristic Baselines (Standard B.1):** Implements multi-domain forensic cues (Sobel spatial gradients, Laplacian edge variance, 2D FFT spectral energy ratios, color channel moments, and temporal inter-frame jitter) prior to heavy deep neural network deployment.
2. **Deterministic Preprocessing & Bounded Resource Management (Standard B.2):** Memory-conscious uniform frame sampling with bounded batch sizes (`batch_size=16`) and fixed random seeds (`seed=42`).
3. **Partition Invariance & Zero Leakage (Standard A.3):** Mandatory validation via `DatasetSplitter` ensuring strict group disjointness ($\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Val}) = \emptyset$) before training initiation.
4. **Held-Out Test Set Isolation (Standard A.3):** The test partition is sealed and never accessed during feature scaling, model fitting, or threshold selection.
5. **Multi-Metric Evaluation Matrix (Standard C.1):** Video-level evaluation calculates Accuracy, Precision, Recall, Specificity, F1-Score, FPR, FNR, Confusion Matrix, and ROC-AUC.
6. **Transparent Provenance (Standard A.1):** Delineates synthetic test runs (`is_synthetic=True`) from real-data training, reporting real training as blocked until external dataset authorization is granted. Detailed in `docs/VIDEO_MODEL_TRAINING.md`.

---

## 8. Step 11 Implementation Conformance

The audio deepfake model training pipeline implemented in Step 11 (`ai/audio/preprocessing/`, `ai/audio/training/`, `ai/audio/evaluation/`) adheres strictly to this standard:
1. **Classical Acoustic Baselines (Standard B.1):** Implements LFCC (with optional Log-Mel) forensic features paired with CPU-compatible classifiers (`logistic`, `random_forest`, `extra_trees`, `histogram_gbm`).
2. **Speaker-Disjoint Partitioning & Scaler Isolation (Standard A.3):** Enforces zero speaker overlap via `verify_speaker_disjointness`, fits `StandardScaler` solely on training data, and selects thresholds solely on validation data.
3. **Biometric Security Metrics (Standard C.1):** Computes Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC, Equal Error Rate (EER), FAR, and FRR, explicitly marking `is_calibrated=False`.
4. **Artifact Integrity & Synthetic Isolation (Standard E.2):** Verifies SHA-256 checksums and feature config compatibility prior to `joblib.load`, and isolates synthetic artifacts from production directories (`docs/AUDIO_MODEL_TRAINING.md`).
