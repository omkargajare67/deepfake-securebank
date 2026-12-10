# DeepFake SecureBank

> **AI-Powered Multimodal Deepfake Detection and Fraud-Risk Assessment for Banking Authentication and Video KYC**

DeepFake SecureBank is a modular, high-assurance security platform architected to defend digital banking channels against deepfake identity fraud, presentation attacks, and synthetic media manipulation.

---

## Project Status: Step 20 Completed (Milestone 20 of 20 — Pending Audit 4)

- **Frontend Integration Spec:** [docs/FRONTEND_INTEGRATION.md](docs/FRONTEND_INTEGRATION.md)
- **Deployment Readiness Spec:** [docs/DEPLOYMENT_READINESS.md](docs/DEPLOYMENT_READINESS.md)
- **Security, Testing & Performance Spec:** [docs/SECURITY_TESTING_PERFORMANCE.md](docs/SECURITY_TESTING_PERFORMANCE.md)
- **Reports, Audit Logs & History Spec:** [docs/REPORTS_AUDIT_LOGS_HISTORY.md](docs/REPORTS_AUDIT_LOGS_HISTORY.md)
- **Authentication Decision Engine Spec:** [docs/AUTHENTICATION_DECISION_ENGINE.md](docs/AUTHENTICATION_DECISION_ENGINE.md)
- **Audit 3 (Steps 11–15) Report:** [docs/AUDIT_3_STEPS_11_15.md](docs/AUDIT_3_STEPS_11_15.md) (Status: **PASS WITH FINDINGS**)
- **Multimodal Fusion Spec:** [docs/MULTIMODAL_FUSION_RISK_ENGINE.md](docs/MULTIMODAL_FUSION_RISK_ENGINE.md)
- **Behavioural Signal Analysis Spec:** [docs/BEHAVIOURAL_SIGNAL_ANALYSIS.md](docs/BEHAVIOURAL_SIGNAL_ANALYSIS.md)
- **Facial Liveness Spec:** [docs/FACIAL_LIVENESS.md](docs/FACIAL_LIVENESS.md)
- **Audio Inference API Spec:** [docs/AUDIO_INFERENCE_API.md](docs/AUDIO_INFERENCE_API.md)
- **Audio Model Training Spec:** [docs/AUDIO_MODEL_TRAINING.md](docs/AUDIO_MODEL_TRAINING.md)
- **Audit 2 (Steps 06–10) Report:** [docs/AUDIT_2_REPORT.md](docs/AUDIT_2_REPORT.md) (Status: **PASS**, 360 passing baseline tests)
- **Audio Dataset Strategy:** [docs/AUDIO_DATASET_STRATEGY.md](docs/AUDIO_DATASET_STRATEGY.md)
- **Audio Preprocessing & Feature Standard:** [docs/AUDIO_PREPROCESSING_STANDARD.md](docs/AUDIO_PREPROCESSING_STANDARD.md)
- **Video Inference API Spec:** [docs/VIDEO_INFERENCE_API.md](docs/VIDEO_INFERENCE_API.md)
- **Video Model Training Spec:** [docs/VIDEO_MODEL_TRAINING.md](docs/VIDEO_MODEL_TRAINING.md)
- **Video Dataset Preparation Spec:** [docs/VIDEO_DATASET_PREPARATION.md](docs/VIDEO_DATASET_PREPARATION.md)
- **Media Upload & Pipeline Spec:** [docs/MEDIA_UPLOAD_PIPELINE.md](docs/MEDIA_UPLOAD_PIPELINE.md)
- **Audit 1 (Steps 01–05) Report:** [docs/AUDIT_01_CORE_FOUNDATION.md](docs/AUDIT_01_CORE_FOUNDATION.md) (Status: **PASS**)
- **Architecture Specification:** [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)
- **API Architecture Specification:** [docs/API_ARCHITECTURE.md](docs/API_ARCHITECTURE.md)
- **Error Handling & Logging Specification:** [docs/ERROR_HANDLING_AND_LOGGING.md](docs/ERROR_HANDLING_AND_LOGGING.md)
- **Authentication & Access Control Spec:** [docs/AUTHENTICATION_AND_ACCESS_CONTROL.md](docs/AUTHENTICATION_AND_ACCESS_CONTROL.md)
- **Security Threat Model & Risk Assessment:** [docs/SECURITY_THREAT_MODEL.md](docs/SECURITY_THREAT_MODEL.md)
- **Database Design Specification:** [docs/DATABASE_DESIGN.md](docs/DATABASE_DESIGN.md)
- **Database Security & Privacy Policy:** [docs/DATABASE_SECURITY_AND_PRIVACY.md](docs/DATABASE_SECURITY_AND_PRIVACY.md)
- **AI Model Development Standard:** [docs/AI_MODEL_DEVELOPMENT_STANDARD.md](docs/AI_MODEL_DEVELOPMENT_STANDARD.md)
- **Dataset Selection & Evaluation Matrix:** [docs/DATASET_SELECTION.md](docs/DATASET_SELECTION.md)
- **Data Management & Ingestion Specification:** [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md)
- **20-Step Development Roadmap:** [docs/DEVELOPMENT_ROADMAP.md](docs/DEVELOPMENT_ROADMAP.md)

---

## Directory Structure

```
DeepFake-SecureBank/
├── backend/            # FastAPI application services (API, schemas, security, DB)
├── ai/                 # Multimodal AI research & inference core
│   ├── video/          # Spatial & temporal video deepfake detection
│   ├── audio/          # Acoustic spoofing & synthetic speech detection
│   ├── liveness/       # Presentation attack detection (active & passive)
│   ├── behaviour/      # Kinematic & audio-visual synchrony analysis
│   ├── fusion/         # Bayesian & heuristic multimodal risk engine
│   └── common/         # Shared metrics, tensor utilities, calibration
├── datasets/           # Raw/processed datasets & versioned split manifests
├── models/             # Exported models, checkpoints, and model cards
├── experiments/        # Hyperparameter configs and training runs
├── tests/              # Automated unit, integration, and architecture tests
├── scripts/            # Environment inspection and maintenance scripts
├── docs/               # System architecture and engineering standards
├── logs/               # Application and training logs (git ignored)
├── frontend/           # React + Vite application (scheduled for Step 20)
├── .github/workflows/  # CI/CD pipelines
├── .env.example        # Environment variable template (sanitized)
├── .gitignore          # Production git exclusion rules
├── requirements.txt    # Foundation Python dependencies
└── README.md           # Project documentation
```

---

## Technology Stack

- **AI & Machine Learning:** Python 3.12, PyTorch / TensorFlow (evaluated per CPU speed), NumPy, Scikit-learn, OpenCV, Librosa.
- **Backend Services:** FastAPI, Uvicorn, Pydantic v2.
- **Persistence & Migrations:** PostgreSQL, SQLAlchemy 2.0, Alembic.
- **Security & Cryptography:** OAuth2, JWT (python-jose), Passlib (bcrypt), Cryptographic audit logging.
- **Frontend (Step 20):** React, Vite, Tailwind CSS.
- **Quality Assurance:** Pytest, GitHub Actions CI.

---

## Quickstart & Environment Setup (Windows PowerShell)

### 1. Prerequisites
- **Python:** 3.12+ (64-bit)
- **Node.js:** 20+ (for future Step 20 frontend)
- **Git:** 2.40+

### 2. Create and Activate Virtual Environment
Open PowerShell in the project directory (`d:\EDI`):

```powershell
# Create a dedicated virtual environment
python -m venv .venv

# Allow script execution for current PowerShell session if restricted
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

### 3. Install Foundation Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Configure Local Environment
```powershell
Copy-Item .env.example .env
# Edit .env with your local settings (never commit .env)
```

### 5. Initialize Database & Run Migrations
```powershell
# Check database configuration and connectivity
python -m backend.database.init_db --check

# Initialize schema tables directly
python -m backend.database.init_db

# Or run database migrations via Alembic
alembic upgrade head
```

### 6. Start Development API Server
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
# Interactive Swagger docs: http://127.0.0.1:8000/docs
# Public liveness check:    http://127.0.0.1:8000/health
# Database readiness check: http://127.0.0.1:8000/health/ready
```

### 7. Run Complete Test Suite
```powershell
python -m pytest tests/ -v
```

---

## Dataset Management & Inventory Utilities

> **LEGAL & ETHICAL NOTICE:**  
> Benchmark research datasets (FaceForensics++, Celeb-DF, ASVspoof, etc.) require institutional licensing and agreements. No large external datasets are distributed within this repository. All raw datasets must be obtained independently and placed into `datasets/raw/` according to [docs/DATA_MANAGEMENT.md](docs/DATA_MANAGEMENT.md).

### 1. Run Dataset Inventory
Scan `datasets/` for supported media types, file counts, storage consumption, and empty directories:
```powershell
python scripts/dataset_inventory.py -d datasets
```

### 2. Verify Manifest Integrity & Schema
Validate an existing split manifest for SHA-256 integrity, schema compliance, and duplicate files:
```powershell
python scripts/dataset_integrity.py datasets/metadata/synthetic_fixture_manifest.json
```

### 3. Plan Leakage-Resistant Dataset Splits
Partition dataset samples into Train, Validation, and Test sets grouped strictly by identity/speaker:
```powershell
python scripts/dataset_splitter.py datasets/metadata/synthetic_fixture_manifest.json --out-dir datasets/manifests --seed 42
```

### 4. Safe Dataset Acquisition (Step 07)
Safely acquire forensic video datasets with strict 10 GiB per-dataset ceiling enforcement, quarantine staging, and integrity checks:
```powershell
python scripts/dataset_acquisition.py --dataset-id dfdc_preview --url "https://authorized-source.example/dfdc_preview.zip" --extract
```

### 5. Video Dataset Validation & Leakage-Free Partitioning (Step 07)
Validate video containers with FFprobe, check 10 GiB compliance, and generate group-aware train/val/test splits:
```powershell
python scripts/video_dataset_validator.py --dataset-id dfdc_preview --split --seed 42
```

### 6. Video Model Training Pipeline (Step 08)
Train and evaluate video deepfake detection models (Histogram GBM, MLP, Logistic Regression) on CPU with strict group leakage defenses:
```powershell
# Run rapid synthetic smoke test to verify CPU pipeline execution end-to-end:
python scripts/train_video_model.py --synthetic-smoke-test

# Train on real validated dataset partitions (when available) with held-out test evaluation:
python scripts/train_video_model.py --dataset-id ffpp_c23 --model-type histogram_gbm --epochs 50 --evaluate-test
```

### 7. Video Inference & Evaluation API (Step 09)
Run forensic deepfake detection on validated media assets or check model capability status:
```powershell
# Query video model operational status
curl -X GET http://127.0.0.1:8000/api/v1/media/capabilities/video-model

# Analyze stored video asset (authenticated)
curl -X POST http://127.0.0.1:8000/api/v1/media/{asset_id}/analyze/video \
  -H "Authorization: Bearer <TOKEN>"
```

### 8. Audio Dataset Manifest Generation (Step 10)
Validate audio containers (.wav, .flac, .mp3), enforce 10 GiB limits, and generate speaker-disjoint manifests:
```powershell
python scripts/generate_audio_manifest.py `
  --dataset-dir datasets/raw/audio_kyc `
  --dataset-id audio_kyc_v1 `
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
```

### 9. Audio Model Training Pipeline (Step 11)
Train and evaluate CPU-compatible audio spoof detection models (LFCC / Log-Mel with Logistic Regression, Random Forest, Extra Trees, or Histogram GBM):
```powershell
# Run rapid synthetic smoke test to verify CPU pipeline execution end-to-end:
python scripts/train_audio_model.py --synthetic-smoke-test --evaluate-test

# Train on real validated dataset partitions (when authorized dataset is available):
python scripts/train_audio_model.py `
  --manifest datasets/manifests/asvspoof2019_la_manifest.json `
  --dataset-dir datasets/raw/audio/asvspoof2019_la `
  --dataset-id asvspoof2019_la --model-type logistic --evaluate-test
```

---

## Core Engineering Principles

1. **No Shortcuts in AI Training:** Models must generalize across unseen manipulation techniques, compression levels, and demographics. No claims of production readiness without rigorous holdout evaluation.
2. **Decoupled Modalities:** Video, audio, liveness, and behaviour operate as distinct modules whose signals are combined via an explainable multimodal fusion engine.
3. **Data Security & Privacy:** Synthetic and authentic media are treated with enterprise privacy controls; raw data and model weights are strictly managed outside git.
