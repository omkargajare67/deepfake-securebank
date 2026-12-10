# DeepFake SecureBank - System Architecture Document

## 1. Project Objectives & Scope

DeepFake SecureBank is an enterprise-grade, multimodal artificial intelligence platform designed to protect banking operations, digital identity onboarding, and Video KYC (Know Your Customer) workflows against synthetic media manipulation.

### Core Objectives:
- **High-Assurance Fraud Prevention:** Prevent synthetic identity fraud, impersonation attacks, and biometric replay through real-time and asynchronous media verification.
- **Multimodal Orthogonality:** Combine independent computer vision, spectral audio analysis, facial liveness verification, and behavioural biometric telemetry.
- **Auditability & Regulatory Compliance:** Provide tamper-evident verification audit logs, confidence intervals, and explainable manipulation heatmaps complying with banking governance (e.g., ISO/IEC 30107 Presentation Attack Detection, GDPR/CCPA, RBI/FINRA digital KYC guidelines).
- **Production Performance:** Deliver low-latency inference on commodity hardware (CPU-optimized backbones with optional hardware acceleration) suitable for high-throughput banking channels.

> **Status Notice:** This document specifies the planned target architecture established in Step 01. The components described herein are scheduled for phased implementation across Steps 02 through 20.

---

## 2. High-Level System Architecture

The system is decomposed into four sovereign layers:
1. **Presentation & Client Layer (Step 20):** React + Vite responsive single-page application with webcam/microphone capture, real-time feedback, and administrative verification dashboards.
2. **API & Orchestration Layer (Steps 04, 05, 06, 17):** FastAPI asynchronous backend providing token-based authentication (OAuth2/JWT), rate limiting, upload sanitization, and workflow orchestration.
3. **Multimodal AI Inference Core (Steps 07-16):** Decoupled micro-engines for video spatial-temporal forensics, acoustic spectral analysis, active/passive liveness, behavioural biometrics, and probabilistic risk fusion.
4. **Data Persistence & Audit Vault (Steps 03, 17):** PostgreSQL relational database with SQLAlchemy ORM, Alembic migrations, and append-only cryptographic audit tables.

```
+----------------------------------------------------------------------------------------------------+
|                                    1. CLIENT / KYC PORTAL (Step 20)                                 |
|                         [React + Vite Frontend | Webcam/Audio Media Streams]                       |
+----------------------------------------------------------------------------------------------------+
                                                  │ HTTPS / WSS
                                                  ▼
+----------------------------------------------------------------------------------------------------+
|                                  2. API GATEWAY & SECURITY (Steps 04-06)                           |
|       [FastAPI ASGI | Rate Limiter | Auth Middleware | Input Sanitization | Async Dispatcher]       |
+----------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
+----------------------------------------------------------------------------------------------------+
|                               3. PREPROCESSING & VALIDATION PIPELINE                                |
|          [Video Frame Extraction | Face Landmark Cropping | Audio Track Demux | Spectrograms]       |
+----------------------------------------------------------------------------------------------------+
                          │                         │                         │
                          ▼                         ▼                         ▼
            +---------------------------+ +--------------------+ +---------------------------+
            |  Video Forensics Engine   | | Audio Forensics    | | Liveness & Behaviour      |
            |  - Spatial Artifacts CNN  | | - LFCC/Mel-Spec    | | - Blink / Eye Movement    |
            |  - Temporal Consistency   | | - Vocoder Detector | | - Challenge-Response      |
            +---------------------------+ +--------------------+ +---------------------------+
                          │                         │                         │
                          └─────────────────────────┼─────────────────────────┘
                                                    ▼
                               +------------------------------------------+
                               | 4. MULTIMODAL INTELLIGENCE & RISK FUSION |
                               |    - Calibrated Confidence Scorer        |
                               |    - Cross-Modality Corroborator         |
                               |    - Hierarchical Decision Engine        |
                               +------------------------------------------+
                                                    │
                                                    ▼
+----------------------------------------------------------------------------------------------------+
|                                 5. PERSISTENCE & AUDIT TRAIL (Step 03, 17)                          |
|         [PostgreSQL DB | Verification Records | Forensic Features | Immutable Audit Logs]           |
+----------------------------------------------------------------------------------------------------+
```

---

## 3. Directory Layout and Component Roles

```
DeepFake-SecureBank/
├── backend/                  # FastAPI Application Services
│   ├── api/                  # Versioned API route controllers (v1 endpoints)
│   ├── core/                 # Central application settings, logging, event hooks
│   ├── schemas/              # Pydantic request/response validation schemas
│   ├── services/             # Business logic, orchestration, background workers
│   ├── database/             # SQLAlchemy session management, models, migrations
│   ├── security/             # JWT auth, password hashing, role-based access control
│   ├── middleware/           # Rate limiting, security headers, request ID tracking
│   └── main.py               # ASGI application entrypoint
│
├── ai/                       # Multimodal AI Research & Inference Core
│   ├── video/                # Video deepfake detection (frame & temporal forensics)
│   │   ├── data/             # Video dataset loading, manifest builders, split utilities
│   │   ├── preprocessing/    # Face detection, alignment, normalization, augmentation
│   │   ├── training/         # Model architectures, loss functions, training loops
│   │   ├── evaluation/       # Benchmark metric suites (ROC-AUC, EER, confusion matrices)
│   │   └── inference/        # Production-ready inference class and batch runners
│   ├── audio/                # Audio deepfake & voice spoofing detection
│   │   ├── data/             # Audio dataset loaders (WAV, FLAC, manifests)
│   │   ├── preprocessing/    # FFT, Mel-spectrogram, LFCC extraction, silence trimming
│   │   ├── training/         # Acoustic classification models and loss optimizers
│   │   ├── evaluation/       # Audio-specific security benchmarks (EER, min t-DCF)
│   │   └── inference/        # Single-file and streaming audio inference
│   ├── liveness/             # Active & passive presentation attack detection (PAD)
│   ├── behaviour/            # Head pose kinematics, micro-expressions, speech-sync
│   ├── fusion/               # Multimodal Bayesian/probabilistic risk fusion engine
│   └── common/               # Shared tensor math, metrics, calibration tools
│
├── datasets/                 # Local Dataset Directory (Excluded from Git)
│   ├── raw/                  # Pristine downloaded raw datasets (immutable)
│   ├── processed/            # Cropped faces, extracted spectrograms, cached tensors
│   ├── manifests/            # Version-controlled CSV/JSON dataset partition manifests
│   └── metadata/             # Annotations, licensing, provenance records
│
├── models/                   # Model Artifacts (Excluded from Git, .gitkeep preserved)
│   ├── video/                # Saved weights, architectures, and model cards
│   ├── audio/                # Acoustic classifier weights and checkpoints
│   ├── liveness/             # Liveness detector models
│   └── fusion/               # Multimodal ensemble configurations
│
├── experiments/              # Experiment configs, hyperparameter sweeps, run logs
├── tests/                    # Automated testing suite (unit, integration, load)
├── scripts/                  # CLI maintenance, environment check, utility scripts
├── docs/                     # Architectural, operational, and standard documentation
├── logs/                     # Application and training log files (excluded from Git)
├── frontend/                 # React + Vite application (scheduled for Step 20)
├── .github/workflows/        # CI/CD pipelines (linting, testing, security scans)
├── .env.example              # Sanitized configuration template
├── .gitignore                # Production git exclusion rules
├── requirements.txt          # Python dependencies
└── README.md                 # Project orientation and setup guide
```

---

## 4. Separation of Concerns

To guarantee maintainability, high performance, and security:
1. **Training vs. Inference Separation:** Training modules (`ai/*/training/`) use full backpropagation graphs, data augmentations, and heavy gradient optimizers. Inference modules (`ai/*/inference/`) are strictly isolated, stateless, and exportable to lightweight runtimes (TorchScript, ONNX, TFLite, OpenVINO) without dependencies on training code.
2. **Inference vs. Backend API Separation:** The backend API (`backend/`) does not perform tensor operations directly in route handlers. Instead, it delegates inference tasks through high-level service interfaces (`backend/services/`), allowing inference engines to run in isolated worker processes or external microservices.
3. **Database Independence:** Database operations are mediated entirely through SQLAlchemy ORM repositories and Alembic migrations (`backend/database/`). AI models have zero direct awareness of the database.
4. **Frontend Decoupling:** The client interface is a decoupled SPA communicating solely through RESTful JSON APIs and WebSocket streaming endpoints.

---

## 5. Planned End-to-End Data Flow

The target operational workflow for a KYC session follows this sequential pipeline:

```
[Media Input]
      │ (Multipart upload of video/audio or live stream frames)
      ▼
[Validation]
      │ (Verify file size <= 50MB, MIME type, duration <= 60s, container integrity)
      ▼
[Preprocessing]
      │ (Demux stream -> Extract synchronized frames & audio waveform)
      │ (Detect facial ROI, crop & normalize; Compute Mel-spectrogram & LFCC)
      ▼
[Video & Audio Detection]
      │ (Spatial CNN extracts frame manipulation scores)
      │ (Temporal model evaluates inter-frame artifact consistency)
      │ (Acoustic model evaluates vocoder synthesis signatures)
      ▼
[Liveness & Behaviour Analysis]
      │ (Passive liveness: texture & depth cues; Active: blink/turn challenge)
      │ (Behavioural: audio-visual phoneme-viseme synchrony analysis)
      ▼
[Multimodal Risk Assessment]
      │ (Bayesian risk integration combining video, audio, and liveness probabilities)
      │ (Adversarial rule: any confirmed spoofing vetoes positive scores)
      ▼
[Authentication Decision]
      │ (Score >= 0.75: AUTHENTICATED; 0.50 - 0.74: MANUAL_REVIEW; < 0.50: REJECTED)
      ▼
[Database & Audit Records]
      │ (Persist session metadata, modality confidence scores, cryptographic audit hash)
      ▼
[Results & Reports]
      │ (Return structured verification report and explainability signals to client)
```

---

## 6. Planned Model Lifecycle

1. **Acquisition & Manifesting:** Ingest licensed datasets -> compute SHA-256 hashes -> generate manifests with zero identity overlap across splits.
2. **Baseline Development:** Train baseline models on standard architectures -> record benchmark metrics.
3. **Iterative Refinement:** Apply regularization, transfer learning, and domain adaptation -> monitor validation curves with early stopping.
4. **Validation Gate:** Evaluate against holdout test sets using the Multi-Metric Matrix (EER, BPCER@APCER, ROC-AUC) defined in `docs/AI_MODEL_DEVELOPMENT_STANDARD.md`.
5. **Optimization & Export:** Quantize (INT8/FP16) or convert to ONNX/OpenVINO for CPU inference optimization.
6. **Model Card & Release:** Archive model parameters, generate Model Card, and release to `models/<modality>/`.

---

## 7. Implemented Database Architecture & Persistence (Step 03)

- **Dual-Dialect Architecture:**
  - **Local Development Default:** SQLite with thread-safe connection pooling, Write-Ahead Logging (`WAL`), and foreign key enforcement (`PRAGMA foreign_keys = ON;`). Requires zero paid subscriptions or external daemons.
  - **Production Deployment:** Enterprise PostgreSQL 16+ with SSL, connection pooling (`pool_size=10`, `max_overflow=20`), and `pool_pre_ping`.
- **ORM & Type Safety:** SQLAlchemy 2.x declarative models with custom `UTCDateTime` TypeDecorator guaranteeing timezone-aware UTC timestamps across all dialects.
- **Migration Framework:** Alembic version-controlled schema revisions ([`backend/database/alembic/`](backend/database/alembic/)) with reversible upgrades and downgrades.
- **Implemented Relational Entities:**
  1. `users`: System staff accounts, normalized emails, password hashes, RBAC roles (`admin`, `analyst`, `officer`, `auditor`).
  2. `verification_sessions`: Client verification attempts, lifecycle statuses, verification types, and session references.
  3. `media_assets`: Metadata catalog for uploaded videos/audios with relative storage keys, SHA-256 hashes, file sizes, and GDPR retention dates.
  4. `model_versions`: Registry of trained AI models, semantic versions, weights checksums, and evaluation metrics.
  5. `analysis_results`: Sub-engine inference predictions, fake probabilities [0, 1], confidence [0, 1], and calibrated risk scores [0, 100].
  6. `authentication_decisions`: Authoritative KYC determinations (`approve`, `reject`, `manual_review`), composite risk scores, and policy version tracking.
  7. `audit_logs`: Immutable security audit trail with actor IDs, event types, outcomes, and sanitized metadata.
- **Data Safety Mandate:** Every external dataset acquired in future milestones remains subject to a **strict maximum limit of 10 GB per dataset**. No raw biometric media or sensitive banking credentials are stored in the database.

---

## 8. Planned Authentication, Access Control & Security

- **Authentication:** OAuth2 with Password Grant and Bearer JWTs (JSON Web Tokens) with cryptographically secure secret keys (`HS256`/`RS256`).
- **Role-Based Access Control (RBAC):**
  - `ROLE_CUSTOMER`: Permitted to submit KYC media and query own active session status.
  - `ROLE_OFFICER`: Permitted to inspect verification scores, video clips, and override borderline decisions.
  - `ROLE_AUDITOR`: Read-only access to tamper-evident audit logs and compliance metrics.
  - `ROLE_ADMIN`: User management, system configuration, and model threshold tuning.
- **Input Sanitization:** Multi-layered validation checking file magic bytes (preventing extension spoofing), sanitizing filenames, and enforcing strictly bounded memory allocations.

---

## 9. Hardware & Deployment Considerations

### Discovered Hardware Profile:
- **Processor:** Intel(R) Core(TM) Ultra 5 125H (14 cores, 18 logical processors). Excellent multicore CPU capabilities.
- **Memory:** 16 GB Total RAM (~6.3 GB immediately available for worker pools).
- **Local Storage:** Drive D: 222 GB Free space available for dataset staging and local experiments.
- **Acceleration:** Intel Arc Integrated Graphics (no dedicated NVIDIA CUDA hardware locally present).

### Engineering Adaptations for CPU & Resource Constraints:
1. **Lightweight Backbones:** Select efficient neural architectures for vision (e.g., MobileNetV3-Small/Large, EfficientNet-B0, or ShuffleNetV2) and audio (e.g., lightweight 1D-CNN or mini-ResNet over LFCC).
2. **Quantization & Graph Optimization:** Leverage ONNX Runtime, OpenVINO, or PyTorch dynamic quantization to maximize CPU inference performance using AVX-512/VNNI vector instructions.
3. **Batch Sizing & Memory Limits:** Enforce small batch sizes ($B \le 16$) and on-the-fly streaming data loaders during local preprocessing and testing to prevent RAM exhaustion.
4. **Optional GPU Acceleration:** Design modular device configuration (`COMPUTE_DEVICE=cuda` or `cpu`) so models seamlessly scale to GPU-equipped cloud containers (e.g., AWS EC2, GCP Vertex AI) without architectural rework.

---

## 10. Planned Git & Development Workflow

- **Trunk-Based Branching with Phased Releases:** Development proceeds sequentially through Steps 01 to 20.
- **Strict Clean Repository Policy:** Datasets, model binaries, logs, and `.env` files are strictly excluded via `.gitignore`.
- **Automated Validation:** Every step includes validation scripts confirming architectural integrity and backwards compatibility before commits.

---

## 11. Current Limitations & Open Architectural Decisions

| Aspect | Current Status (Step 01) | Decision Scheduled |
| :--- | :--- | :--- |
| Deep Learning Framework | Evaluating PyTorch vs TensorFlow based on Python 3.12 wheel stability | Step 02 / Step 08 |
| Database Engine | Implemented (Step 03): SQLAlchemy 2.x declarative models, Alembic migrations, SQLite (local) / PostgreSQL (production) | Implemented (Step 03) |
| Authentication & RBAC | Implemented (Step 04): Argon2id password hashing, PyJWT HS256 access tokens, database-backed revocation (revoked_tokens), rate limiting | Implemented (Step 04) |
| API Foundation & Architecture | Implemented (Step 05): Canonical FastAPI app, request correlation IDs (X-Request-ID), timing headers, centralized error contract, structured logging, /health & /health/ready | Implemented (Step 05) |
| Asynchronous Task Queue | FastAPI native BackgroundTasks for pipeline operations; Celery + Redis evaluated for Step 18 distributed scaling | Step 05 (FastAPI native) / Step 18 (Redis) |
| Facial Landmark Library | Evaluating MediaPipe vs Dlib for CPU speed and accuracy | Step 06 / Step 13 |
| Model Format | PyTorch `.pt` vs ONNX `.onnx` for unified production serving | Step 09 / Step 12 |
