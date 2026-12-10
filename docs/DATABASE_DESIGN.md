# DeepFake SecureBank — Database Design Specification

**Document Version:** 1.0.0  
**Status:** Approved Architecture (Step 03)  
**Database Technology:** SQLAlchemy 2.x ORM / SQLite (Dev Default) & PostgreSQL (Production Target)  
**Migration Framework:** Alembic  
**Scope:** Core Persistence, Identity Verification Sessions, Media Forensics Catalog, AI Model Versioning, Decision Vault, and Audit Logging.

---

## 1. Executive Summary & Architectural Scope

DeepFake SecureBank utilizes a relational database architecture designed for strict privacy compliance, immutable auditability, and multimodal forensic tracking. The database layer is completely decoupled from business logic and AI tensor computation.

### Architectural Principles:
1. **Privacy-by-Design:** No banking credentials (account numbers, card numbers, tax IDs, or SSNs) and no raw biometric video/audio blobs are stored in the database.
2. **Metadata-Only Storage:** Media assets and AI model weights are referenced via relative, sandboxed storage keys or URIs.
3. **Cross-Dialect Portability:** Default local development uses zero-subscription, thread-safe SQLite with Write-Ahead Logging (`WAL`) and enforced foreign keys (`PRAGMA foreign_keys=ON`). Production dynamically binds to enterprise PostgreSQL via `DATABASE_URL` without code changes.
4. **Timezone-Aware Temporal Uniformity:** All datetime fields enforce timezone-aware UTC timestamps through a custom `UTCDateTime` TypeDecorator across all dialects.
5. **Mandatory Dataset Restriction:** All external datasets acquired in subsequent steps remain bound by the **strict maximum of 10 GB per dataset** requirement.

---

## 2. Entity-Relationship Model & Table Specifications

The database schema establishes seven core relational entities:

```
[users] (Authorized Staff)
   │ 1
   ├────────────────────────┐
   │ 0..*                   │ 0..*
   ▼                        ▼
[verification_sessions]   [audit_logs]
   │ 1                      (Immutable Trail)
   ├─── 0..* ───► [media_assets]
   │                 │ 0..1
   ├─── 0..* ───► [analysis_results] ◄─── 0..* ─── [model_versions]
   │                 │                              (Registry)
   └─── 0..* ───► [authentication_decisions]
```

---

### 2.1 Table: `users`
Represents authorized application operators (analysts, compliance officers, administrators).

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Cryptographically random v4 UUID |
| `email` | String(255) | Unique, Index, Not Null | Normalized lowercase staff email address |
| `password_hash` | String(255) | Not Null | Secure password hash (Argon2id/bcrypt); plaintext forbidden |
| `role` | String(50) | Not Null | Restricted RBAC role: `admin`, `analyst`, `officer`, `auditor` |
| `is_active` | Boolean | Not Null, Default `true` | Account active/revocation status flag |
| `last_login_at` | UTCDateTime | Nullable | Last authenticated session timestamp (UTC) |
| `created_at` | UTCDateTime | Not Null | Creation timestamp (UTC) |
| `updated_at` | UTCDateTime | Not Null | Last update timestamp (UTC) |

- **Foreign Keys:** None.
- **Cascade Rules:** Deletion sets `actor_user_id` to `NULL` in `audit_logs` and `user_id` to `NULL` in `verification_sessions`.

---

### 2.2 Table: `verification_sessions`
Represents a banking KYC or authentication attempt.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Unique session UUID |
| `user_id` | UUID | Foreign Key (`users.id`), Index, Nullable | Initiating or reviewing staff member (NULL for automated) |
| `session_reference`| String(100) | Unique, Index, Not Null | Human-readable non-sensitive reference (e.g. `kyc_20261028_001`) |
| `status` | String(50) | Not Null | Lifecycle status: `pending`, `processing`, `completed`, `failed`, `cancelled` |
| `verification_type`| String(50) | Not Null | Biometric modality: `video_kyc`, `audio_verification`, `multimodal_auth` |
| `completed_at` | UTCDateTime | Nullable | Lifecycle completion timestamp (UTC) |
| `created_at` | UTCDateTime | Not Null | Creation timestamp (UTC) |
| `updated_at` | UTCDateTime | Not Null | Last update timestamp (UTC) |

- **Relationships:** Cascades all deletes to `media_assets`, `analysis_results`, and `authentication_decisions`.

---

### 2.3 Table: `media_assets`
Catalog for uploaded video or audio files undergoing forensic analysis.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Asset UUID |
| `session_id` | UUID | Foreign Key (`verification_sessions.id`), Index, Not Null | Associated verification session |
| `media_type` | String(50) | Not Null | Modality: `video`, `audio` |
| `storage_key` | String(500) | Not Null | Relative path or opaque blob key (no absolute local paths) |
| `original_filename`| String(255)| Nullable | Sanitized client upload filename |
| `mime_type` | String(100) | Not Null | Verified MIME type (e.g. `video/mp4`, `audio/wav`) |
| `file_size_bytes` | BigInteger | Not Null, Check (`>= 0`) | Physical file size in bytes |
| `sha256_checksum` | String(64) | Not Null | Cryptographic SHA-256 verification checksum |
| `duration_seconds` | Float | Nullable, Check (`>= 0.0`) | Duration in seconds |
| `retention_expires_at`| UTCDateTime| Nullable | GDPR/KYC data retention expiration deadline |
| `processing_status`| String(50) | Not Null | Pipeline state: `uploaded`, `processing`, `processed`, `failed` |
| `created_at` | UTCDateTime | Not Null | Ingestion timestamp (UTC) |

---

### 2.4 Table: `model_versions`
Metadata registry for trained AI model weights and architectures.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Registry UUID |
| `model_name` | String(100) | Index, Not Null | Identifier (e.g., `spatial_efficientnet_b0`) |
| `modality` | String(50) | Not Null | Modality: `video`, `audio`, `liveness`, `behaviour`, `fusion` |
| `version` | String(50) | Not Null | Semantic version (e.g. `v1.0.0`) |
| `artifact_path` | String(500) | Not Null | Relative path or artifact URI |
| `checksum_sha256` | String(64) | Not Null | Checksum of exported weights file |
| `training_dataset_reference`| String(255)| Nullable | Dataset manifest identifier (e.g. `ffpp_c23_manifest_v1`) |
| `evaluation_summary`| JSON | Nullable | Structured metrics (`roc_auc`, `eer`, `bpcer_at_apcer`) |
| `is_active` | Boolean | Not Null, Default `true` | Active production status flag |
| `created_at` | UTCDateTime | Not Null | Registration timestamp (UTC) |

- **Constraints:** `UniqueConstraint("model_name", "version")` guarantees non-overlapping version keys.

---

### 2.5 Table: `analysis_results`
Stores outputs from video, audio, liveness, and behavioural AI models.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Result UUID |
| `session_id` | UUID | Foreign Key (`verification_sessions.id`), Index, Not Null | Associated verification session |
| `media_asset_id` | UUID | Foreign Key (`media_assets.id`), Index, Nullable | Analyzed media asset (NULL for multi-asset fusion) |
| `model_version_id`| UUID | Foreign Key (`model_versions.id`), Index, Nullable | Model that generated this prediction |
| `analysis_type` | String(50) | Not Null | Type: `video`, `audio`, `liveness`, `behaviour`, `multimodal` |
| `predicted_class` | String(50) | Nullable | Classification: `genuine`, `deepfake`, `replay`, `synthetic_voice` |
| `fake_probability`| Float | Nullable, Check (`[0.0, 1.0]`)| Probability of synthetic manipulation |
| `confidence` | Float | Nullable, Check (`[0.0, 1.0]`)| Model prediction certainty |
| `risk_score` | Float | Nullable, Check (`[0.0, 100.0]`)| Calibrated modality risk score |
| `status` | String(50) | Not Null | Status: `pending`, `completed`, `failed` |
| `details_json` | JSON | Nullable | Explainability data (heatmap coordinates, spectral peaks) |
| `created_at` | UTCDateTime | Not Null | Execution timestamp (UTC) |

---

### 2.6 Table: `authentication_decisions`
Stores authoritative risk determinations generated by the decision engine (Step 16).

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Decision UUID |
| `session_id` | UUID | Foreign Key (`verification_sessions.id`), Index, Not Null | Associated verification session |
| `decision` | String(50) | Not Null | Authoritative outcome: `approve`, `reject`, `manual_review` |
| `risk_score` | Float | Nullable, Check (`[0.0, 100.0]`)| Final composite fraud risk score |
| `reason_codes_json`| JSON | Nullable | Standard banking risk codes (e.g. `['SYNTHETIC_VOICE']`) |
| `policy_version` | String(50) | Nullable | Version of compliance policy evaluated |
| `created_at` | UTCDateTime | Not Null | Decision finalization timestamp (UTC) |

---

### 2.7 Table: `audit_logs`
Immutable, append-only security and operational audit trail.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | UUID | Primary Key | Audit entry UUID |
| `actor_user_id` | UUID | Foreign Key (`users.id`), Index, Nullable | Staff actor (NULL for system events) |
| `event_type` | String(100) | Index, Not Null | Structured event identifier (e.g. `AUTH_DECISION_FINALIZED`) |
| `resource_type` | String(100) | Nullable | Target resource category (`verification_session`, `user`) |
| `resource_reference`| String(255)| Nullable | Non-sensitive reference string |
| `outcome` | String(50) | Not Null | Outcome: `success`, `failure`, `error` |
| `timestamp` | UTCDateTime | Index, Not Null | Event timestamp (UTC) |
| `correlation_id`| String(100) | Index, Nullable | Distributed tracing correlation ID |
| `details_json` | JSON | Nullable | Sanitized contextual metadata without credentials/PII |

---

## 3. Database Migration Workflow (Alembic)

Database schema migrations are managed via Alembic with configuration in [`alembic.ini`](file:///d:/EDI/alembic.ini) and migrations in [`backend/database/alembic/`](file:///d:/EDI/backend/database/alembic/).

### Common Migration Commands:
```powershell
# 1. Apply all pending migrations to current HEAD:
alembic upgrade head

# 2. Revert the most recent migration:
alembic downgrade -1

# 3. View migration history:
alembic history --verbose

# 4. Check current database revision:
alembic current
```

---

## 4. Development Initialization & Testing

```powershell
# Check database connectivity without exposing secrets:
python -m backend.database.init_db --check

# Initialize tables directly via ORM metadata:
python -m backend.database.init_db --init

# Run the complete Step 03 database test suite:
python -m pytest tests/test_step03_database.py -v
```
