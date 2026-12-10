# Media Upload & Preprocessing Pipeline Architecture (Step 06)

**Project:** DeepFake SecureBank  
**Document:** `docs/MEDIA_UPLOAD_PIPELINE.md`  
**Classification:** Core Application Infrastructure & AI Foundation  
**Status:** Certified & Implemented  

---

## 1. Executive Summary

Step 06 establishes a high-assurance, streaming media upload, container inspection, and forensic preprocessing pipeline for DeepFake SecureBank. The pipeline securely ingests biometric video KYC feeds and audio verification recordings submitted by authenticated banking clients and staff operators, validates media integrity and structural characteristics, extracts normalized metadata, and stages assets for downstream AI forensic models (Steps 07–12).

---

## 2. Core Architecture & Workflow

```
   [Authenticated Client]
             │
             │  1. Multipart Form: Audio / Video + session_id
             ▼
   [API Gateway / Auth Layer]
             │  - Validates Bearer JWT & active status
             │  - Verifies VerificationSession ownership / RBAC
             ▼
   [Streaming Upload Service]
             │  - Enforces Content-Length ceiling early
             │  - Streams in 64 KiB chunks to quarantine temp directory
             │  - Progressively computes SHA-256 digest
             │  - Rejects 0-byte or oversized payloads (deletes temp file)
             ▼
   [Container & Signature Inspection]
             │  - Verifies magic-byte header (RIFF, ftyp, EBML, ID3)
             │  - Rejects disguised executable or script payloads
             ▼
   [Media Prober (Sandboxed FFprobe)]
             │  - Executes bounded, non-shell ffprobe subprocess
             │  - Enforces strict execution timeout & output size limits
             │  - Parses structural streams, codecs, dimensions, fps, duration
             ▼
   [Metadata Normalizer & Range Validator]
             │  - Validates duration <= max_duration
             │  - Validates video dimensions & fps <= limits
             │  - Ensures required audio/video streams are present
             ▼
   [Atomic Storage Promotion]
             │  - Generates opaque, server-controlled storage key
             │  - Atomically moves file into sandboxed storage root
             │  - Sets restrictive file permissions (0o600)
             ▼
   [Relational DB Persistence (SQLAlchemy 2.x)]
             │  - Creates MediaAsset record (status='ready', metadata=JSON)
             │  - Compensates by deleting stored file if DB commit fails
             ▼
   [API Response]
                Returns normalized MediaAsset metadata & correlation ID
```

---

## 3. Storage Architecture & Sandboxing

### 3.1 Decoupled Storage Abstraction
Persistence is governed by the abstract `StorageBackend` contract (`backend/services/storage.py`), enabling zero-downtime portability between local sandboxed filesystems and cloud object storage (AWS S3, Google Cloud Storage, Azure Blob).

```python
class StorageBackend(abc.ABC):
    def save_file(self, source_path: Path, storage_key: str) -> None: ...
    def delete_file(self, storage_key: str) -> bool: ...
    def exists(self, storage_key: str) -> bool: ...
    def get_absolute_path(self, storage_key: str) -> Path: ...
    def get_file_size(self, storage_key: str) -> int: ...
```

### 3.2 Opaque Storage Keys & Path Traversal Prevention
User-supplied filenames are **never** used to construct storage paths or filesystem operations. Storage keys are generated strictly by the server:

```
Pattern: {media_type}/{session_id_hex}/{asset_id_hex}.{extension}
Example: video/550e8400e29b41d4a716446655440000/a1b2c3d4e5f67890123456789abcdef0.mp4
```

The `LocalStorageBackend` resolves paths strictly against `MEDIA_STORAGE_ROOT` and verifies that every target path remains a descendant via `path.resolve().relative_to(base_dir)`. Traversal attempts (e.g., `../../etc/passwd`) are rejected with `MediaStorageError`.

---

## 4. Media Formats, Limits & Configuration

### 4.1 Configuration Invariants (`backend/core/config.py`)

| Setting Key | Env Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `media_storage_root` | `MEDIA_STORAGE_ROOT` | `storage/media` | Permanent storage directory |
| `upload_temp_dir` | `UPLOAD_TEMP_DIR` | `storage/temp` | Temporary quarantine directory |
| `max_video_upload_size_bytes` | `MAX_VIDEO_UPLOAD_SIZE_MB` | `100 MiB` (104,857,600 B) | Max video upload size |
| `max_audio_upload_size_bytes` | `MAX_AUDIO_UPLOAD_SIZE_MB` | `25 MiB` (26,214,400 B) | Max audio upload size |
| `max_video_duration_seconds` | `MAX_VIDEO_DURATION_SECONDS` | `300.0 s` (5 min) | Max allowed video length |
| `max_audio_duration_seconds` | `MAX_AUDIO_DURATION_SECONDS` | `180.0 s` (3 min) | Max allowed audio length |
| `max_video_width` | `MAX_VIDEO_WIDTH` | `4096 px` | Max horizontal resolution |
| `max_video_height` | `MAX_VIDEO_HEIGHT` | `2160 px` | Max vertical resolution |
| `max_video_fps` | `MAX_VIDEO_FPS` | `60.0 fps` | Max permitted frame rate |
| `media_probe_timeout_seconds` | `MEDIA_PROBE_TIMEOUT_SECONDS` | `10.0 s` | FFprobe subprocess timeout |
| `upload_chunk_size_bytes` | `UPLOAD_CHUNK_SIZE_BYTES` | `64 KiB` (65,536 B) | Streaming read/write buffer |
| `allowed_video_extensions` | `ALLOWED_VIDEO_EXTENSIONS` | `mp4,avi,mov,webm` | Allowlisted video formats |
| `allowed_audio_extensions` | `ALLOWED_AUDIO_EXTENSIONS` | `wav,mp3,flac,m4a,ogg` | Allowlisted audio formats |

### 4.2 Distinguishing Application Upload Limits from Dataset Acquisition Limits
- **Application Upload Limits:** Enforced per-request on incoming user biometric media (`MAX_VIDEO_UPLOAD_SIZE_MB=100`, `MAX_AUDIO_UPLOAD_SIZE_MB=25`).
- **Dataset Acquisition Limits:** Governed by the mandatory 10 GiB ceiling (`MAX_DATASET_DOWNLOAD_SIZE_GB=10`, `10,737,418,240 bytes`) applied strictly to offline training dataset downloads in Steps 02, 07, and 10. These systems are completely decoupled.

---

## 5. Security & Defense-in-Depth Controls

1. **Streaming Memory Protection:** Files are streamed in 64 KiB chunks directly to disk. The server never buffers the entire payload in RAM, preventing heap exhaustion DoS attacks.
2. **Incremental SHA-256 Digesting:** Checksums are computed on-the-fly during chunk ingestion using `hashlib.sha256()`.
3. **Magic-Byte Container Verification:** Before invoking external parsers, the server reads the initial bytes and verifies container signatures (`RIFF/WAVE`, `ftyp`, `EBML`, `ID3/MP3`, `fLaC`, `OggS`).
4. **Sandboxed FFprobe Execution:**
   - Command invoked as argument vector (never `shell=True`).
   - Strict execution timeout (`10.0s`) prevents parser hangs on malformed inputs.
   - Output buffer capped at 1 MiB (`MAX_PROBE_OUTPUT_BYTES`).
   - Working directory restricted to quarantine directory.
5. **Session Ownership & IDOR Defense:**
   - Every upload, retrieval, and deletion verifies that the requesting user owns the `VerificationSession` (`session.user_id == current_user.id`).
   - Privileged roles (`admin`, `officer`, `auditor`) can access records per organizational policy. Cross-user access by regular analysts is blocked with HTTP 403 and audited.
6. **Failure Compensation:**
   - Temporary quarantine files are always cleaned up in `finally` blocks.
   - If a database transaction fails after storage promotion, the promoted file is unlinked immediately.
   - Stale temporary uploads older than 1 hour can be pruned safely via `cleanup_stale_temp_uploads()`.

---

## 6. API Reference

### 6.1 Capabilities Probe
- **Method:** `GET /api/v1/media/capabilities`
- **Auth:** Public / Authenticated
- **Response:**
```json
{
  "success": true,
  "data": {
    "media_probing": {
      "available": true,
      "version": "ffprobe version 9.0.2...",
      "timeout_seconds": 10.0
    },
    "ffmpeg": { "available": true },
    "upload_limits": {
      "max_video_upload_size_bytes": 104857600,
      "max_video_upload_size_mib": 100.0,
      "max_audio_upload_size_bytes": 26214400,
      "max_audio_upload_size_mib": 25.0,
      "max_video_duration_seconds": 300.0,
      "max_audio_duration_seconds": 180.0,
      "max_video_dimensions": { "width": 4096, "height": 2160 },
      "max_video_fps": 60.0
    },
    "supported_formats": {
      "video_extensions": ["mp4", "avi", "mov", "webm"],
      "audio_extensions": ["wav", "mp3", "flac", "m4a", "ogg"]
    }
  },
  "message": "Media pipeline capabilities retrieved.",
  "request_id": "req-987abc"
}
```

### 6.2 Upload Video
- **Method:** `POST /api/v1/media/upload/video`
- **Auth:** Bearer JWT required
- **Form Data:**
  - `session_id`: UUID of existing verification session
  - `file`: Multipart binary video stream
- **Status:** 201 Created

### 6.3 Upload Audio
- **Method:** `POST /api/v1/media/upload/audio`
- **Auth:** Bearer JWT required
- **Form Data:**
  - `session_id`: UUID of existing verification session
  - `file`: Multipart binary audio stream
- **Status:** 201 Created

### 6.4 Get Media Asset Details
- **Method:** `GET /api/v1/media/{asset_id}`
- **Auth:** Bearer JWT required (Owner or Admin/Officer)
- **Status:** 200 OK

### 6.5 List Session Media Assets
- **Method:** `GET /api/v1/media/session/{session_id}`
- **Auth:** Bearer JWT required (Owner or Admin/Officer)
- **Status:** 200 OK

### 6.6 Delete Media Asset
- **Method:** `DELETE /api/v1/media/{asset_id}`
- **Auth:** Bearer JWT required (Owner or Admin)
- **Status:** 200 OK
