# DeepFake SecureBank — Video Dataset Preparation & Safe Acquisition

**Document Version:** 1.0.0  
**Status:** Completed Engineering Specification (Step 07)  
**Authors:** Senior Machine Learning Data Engineer & Cybersecurity Architecture Team  
**Scope:** Video Dataset Acquisition, 10 GiB Limit Enforcement, Safe Extraction, Validation, and Leakage-Resistant Partitioning.

---

## 1. Executive Summary

Step 07 establishes the foundational video data ingestion, safe acquisition, and integrity validation infrastructure for DeepFake SecureBank. The system guarantees that all dataset operations strictly adhere to:
1. **Absolute 10 GiB Size Ceiling:** Every individual dataset is bounded by an absolute maximum of $10\text{ GiB} = 10 \times 1024^3 = 10,737,418,240\text{ bytes}$, enforced deterministically across eight distinct ingestion stages.
2. **Hardened Transport Security:** All downloads mandate TLS/HTTPS, strict redirect validation without downgrade, and automated SSRF prevention targeting internal networks or cloud metadata APIs.
3. **Quarantine Staging & Atomic Promotion:** Streaming downloads buffer into `.part` files, compute SHA-256 on the fly, verify checksums and sizes, and promote files atomically to their destinations.
4. **Safe Archive Extraction:** Comprehensive defense against Zip Slip, absolute paths, Windows drive letters, symbolic links, member-count bombs, and uncompressed expansion ceilings.
5. **Rigorous Media Stream Validation:** Deep inspection utilizing FFprobe (`backend/services/media_probe.py`) to verify container magic bytes, video stream existence, dimensions, frame rates, and durations while discarding corrupt files.
6. **Leakage-Resistant Group Partitioning:** Grouping by source video and actor identity (`group_id`) to ensure zero leakage between training, validation, and testing partitions.

---

## 2. Mandatory Absolute Dataset Size Limit (10 GiB)

To ensure operational stability, prevent disk exhaustion, and guarantee compatibility with development hardware (16 GB RAM, integrated Intel GPU), DeepFake SecureBank enforces a strict ceiling:

$$\text{MAX\_DATASET\_SIZE\_BYTES} = 10 \times 1024^3 = 10,737,418,240\text{ bytes}$$

### Multi-Stage Enforcement Architecture

The 10 GiB limit is not a superficial post-download check; it is verified at eight discrete operational checkpoints:

| Stage | Checkpoint | Enforcement Mechanism | Failure Action |
| :--- | :--- | :--- | :--- |
| **1. Pre-Download Resource Check** | Prior to network dispatch | Validates `expected_size_bytes` metadata against remaining quota | Rejects download immediately with `DatasetSizeLimitExceededError` |
| **2. HTTP Pre-Flight Header Check** | Response header reception | Inspects `Content-Length` header against remaining quota | Aborts request before reading response body |
| **3. Streaming Chunk Accounting** | Active network stream | Counts incoming bytes in 64 KiB chunks; checks cumulative sum | Aborts stream, closes sockets, deletes `.part` file |
| **4. Multi-File Cumulative Counter** | Multi-file batch downloads | Tracks aggregate bytes across all files in dataset | Halts batch before exceeding 10 GiB ceiling |
| **5. Partial Download Resumption** | Resuming interrupted `.part` | Checks existing `.part` bytes before issuing Range request | Rejects resumption if existing + new exceeds limit |
| **6. Pre-Extraction Archive Header** | Archive inspection | Scans all member uncompressed sizes in ZIP/TAR headers | Rejects archive before extracting any files to disk |
| **7. Post-Extraction Verification** | Disk footprint audit | Walks extracted dataset directory and confirms actual size | Raises error if physical size exceeds 10 GiB |
| **8. Final Inventory & Manifest Check**| Dataset validation | Re-verifies all manifest entries and on-disk files | Flags `is_size_compliant = False` in report |

---

## 3. Video Dataset Research & Candidate Analysis

### 3.1 Candidate Comparison Matrix

| Attribute | FaceForensics++ (FF++) | Celeb-DF (v2) | DFDC Preview | Synthetic KYC Sample |
| :--- | :--- | :--- | :--- | :--- |
| **Publisher** | TUM / Univ. of Erlangen | SUNY Albany (CVML) | Meta / AWS / PAI | DeepFake SecureBank Internal |
| **Official Access URL** | [TUM FaceForensics GitHub](https://github.com/ondyari/FaceForensics) | [Celeb-DF GitHub](https://github.com/yuezunli/celeb-deepfakeforensic) | [Kaggle DFDC Preview](https://www.kaggle.com/c/deepfake-detection-challenge) | Project Local Testbed |
| **Access Requirements** | Academic Google Form request | Signed Release Agreement via email | Kaggle account & competition acceptance | Fully Automated |
| **Licensing** | Academic Non-Commercial | Research & Educational Only | Non-Commercial Research | Open Project Testing |
| **Clips & Breakdown** | 1,000 real; 4,000 fake (5 methods) | 590 real; 5,639 fake; 518 test | 1,131 real; 4,083 fake | 12 real; 12 fake (balanced) |
| **Manipulation Methods**| Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter | Deepfake (reduced edge blending artifacts) | 2 face-swap architectures | Synthetic test patterns / facial warping |
| **Subset Size** | c23 subset: ~12–15 GB per method | ~23 GB total uncompressed | ~4.2 GB archive (fits 10 GiB limit) | < 1 MB |
| **Identity / Source Grouping** | Video ID pairs (`000_003.mp4`) | Celebrity YouTube IDs / actor pairs | `original` mapping in `metadata.json` | Explicit `group_id` |
| **Suitability** | **Primary Model Training** (Step 08) | **External Generalization Test** | **Pipeline Prototyping** | **CI/CD Unit Testing** |
| **Access Status** | **BLOCKED:** Awaiting TUM Token | **BLOCKED:** Awaiting SUNY Approval | **BLOCKED:** Awaiting Kaggle API Key | **ACTIVE:** Fully Available |

### 3.2 Candidate Selection Rationale
1. **Primary Training Recommendation:** **FaceForensics++ (c23 compression)** is the gold standard benchmark. Its c23 variant replicates realistic H.264 compression encountered in video banking. Because the full dataset is ~60 GB, we recommend acquiring a **bounded subset of 100 source videos across genuine and four manipulation methods (~8.5 GB total)** to strictly comply with the 10 GiB ceiling.
2. **Rapid Prototyping Recommendation:** **DFDC Preview** (~4.2 GB compressed) fits natively below the 10 GiB limit and provides 66 consenting actors with real and manipulated clips.
3. **Current Legal Access Status:** Both FaceForensics++ and DFDC Preview require human authorization (academic agreement form and Kaggle API token). In compliance with the Project Development Standard, automated scripts **never bypass click-through agreements or download unauthorized mirrors**. The acquisition infrastructure is ready to ingest either corpus as soon as official tokens are supplied.

---

## 4. Software Architecture & Implementation

### 4.1 Implemented Modules (`ai/video/data/`)

1. **`constants.py`**:
   - `MAX_DATASET_SIZE_BYTES = 10 * 1024 * 1024 * 1024` (10,737,418,240 bytes).
   - `DEFAULT_CHUNK_SIZE = 65536` (64 KiB buffer).
   - `MAX_ARCHIVE_FILE_COUNT = 50000` (Zip bomb defense).
   - Allowlisted extensions for video (`.mp4`, `.avi`, `.mov`, `.webm`, `.mkv`) and archives (`.zip`, `.tar`, `.gz`, `.tgz`, `.bz2`).

2. **`exceptions.py`**:
   - `DatasetAcquisitionError`, `DatasetSizeLimitExceededError`, `SecurityValidationError`, `DownloadIntegrityError`, `ArchiveExtractionError`, `VideoValidationError`.

3. **`dataset_acquisition.py`**:
   - `DatasetAcquisitionManager`: Streaming acquisition engine.
   - Enforces HTTPS only, disallows redirects to insecure protocols, blocks private IP addresses (SSRF defense).
   - Writes to `.part` files in `storage/temp/downloads/<dataset_id>/`.
   - Streaming SHA-256 calculation and byte accounting.
   - Atomic promotion upon verified integrity.
   - Bounded retries with exponential backoff on network errors.

4. **`archive_extractor.py`**:
   - `SafeArchiveExtractor`:
   - Inspects ZIP and TAR archives without extracting.
   - Validates every member path: rejects relative traversal (`..`), absolute paths, Windows drive letters, and symlinks.
   - Checks uncompressed size before extraction to enforce the 10 GiB ceiling.
   - Streamed chunk extraction into `datasets/raw/<dataset_id>/` without overwriting existing files unless authorized.
   - Post-extraction disk size check.

5. **`video_validator.py`**:
   - `VideoDatasetValidator`:
   - Validates files using `backend.services.media_probe`.
   - Checks container magic bytes, video streams, codecs, resolutions, frame rates, and durations.
   - Detects exact duplicates via SHA-256.
   - Enforces cumulative dataset size limit.
   - Extracts and verifies `group_id` for identity tracking.
   - Generates standardized manifests conforming to `SampleMetadata`.

6. **CLI Tools (`scripts/`)**:
   - `scripts/dataset_acquisition.py`: CLI for downloading resources and batches.
   - `scripts/video_dataset_validator.py`: CLI for scanning, validating, and splitting video datasets.

---

## 5. Metadata Schema & Split Manifest Structure

### 5.1 Sample Metadata Record (`datasets/manifests/<dataset_id>/manifest.json`)
```json
{
  "sample_id": "ffpp_c23_000_003",
  "dataset_id": "ffpp_c23",
  "relative_path": "datasets/raw/ffpp_c23/manipulated_sequences/Deepfakes/c23/videos/000_003.mp4",
  "modality": "video",
  "file_size_bytes": 4512980,
  "sha256_hash": "a1b2c3d4e5f6...64hex",
  "label": "manipulated",
  "group_id": "000",
  "manipulation_type": "deepfake",
  "split": "train",
  "duration_seconds": 10.5,
  "media_metadata": {
    "video_codec": "h264",
    "width": 1920,
    "height": 1080,
    "fps": 25.0,
    "container_format": "mov,mp4,m4a,3gp,3g2,mj2"
  }
}
```

### 5.2 Group-Aware Leakage Prevention
To ensure forensic generalization, dataset splits are partitioned strictly by `group_id` (source video pair or human subject identity).
The system guarantees:

$$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Val}) = \emptyset$$
$$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Test}) = \emptyset$$
$$\text{Groups}(\text{Val}) \cap \text{Groups}(\text{Test}) = \emptyset$$

If metadata lacks `group_id` or an identity overlaps across partitions, `DatasetSplitter.validate_splits()` raises a `LeakageError` and fails the build.

---

## 6. How to Safely Acquire Official Datasets

### 6.1 Acquiring FaceForensics++ (c23 subset)
1. Submit an academic request using your institutional email at the [TUM FaceForensics benchmark page](https://kaldir.vc.in.tum.de/faceforensics_benchmark/).
2. Upon receipt of the download script and token, stage the download URL in a local JSON manifest (`datasets/metadata/ffpp_c23/download_manifest.json`).
3. Execute the acquisition tool with strict 10 GiB enforcement:
   ```bash
   python scripts/dataset_acquisition.py --dataset-id ffpp_c23 --manifest datasets/metadata/ffpp_c23/download_manifest.json --extract
   ```
4. Validate the acquired video streams and generate partition manifests:
   ```bash
   python scripts/video_dataset_validator.py --dataset-id ffpp_c23 --split --seed 42
   ```

### 6.2 Acquiring DFDC Preview
1. Log into Kaggle and accept the Deepfake Detection Challenge Preview terms.
2. Obtain Kaggle API credentials (`kaggle.json`) or download the `dfdc_train_part_00.zip` archive directly from the authorized link.
3. Ingest the archive safely:
   ```bash
   python scripts/dataset_acquisition.py --dataset-id dfdc_preview --url "<AUTHORIZED_HTTPS_URL>" --dest "dfdc_preview.zip" --extract
   ```
4. Validate and partition:
   ```bash
   python scripts/video_dataset_validator.py --dataset-id dfdc_preview --split --seed 42
   ```

---

## 7. Testing & Verification

The Step 07 test suite (`tests/test_step07_video_dataset.py`) verifies all 28 critical requirements:
- Downloads below, at, and exceeding the 10 GiB limit.
- Missing and deceptive `Content-Length` headers.
- Multi-file cumulative byte tracking.
- Resumed download tracking with existing `.part` bytes.
- Transient connection error retries.
- HTTPS enforcement and SSRF blocking.
- Safe ZIP and TAR extraction with Zip Slip, symlink, and member bomb defenses.
- FFprobe stream inspection on real synthetic MP4 video files.
- Duplicate detection and group leakage prevention.

To run all Step 07 tests:
```bash
pytest tests/test_step07_video_dataset.py -v
```

To run the complete repository regression test suite:
```bash
pytest
```
Result: **254 passed tests** (226 previous + 28 new Step 07 tests).

