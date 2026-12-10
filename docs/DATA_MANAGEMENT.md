# DeepFake SecureBank — Data Management & Ingestion Specification

**Document Version:** 1.0.0  
**Status:** Mandatory Data Architecture Specification (Step 02)  
**Applies To:** All media acquisition, preprocessing, manifestation, and model training workflows.

---

## 1. Directory Structure and Storage Conventions

All datasets within DeepFake SecureBank must strictly adhere to the standardized directory layout under `datasets/`. Raw data is treated as immutable read-only records. Processed features are versioned, reproducible, and decoupled from binary repositories.

```
datasets/
├── raw/                      # Pristine original downloads (IMMUTABLE, excluded from Git)
│   ├── video/
│   │   ├── ffpp_c23/         # E.g., FaceForensics++ raw archives & unpacked media
│   │   └── dfdc_preview/     # E.g., DFDC preview MP4 files
│   └── audio/
│       ├── asvspoof2019_la/  # E.g., ASVspoof 2019 Logical Access FLAC files
│       └── wavefake/         # E.g., WaveFake vocoder WAV files
│
├── processed/                # Extracted and normalized features (reproducible from raw)
│   ├── video/
│   │   └── faces_aligned/    # Cropped, aligned facial ROI tensors/arrays
│   └── audio/
│       ├── spectrograms/     # Mel-spectrogram & LFCC feature arrays
│       └── vad_trimmed/      # Voice-activity-detected trimmed audio clips
│
├── manifests/                 # Version-controlled split and indexing manifests (CSV / JSON)
│   ├── video_train_manifest.json
│   ├── video_val_manifest.json
│   ├── video_test_manifest.json
│   ├── audio_train_manifest.json
│   ├── audio_val_manifest.json
│   └── audio_test_manifest.json
│
└── metadata/                  # Provenance, licensing, label mappings, and SHA-256 catalogs
    ├── provenance/            # Dataset acquisition source cards, DOI, license texts
    ├── protocols/             # Official benchmark protocol files (e.g. ASVspoof protocol TXTs)
    └── checksums/             # Official archive SHA-256 and MD5 verification files
```

### 1.1 Ingestion Rules
1. **Immutability of Raw Media:** Files inside `datasets/raw/` must never be edited, renamed, or modified in-place. If transcoding or resampling is needed, the output must be written to `datasets/processed/`.
2. **Relative Path Portability:** All manifests must record file paths relative to the project root (e.g., `datasets/raw/video/ffpp_c23/000.mp4`), never system-specific absolute paths (`D:\EDI\...` or `/home/...`).
3. **Preservation of Official Protocols:** If a dataset provides official benchmark partitions (e.g., ASVspoof `ASVspoof2019_LA_cm_protocols`), the official protocol must be stored verbatim under `datasets/metadata/protocols/` and used as ground truth for split allocation.

---

## 2. Metadata Schema Specification

Every registered dataset sample must conform to the following JSON schema. This schema ensures that video, audio, and multimodal pipelines process uniform metadata across heterogeneous sources.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "DeepFakeSecureBank_SampleMetadata",
  "type": "object",
  "required": [
    "sample_id",
    "dataset_id",
    "relative_path",
    "modality",
    "file_size_bytes",
    "sha256_hash",
    "label",
    "group_id"
  ],
  "properties": {
    "sample_id": {
      "type": "string",
      "description": "Unique identifier for this sample within the project"
    },
    "dataset_id": {
      "type": "string",
      "description": "Originating dataset (e.g., ffpp_c23, celeb_df_v2, asvspoof2019_la)"
    },
    "relative_path": {
      "type": "string",
      "description": "Path relative to repository root using forward slashes"
    },
    "modality": {
      "type": "string",
      "enum": ["video", "audio", "multimodal", "image"]
    },
    "file_size_bytes": {
      "type": "integer",
      "minimum": 0
    },
    "sha256_hash": {
      "type": "string",
      "pattern": "^[a-f0-9]{64}$"
    },
    "label": {
      "type": "string",
      "enum": ["genuine", "manipulated", "unknown"]
    },
    "manipulation_type": {
      "type": ["string", "null"],
      "description": "Specific attack algorithm (e.g., deepfakes, face2face, tts_tacotron, vc_cyclegan, null for genuine)"
    },
    "group_id": {
      "type": "string",
      "description": "Disjoint grouping identifier: subject ID, speaker ID, or original source video ID"
    },
    "split": {
      "type": ["string", "null"],
      "enum": ["train", "val", "test", null]
    },
    "duration_seconds": {
      "type": ["number", "null"]
    },
    "media_metadata": {
      "type": "object",
      "description": "Modality-specific technical attributes (fps, resolution, audio_sample_rate_hz, channels)"
    }
  }
}
```

---

## 3. Data Integrity & Deduplication Protocols

### 3.1 Checksum Integrity
- All raw archives and extracted files must be hashed using standard SHA-256.
- Hashing must use **chunked 64 KB block streaming** to guarantee that files larger than system RAM (e.g. 5 GB video files) can be verified without memory spikes.

### 3.2 Duplicate Detection Strategy
- **Exact Cryptographic Duplicates:** Identified when two relative paths share an identical SHA-256 hash. The inventory utility must flag exact duplicates. If duplicate genuine clips exist across different folders, they must be deduplicated before split partitioning.
- **Semantic / Perceptual Duplicates:** Video re-encodings (e.g., same video compressed at c23 and c40) or audio transcoded from FLAC to MP3 have distinct cryptographic hashes despite containing identical underlying biometric content. In accordance with Section 4, these share a common `group_id` (original source video or speaker ID) to prevent partition contamination.

---

## 4. Leakage-Resistant Data Splitting Principles

In biometric forensics, standard random sample splitting produces catastrophic data leakage. If a model trains on frames from an actor's video and is evaluated on other frames from the same video or other videos of the same actor, the model learns actor identity, lighting, and camera signatures rather than generalizable manipulation features.

### 4.1 Strict Group Disjointness Rules
1. **Identity & Source Grouping:** Samples are grouped by `group_id`.
   - For Video: `group_id` must represent the original human identity (or source video pair if identity is unknown).
   - For Audio: `group_id` must represent the source speaker ID (`speaker_id`).
2. **Partition Invariance:** 
   $$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Val}) = \emptyset$$
   $$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Test}) = \emptyset$$
   $$\text{Groups}(\text{Val}) \cap \text{Groups}(\text{Test}) = \emptyset$$
3. **Class Stratification:** After clustering samples by `group_id`, split assignments must balance the ratio of `genuine` to `manipulated` samples across Train, Val, and Test.
4. **Deterministic Reproducibility:** Every generated split manifest must record the random seed (`split_seed`), algorithm name, generation timestamp, and group cluster counts.

---

## 5. Dataset Acquisition & Ingestion Procedure

When datasets are acquired in future steps (Step 06 onwards), the following 7-step procedure is mandatory:

```
[1. Verify License & Agreement] ──> Obtain required token or signed release form.
               │
               ▼
[2. Pre-Check Disk Space] ────────> Execute `scripts/dataset_inventory.py` to confirm
                                     required free space >= 2.5x the compressed archive size.
               │
               ▼
[3. Download into Temp/Staging] ──> Download archives into `temp/downloads/`.
               │
               ▼
[4. Verify Archive Checksum] ─────> Verify SHA-256 against official published hashes.
               │                     Halt immediately if checksum mismatch occurs.
               ▼
[5. Safe Non-Overwriting Extract] ─> Extract into `datasets/raw/<modality>/<dataset_name>/`.
                                     Never extract with overwrite flags.
               │
               ▼
[6. Generate Raw Inventory] ──────> Run `python scripts/dataset_inventory.py --dir datasets/raw/`
                                     Confirm zero zero-byte files, count total items.
               │
               ▼
[7. Build Metadata & Manifests] ──> Run `python scripts/dataset_integrity.py` to catalog
                                     hashes, verify labels against official protocols,
                                     and generate initial immutable manifests.
```

---

## 6. Resource Limits & Streaming Architecture

To run smoothly on the Intel Core Ultra 5 125H laptop (16 GB RAM, 206 GB storage):
1. **Zero Global Memory Loading:** Utilities must process files as streams or generator pipelines (`os.scandir`). Never load full directories of binary blobs or high-res video frames into Python lists.
2. **Batch Preprocessing:** Video frames and audio spectrograms must be processed in bounded batches of 8 to 16 files, flushing processed tensors to disk and invoking Python garbage collection (`gc.collect()`).
3. **Storage Quota Enforcement:** The total footprint of `datasets/` must not exceed 90 GB without explicit architectural authorization.
4. **Absolute 10 GiB Per-Dataset Limit:** Every individual dataset is strictly capped at $10\text{ GiB} = 10 \times 1024^3 = 10,737,418,240\text{ bytes}$ (`MAX_DATASET_SIZE_BYTES`), enforced across 8 operational stages (pre-download metadata, HTTP Content-Length header, active chunk streaming, multi-file cumulative tracking, partial resume checks, pre-extraction archive headers, post-extraction directory audits, and final inventory/manifest verification). Refer to `docs/VIDEO_DATASET_PREPARATION.md` and `docs/AUDIO_DATASET_STRATEGY.md`.
5. **Speaker-Disjoint Audio Partitioning:** In audio datasets, speaker overlap between partitions is prohibited to prevent acoustic identity leakage. Refer to `docs/AUDIO_PREPROCESSING_STANDARD.md`.
