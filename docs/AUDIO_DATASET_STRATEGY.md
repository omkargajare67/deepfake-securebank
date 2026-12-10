# DeepFake SecureBank — Audio Dataset Strategy & Acquisition Architecture

**Document Version:** 1.0.0  
**Status:** Approved Engineering Specification (Step 10)  
**Authors:** Senior Machine Learning Engineer, Security Architect & Data Governance Lead  
**Scope:** Acoustic Deepfake Detection, Voice KYC Spoofing Defense, Speaker-Disjoint Partitioning, 10 GiB Limit Enforcement.

---

## 1. Executive Summary & Banking Context

In DeepFake SecureBank's multimodal biometric verification architecture, voice verification serves as a critical authentication factor alongside facial video analysis. Banking verification sessions (including Video KYC customer onboarding, high-value wire authorization, and remote credential recovery) are increasingly targeted by sophisticated synthetic voice attacks.

The acoustic threat environment encompasses:
1. **Text-to-Speech (TTS):** Parametric, unit-selection, and neural end-to-end speech synthesis (e.g., Tacotron2, FastSpeech2, VITS) capable of synthesizing arbitrary phrases in a target persona's voice.
2. **Voice Conversion (VC):** Any-to-one, one-to-one, and any-to-any spectral mapping transforms converting an attacker's vocalization into a legitimate customer's vocal timbre.
3. **Neural Vocoders:** Modern neural waveform synthesizers (HiFi-GAN, MelGAN, Parallel WaveGAN, WaveGlow, BigVGAN) that reconstruct high-fidelity time-domain audio from acoustic features, introducing subtle spectral artifacts in high-frequency bands.
4. **Commercial API Cloning Services:** Black-box commercial voice cloning engines (e.g., ElevenLabs, Resemble.ai, PlayHT) accessible to unsophisticated adversaries with minimal training audio.
5. **Acoustic Channel & Codec Degradation:** Telephony (G.711, AMR, AMR-WB) and VoIP streaming codecs (Opus, AAC) introducing lossy compression artifacts that obscure synthetic cues.

This document establishes the strategic foundation for audio dataset selection, acquisition safety, storage boundaries, and forensic preprocessing for DeepFake SecureBank.

---

## 2. Mandatory Absolute Dataset Size Limit (10 GiB)

In compliance with project-wide storage quotas and edge/laptop resource budgets (16 GB physical RAM, 206 GB available disk, CPU-first Intel Core Ultra 5 125H), every individual audio dataset is strictly bounded:

$$\text{MAX\_DATASET\_SIZE\_BYTES} = 10 \times 1024^3 = 10,737,418,240\text{ bytes (10 GiB)}$$

### Multi-Stage Enforcement Architecture

The 10 GiB ceiling is enforced across eight operational checkpoints:
1. **Pre-Download Registration:** Candidate datasets with advertised uncompressed footprints exceeding 10 GiB cannot be ingested without a verified subsetting plan.
2. **Pre-Flight HTTP Check:** HTTP `Content-Length` headers are checked against the remaining dataset quota prior to reading the response body.
3. **Streaming Chunk Counter:** Incoming stream bytes are counted in 64 KiB buffers; if the cumulative counter reaches $10,737,418,240$ bytes, the connection is instantly aborted and `.part` files are deleted.
4. **Multi-File Cumulative Accounting:** For multi-part or multi-file archives, total aggregate bytes across all downloaded segments are tracked against the 10 GiB budget.
5. **Resumed Download Accounting:** Prior to issuing an HTTP `Range` request, existing bytes in `.part` files are tallied against the limit.
6. **Pre-Extraction Archive Inspection:** Tar and Zip headers are traversed to sum uncompressed member sizes before extracting any file to disk. Any archive expanding beyond 10 GiB is rejected.
7. **Post-Extraction Disk Audit:** Physical disk consumption of extracted files is walked and audited.
8. **Inventory & Manifest Validation:** The manifest generation pipeline calculates exact byte counts and asserts that total dataset size does not exceed 10 GiB.

---

## 3. Audio Deepfake & Spoofing: Candidate Dataset Evaluation

### 3.1 Systematic Evaluation Matrix

| Metric / Parameter | ASVspoof 2019 LA | ASVspoof 2021 LA | ASVspoof 2021 DF | WaveFake (2021) | In-the-Wild Audio (2022) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Domain** | Logical Access (TTS & VC) | Transmission Channels (VoIP/PSTN) | In-the-Wild Compressed Spoofs | Neural Vocoder Architectures | Uncontrolled Celebrity/Public Figures |
| **Acoustic Format** | 16-bit FLAC, 16 kHz mono | 16-bit FLAC / Lossy variants | Varied lossy compressed FLAC/m4a | 16-bit WAV, 16 kHz mono | MP3 / WAV, varied sampling rates |
| **Total Utterances** | 121,461 utterances | ~180,000 utterances | >600,000 utterances | 117,985 utterances | 31,779 utterances |
| **Attack Techniques** | 19 TTS/VC systems (A01–A19) | Modern neural TTS, VC, telephony | Heterogeneous algorithms & codecs | 6 neural vocoders (HiFi-GAN, etc.) | Commercial TTS engines (ElevenLabs) |
| **Speaker Ground Truth** | Clean speaker IDs for disjointness | Preserved speaker metadata | Anonymized / unmapped keys | Fixed source speakers (LJSpeech/JSUT) | Public speaker identities |
| **Uncompressed Size** | **~6.5 GB** (Train+Dev: ~2.8 GB) | **~11.5 GB** (exceeds limit without split) | **>100 GB** (severely exceeds limit) | **~2.8 GB** | **~3.1 GB** |
| **10 GiB Compliant?** | **YES** (full or partitioned) | **NO** (requires sub-partitioning) | **NO** (requires radical subsetting) | **YES** (fits comfortably) | **YES** (fits comfortably) |
| **Licensing** | CC BY 4.0 (Open Academic) | CC BY 4.0 (Open Academic) | CC BY 4.0 (Open Academic) | MIT License (Open Source) | Academic Research Only |
| **Access Source** | Edinburgh DataShare / Zenodo | Zenodo / ASVspoof Consortium | Zenodo / ASVspoof Consortium | Zenodo / GitHub | Zenodo / GitHub |
| **Suitability Role** | **Primary Baseline Benchmark** | **Channel Robustness Testing** | **Not Suitable for Local Laptop** | **Secondary Vocoder Evaluation** | **Out-of-Domain Zero-Shot Test** |

---

### 3.2 In-Depth Candidate Analysis

#### 1. ASVspoof 2019 Logical Access (LA) — Primary Baseline Recommendation
- **Structure:**
  - `LA_train`: 2,580 bonafide, 22,800 spoof (20 speakers).
  - `LA_dev`: 2,548 bonafide, 22,296 spoof (20 speakers, disjoint from train).
  - `LA_eval`: 7,355 bonafide, 63,882 spoof (67 speakers, disjoint from train/dev).
- **Attacks Represented:**
  - Known attacks (Train/Dev): A01–A06 (4 neural/waveform concatenation TTS, 2 voice conversion algorithms).
  - Unknown attacks (Eval): A07–A19 (advanced neural models, waveform filtering, unknown vocoders).
- **Strengths:** Established gold-standard benchmark in acoustic forensics; provides official evaluation keys and ground-truth speaker metadata; fits within the 10 GiB quota (~6.5 GB uncompressed).
- **Limitations:** Audio is clean studio quality (16 kHz FLAC) without telephony/VoIP channel degradation.

#### 2. ASVspoof 2021 Logical Access (LA) & Deepfake (DF)
- **Structure:** Evaluates robustness against lossy compression (Opus, AAC) and transmission channel distortion.
- **Size Assessment:**
  - 2021 LA uncompressed audio is ~11.5 GB. While realistic, ingesting the entire dataset violates the mandatory 10 GiB ceiling.
  - 2021 DF exceeds 100 GB and contains over 600,000 audio files, creating severe I/O and RAM bottlenecks.
- **Policy:** The full ASVspoof 2021 datasets are **rejected** for local ingestion. If utilized in subsequent cloud stages, a deterministically sampled 5 GB subset bounded by speaker identities will be specified.

#### 3. WaveFake (2021) — Secondary Generalization Recommendation
- **Structure:** 117,985 audio clips generated from LJSpeech (English, single female speaker) and JSUT (Japanese) using 6 modern neural vocoders:
  1. MelGAN
  2. Parallel WaveGAN
  3. Multi-band MelGAN
  4. HiFi-GAN
  5. WaveGlow
  6. Full-band MelGAN
- **Strengths:** Compact storage footprint (~2.8 GB total); systematically isolates vocoder artifacts without confounding phonetic variability; MIT open-source license.
- **Role:** Generalization testbed to evaluate whether classifiers trained on ASVspoof 2019 can generalize to modern GAN-based neural vocoders.

#### 4. In-The-Wild Audio Deepfake (2022) — Out-of-Domain Benchmark
- **Structure:** 31,779 clips collected from social media, news broadcasts, and YouTube featuring public figures, politicians, and celebrities.
- **Size Assessment:** ~3.1 GB uncompressed audio.
- **Strengths:** Captures unconstrained acoustic backgrounds, variable room reverberation, and modern commercial voice cloning engines (ElevenLabs).
- **Role:** Secondary holdout set for out-of-domain evaluation in Step 12.

---

## 4. DeepFake SecureBank Audio Ingestion Strategy

### 4.1 Selected Dataset Portfolio

To maximize model performance and maintain strict adherence to storage constraints:

1. **Primary Development & Training Dataset:** **ASVspoof 2019 Logical Access (LA)**
   - Target Partitions: `LA_train` (~700 MB compressed / ~1.4 GB uncompressed) and `LA_dev` (~700 MB compressed / ~1.4 GB uncompressed).
   - Total Staged Size: ~2.8 GB uncompressed (well below the 10 GiB ceiling).
   - Purpose: Primary feature extraction, baseline model training (Step 11), and in-domain evaluation.
2. **Secondary Generalization Dataset:** **WaveFake (HiFi-GAN & MelGAN subsets)**
   - Target Partitions: English LJSpeech vocoder subsets (~1.5 GB uncompressed).
   - Purpose: Zero-shot cross-generator evaluation to measure acoustic artifact transferability.
3. **Storage Quota Allocation on Drive `D:\`:**
   - Raw Audio Storage: ~4.3 GB (ASVspoof 2019 LA Train/Dev + WaveFake subset).
   - Extracted Forensic Features (LFCC / Spectrogram caches): ~3.0 GB.
   - Total Allocation: ~7.3 GB $\le$ 10 GiB limit.

---

## 5. Speaker-Disjoint & Leakage-Resistant Partitioning

### 5.1 The Speaker Leakage Hazard in Voice KYC

In biometric speaker verification and acoustic deepfake detection, **speaker identity leakage is a fatal methodological error**. If the same speaker's voice appears in both the training set and the test set:
- The classifier may learn speaker-specific vocal tract characteristics (pitch, formant frequencies, accents) rather than genuine vs. spoof forensic cues.
- The model reports artificially high accuracy on the test set while catastrophically failing on unseen banking customers in production.

### 5.2 Deterministic Disjoint Partitioning Rules

1. **Speaker ID Containment:** Every audio sample must be associated with a verified `speaker_id` (or `group_id`).
2. **Disjoint Sets:** $\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Val}) = \emptyset$, $\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Test}) = \emptyset$, and $\text{Speakers}(\text{Val}) \cap \text{Speakers}(\text{Test}) = \emptyset$.
3. **Stratified Label Balancing:** The partitioning algorithm groups utterances by speaker, then allocates speaker clusters into splits to approximate the target split ratio (e.g., 70% train, 15% validation, 15% test) while preserving genuine-to-spoof proportions within each split.
4. **Attack Generalization Partitioning:** Known attack types (e.g., A01–A06) are restricted to train/val, while unseen attack types (e.g., A07–A19) are held out exclusively for test splits.

---

## 6. Current Acquisition Status

In accordance with Step 10 policy:
- **NO REAL AUDIO DATASETS HAVE BEEN DOWNLOADED OR ACQUIRED.**
- Automated download scripts remain in **dry-run / planning mode**.
- Real-data ingestion requires explicit administrative approval, license confirmation, and user credential staging.
- All testing within Step 10 is executed against synthetic fixtures and procedural audio generators to ensure 100% deterministic, hermetic verification without external network dependency.

