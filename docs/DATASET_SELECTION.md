# DeepFake SecureBank — Dataset Selection & Acquisition Strategy

**Document Version:** 1.0.0  
**Status:** Approved Specification (Step 02)  
**Authors:** Senior Machine Learning & Cybersecurity Architecture Team  
**Scope:** Video Deepfake Detection, Acoustic Spoofing Detection, Presentation Attack Benchmarking.

---

## 1. Executive Summary & Objective

DeepFake SecureBank requires rigorous, diverse, and legally compliant research datasets to train and evaluate its multimodal forensic models. In banking identity verification and Video KYC, models face an adversarial environment characterized by:
1. Diverse facial manipulation paradigms (face swapping, facial reenactment, diffusion-generated faces, and expression synthesis).
2. Advanced acoustic synthesis (neural vocoders, text-to-speech [TTS], and voice conversion [VC]).
3. Environmental and compression variability (variable webcam frame rates, lossy H.264/H.265 video compression, mobile audio codecs, and background noise).
4. Strict generalization requirements where evaluation must occur on unseen identities and manipulation algorithms.

This document systematically analyzes candidate datasets, evaluates their technical and legal suitability, and defines our concrete dataset strategy optimized for our development environment (16 GB RAM, 206 GB available disk, Intel Core Ultra 5 125H CPU with integrated Intel Arc graphics).

---

## 2. Video Deepfake Detection: Candidate Dataset Analysis

### 2.1 Candidate Evaluation Matrix

| Dataset | Primary Focus | Total Clips | Video Format & Compression | Manipulation Methods | Licensing & Access | Storage Footprint | Suitability for Laptop |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FaceForensics++ (FF++)** *(TUM, 2019)* | Benchmark forensics with multiple compressions | ~5,000 videos (1,000 real, 4,000 manipulated + FaceShifter) | MP4 (H.264); Raw, c23 (light compression), c40 (heavy compression) | Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter | Academic agreement form to TUM (Strictly Non-Commercial) | c23: ~12–15 GB per method (~60 GB full c23); Raw: >100 GB | **Recommended (c23 subset)** for initial multi-attack training |
| **Celeb-DF v2** *(Univ. at Albany, 2020)* | High-visual-quality deepfakes with reduced visual artifacts | 6,229 clips (590 real celebrity YouTube, 5,639 synthetic, 518 official test) | MP4 (H.264, standard YouTube quality) | Improved Deepfake synthesis algorithm targeting edge/color blending artifacts | Academic license agreement form to Albany SUN | ~23 GB total | **Recommended** for secondary cross-dataset generalization testing |
| **DFDC Preview** *(Meta / AWS, 2019)* | Early preview of the Deepfake Detection Challenge | 5,214 clips (1,131 real from 66 paid actors, 4,083 fake) | MP4 (various resolutions & lighting) | Two undisclosed face-swap architectures | Creative Commons / Kaggle Non-Commercial | ~4.2 GB compressed | **Recommended** for rapid prototyping & pipeline validation |
| **DFDC Full** *(Meta / AWS, 2020)* | Massive challenge dataset with diverse demographics | 128,154 clips (from 3,426 consenting actors) | MP4, variable frame rates and compression | Multiple face swaps, voice swap, audio-visual desync | Kaggle Competition terms / Meta Research License | ~470 GB compressed (>1 TB uncompressed) | **Not Feasible for Local Laptop**. Exceeds disk capacity (206 GB free). Reserved for cloud cluster. |
| **DeeperForensics-1.0** *(NTU Singapore, 2020)* | Real-world perturbations on high-realism swaps | 60,000 clips (50,000 real, 10,000 manipulated + 7 perturbations) | MP4 (1080p, 7 perturbation levels) | Deepfake Variational Autoencoder (DF-VAE) | Academic request form to NTU MMLab | ~300 GB | **Too Large for Immediate Local Use**. Perturbation subset may be sampled later. |
| **WildDeepfake** *(2020)* | In-the-wild web collection | 7,314 clips (extracted from internet videos) | Varied formats and quality | Uncontrolled diverse web synthesis tools | Academic research only | ~10 GB | **Optional** for in-the-wild benchmarking. |

---

## 3. Audio Deepfake & Speech Spoofing: Candidate Dataset Analysis

### 3.1 Candidate Evaluation Matrix

| Dataset | Primary Focus | Audio Clips | Acoustic Formats | Synthesis & Spoof Algorithms | Licensing & Access | Storage Footprint | Suitability for Laptop |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASVspoof 2019 LA (Logical Access)** | Text-to-Speech (TTS) & Voice Conversion (VC) | 121,461 total utterances (25.3k train, 24.8k dev, 71.2k eval) | 16-bit FLAC, 16 kHz mono | 19 distinct TTS/VC algorithms (A01–A06 known in train/dev; A07–A19 in eval) | Open Academic Access via Edinburgh DataShare (CC BY 4.0) | ~15 GB uncompressed | **Primary Recommendation** for foundational acoustic model training and official EER benchmark |
| **ASVspoof 2021 LA / DF** | Acoustic channels, lossy codecs (VoIP/telephony), in-the-wild audio | LA: ~180k clips; DF: ~600k clips | 16-bit FLAC / compressed formats | Modern neural vocoders, lossy transmission (Opus, AAC, G.711) | Open Academic Access (CC BY 4.0) via Zenodo / Edinburgh | LA: ~11 GB; DF: ~25 GB | **Recommended (LA)** for testing transmission robustness |
| **WaveFake** *(2021)* | Systematic coverage of modern neural vocoders | 117,985 clips (LJSpeech & JSUT architectures) | 16-bit WAV, 16 kHz | 6 neural vocoders (HiFi-GAN, MelGAN, Parallel WaveGAN, WaveGlow, etc.) | Open Access on Zenodo (MIT License) | ~10 GB uncompressed | **Recommended** for targeted neural vocoder artifact detection |
| **In-the-Wild Audio Deepfake** *(2022)* | Uncontrolled real-world political & celebrity voice fakes | 31,779 clips (20.8k real, 10.9k fake from public figures) | MP3 / WAV, varied sampling rates | Commercial TTS APIs (ElevenLabs, Resemble.ai, etc.) | Research use only (GitHub/Zenodo) | ~3 GB | **Recommended** for secondary zero-shot evaluation |

---

## 4. Hardware Constraints & Practical Strategy for Local Development

### 4.1 Local Hardware Realities
- **Host System:** Windows 11 on Intel Core Ultra 5 125H (14 cores, 18 logical threads).
- **RAM:** 16 GB physical RAM (~6.3 GB headroom currently available for worker pipelines).
- **Available Storage:** 206.7 GB free on project drive `D:\`.
- **Compute:** Integrated Intel Arc GPU. Dedicated CUDA hardware is **not locally available**.

### 4.2 Initial Dataset Strategy & Staged Ingestion
To maintain high scientific validity without overloading local memory or exhausting disk space:

1. **Step 06 & 07 (Video Preparation):**
   - **Prototyping & Pipeline Smoke Tests:** Acquire and stage the **DFDC Preview** subset (~4.2 GB, 5,214 clips) or a 100-video balanced sample of **FaceForensics++ c23**.
   - **Primary Model Training (Step 08):** Use **FaceForensics++ (c23 compression)** with balanced splits across real and 4 manipulation methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures). Extract faces on-the-fly or cache uniformly sampled face crops (e.g., 10 frames per video) rather than caching millions of uncompressed full-frame PNGs.
   - **External Generalization Testing (Step 09):** Hold out **Celeb-DF v2 (official test split, 518 clips)** strictly for zero-shot cross-dataset evaluation.

2. **Step 10 & 11 (Audio Preparation):**
   - **Primary Model Training:** Use **ASVspoof 2019 Logical Access (LA)** subset. Features (LFCC and Mel-spectrograms) will be extracted in streaming batches and cached as compact FP16 or INT8 quantized arrays.
   - **Generalization Testing (Step 12):** Evaluate against **WaveFake (HiFi-GAN / MelGAN subsets)** to verify detection of modern neural vocoder architectures.

3. **Storage Allocation Budget on Drive `D:\`:**
   - Raw Video Staging (FF++ c23 + DFDC Preview): ~25 GB.
   - Processed Video Crops (FP16 cached arrays): ~15 GB.
   - Raw Audio Staging (ASVspoof 2019 LA + WaveFake): ~25 GB.
   - Acoustic Features (Spectrogram tensors): ~10 GB.
   - Checkpoints, Models, and Artifacts: ~5 GB.
   - **Total Projected Storage Footprint:** ~80 GB (well within the 206 GB free limit, leaving >120 GB margin for OS paging and build caches).

---

## 5. Licensing, Ethics, and Governance Matrix

| Dataset | Permitted Use | Commercial Rights | Access Mechanism | Action Required Before Acquisition |
| :--- | :--- | :--- | :--- | :--- |
| **FaceForensics++** | Academic / Research Only | Prohibited | Submit Google Form to TUM / wait for download script token | Complete TUM form with institutional affiliation |
| **Celeb-DF v2** | Research & Educational | Prohibited | Submit signed Release Agreement to Albany SUN | Submit formal application to SUNY Albany |
| **DFDC Preview** | Research & Academic | Prohibited | AWS / Kaggle terms of use | Direct download via Kaggle CLI |
| **ASVspoof 2019 LA** | Open Academic / Research | Non-Commercial (CC BY 4.0) | Direct download via Edinburgh DataShare | Immediate access available |
| **WaveFake** | Open Research & Benchmark | Open Source (MIT License) | Direct download via Zenodo repository | Immediate access available |

## 7. Step 10 Implementation & Audio Ingestion Strategy

As established in Step 10:
1. **Mandatory 10 GiB Limit:** All audio datasets are strictly bounded by $10\text{ GiB} = 10 \times 1024^3 = 10,737,418,240\text{ bytes}$ (`MAX_DATASET_SIZE_BYTES`), verified at all acquisition stages.
2. **ASVspoof 2019 LA Strategy:** Primary training dataset (~6.5 GB uncompressed audio) naturally complies with the 10 GiB ceiling and serves as the baseline benchmark for TTS and voice conversion detection.
3. **WaveFake Strategy:** Secondary generalization dataset (~2.8 GB uncompressed) complies with the 10 GiB ceiling and benchmarks neural vocoder artifact detection (HiFi-GAN, MelGAN, etc.).
4. **ASVspoof 2021 DF Strategy:** Exceeds 100 GB; rejected for local acquisition without curated sub-partitioning.
5. **Zero Identity Leakage:** All audio partitions enforce strict speaker containment ($\text{Speakers}(\text{Train}) \cap \text{Speakers}(\text{Val}) = \emptyset$, etc.).
6. **Current Ingestion Status:** Automated download infrastructure is in dry-run/planning mode. No real audio dataset has been acquired in Step 10.
7. **Detailed Documentation:** Refer to `docs/AUDIO_DATASET_STRATEGY.md` and `docs/AUDIO_PREPROCESSING_STANDARD.md`.

