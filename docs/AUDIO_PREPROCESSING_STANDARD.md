# DeepFake SecureBank — Audio Preprocessing & Forensic Feature Standard

**Document Version:** 1.0.0  
**Status:** Approved Engineering Specification (Step 10)  
**Authors:** Senior Machine Learning Engineer, Digital Signal Processing (DSP) Specialist  
**Scope:** Audio Ingestion, Decoding, Resampling, Dynamic Range Normalization, Voice Activity Detection (VAD), and Forensic Feature Representations.

---

## 1. Objective & Scope

In the DeepFake SecureBank pipeline, incoming audio streams from Video KYC sessions, step-up voice challenges, and transaction authorizations must be standardized before inference. Concurrently, training audio datasets must undergo identical deterministic preprocessing to eliminate distribution shift between training and production.

This document specifies:
1. Input audio container decoding and format validation.
2. Acoustic standardization parameters (sampling rate, bit depth, channel configuration).
3. Dynamic range normalization and peak scaling.
4. Voice Activity Detection (VAD) and silent audio handling.
5. Duration clipping, segmentation, and padding schemes.
6. Mathematical foundations and comparative trade-offs of acoustic forensic representations (LFCC, Mel-Spectrogram, CQCC, Raw Waveform).

---

## 2. Ingestion & Format Standardization

### 2.1 Target Standard Acoustic Representation

All audio payloads entering the forensic feature extraction pipeline must be converted to the canonical DeepFake SecureBank acoustic tensor standard:

| Parameter | Canonical Value | Rationale |
| :--- | :--- | :--- |
| **Sampling Rate ($f_s$)** | $16,000\text{ Hz (16 kHz)}$ | Captures acoustic frequencies up to the Nyquist rate ($8\text{ kHz}$), covering all fundamental speech formants and telephony bandwidth while minimizing compute overhead. |
| **Channels** | $1\text{ (Mono)}$ | Multichannel inputs are downmixed by averaging channels ($x_{\text{mono}} = \frac{1}{C}\sum_{c=1}^C x_c$) to remove stereo spatial artifacts. |
| **Bit Depth / Format** | $32\text{-bit floating point (float32)}$ | Normalized range $[-1.0, 1.0]$ preventing clipping or precision loss during digital filtering. |
| **Min Duration** | $0.5\text{ seconds}$ | Prevents uninformative sub-phoneme utterances from triggering false alarms. |
| **Max Duration** | $30.0\text{ seconds}$ | Hard upload ceiling preventing memory exhaustion during whole-file transforms. |
| **Canonical Analysis Window** | $3.0\text{ to }4.0\text{ seconds}$ | Standardized window for frame-level feature maps and neural acoustic classifiers. |

### 2.2 Container Decoding & Resampling Protocol

1. **Header & Magic-Byte Validation:** Prior to decoding, input files must match registered signatures for `.wav` (RIFF/WAVE), `.flac` (fLaC), or `.mp3` (ID3/MPEG sync).
2. **Deterministic Resampling:** When an input audio stream has $f_{\text{in}} \ne 16,000\text{ Hz}$, high-quality polyphase or band-limited sinc interpolation is applied with an anti-aliasing low-pass filter at $8,000\text{ Hz}$.
3. **Decimation Defense:** Downsampling high-resolution audio (e.g., 44.1 kHz or 48 kHz) without anti-aliasing introduces high-frequency mirror aliases that simulate vocoder artifacts; anti-aliasing filters are mandatory.

---

## 3. Dynamic Range Normalization & Silence Handling

### 3.1 Peak Normalization vs. Root-Mean-Square (RMS) Scaling

Acoustic recordings exhibit significant volume variance due to microphone gain, user proximity, and automatic gain control (AGC). 

1. **Peak Normalization:**
   $$x_{\text{peak\_norm}}(t) = \frac{x(t)}{\max(|x(t)|) + \epsilon}$$
   Scales the signal such that the absolute maximum peak amplitude is $1.0$ (or target headroom $-0.5\text{ dB}$).
2. **RMS / Loudness Normalization:**
   $$\text{RMS} = \sqrt{\frac{1}{N}\sum_{t=1}^N x^2(t)}, \quad x_{\text{rms\_norm}}(t) = x(t) \cdot \frac{\text{RMS}_{\text{target}}}{\text{RMS} + \epsilon}$$
   Normalizes the effective acoustic energy across diverse recording devices.

**DeepFake SecureBank Standard:** Apply peak normalization with a safety margin of $0.95$ (avoiding digital clipping), followed by silence-gated energy checking.

### 3.2 Handling Completely Silent or Corrupt Audio

1. **Energy Floor Check:** Compute average frame energy $E = \frac{1}{N}\sum_{t=1}^N x^2(t)$. If $E < 10^{-6}$ ($-60\text{ dBFS}$), the audio is classified as **Silent/Empty Payload** and rejected with `AudioValidationError("Audio signal contains insufficient acoustic energy (silent recording)")`.
2. **Infinite / NaN Defense:** Input tensors containing `NaN` or `Inf` are rejected immediately before any signal processing.

---

## 4. Voice Activity Detection (VAD)

### 4.1 Role in Anti-Spoofing & Deepfake Detection

In forensic speech analysis, unvoiced silence segments contain only background acoustic noise or DAC quantization noise. Feeding prolonged silence to an acoustic spoof detector:
- Distorts cepstral statistics.
- Dilutes vocoder artifacts concentrated during active voiced phonation.
- Increases latency and memory consumption.

### 4.2 Lightweight Energy & Zero-Crossing VAD Architecture

For deterministic, CPU-efficient execution without heavyweight external deep-learning models, DeepFake SecureBank implements a dual-metric frame-based VAD:

1. **Short-Time Energy (STE):**
   $$E_m = \sum_{n=0}^{N-1} x^2(m \cdot H + n) \cdot w(n)$$
   where $w(n)$ is a Hann analysis window of length $N = 400$ ($25\text{ ms}$ at $16\text{ kHz}$) and hop size $H = 160$ ($10\text{ ms}$).
2. **Zero-Crossing Rate (ZCR):**
   $$\text{ZCR}_m = \frac{1}{2(N-1)} \sum_{n=1}^{N-1} |\text{sgn}(x(m \cdot H + n)) - \text{sgn}(x(m \cdot H + n - 1))|$$
3. **Thresholding & Hysteresis:**
   - Active speech frames are identified where $E_m > \theta_{\text{energy}}$ and $\text{ZCR}_{\text{min}} < \text{ZCR}_m < \text{ZCR}_{\text{max}}$.
   - Minimum speech duration ($100\text{ ms}$) and silence overhang ($150\text{ ms}$) smoothing are applied to prevent clipping inter-word pauses.
4. **Output:** Returns active speech time-intervals $[t_{\text{start}}, t_{\text{end}}]$ and concatenated speech segments for feature extraction.

---

## 5. Acoustic Feature Representations: Comparative Analysis

| Feature Representation | Filter Bank / Scale | Strengths in Deepfake Forensics | Weaknesses / Limitations | Recommended Usage |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Frequency Cepstral Coefficients (LFCC)** | Linear Filter Bank across full Nyquist range ($0 - 8\text{ kHz}$) | **Gold Standard for Audio Deepfakes.** Equal resolution at high frequencies exposes neural vocoder spectral artifacts and phase discontinuities. | Sensitive to linear channel distortions and telephone band-pass effects. | **Primary Baseline Feature** for Step 11 & Step 12 |
| **Mel-Frequency Cepstral Coefficients (MFCC)** | Mel Scale (logarithmically compressed high frequencies) | Highly robust for legitimate speaker recognition and automatic speech recognition (ASR). | Compresses high frequencies where synthetic vocoder artifacts (checkerboard artifacts, harmonic distortion) are most prominent. | Secondary feature; combined with LFCC |
| **Constant Q Cepstral Coefficients (CQCC)** | Geometrically spaced filters (constant $Q = \frac{f}{\Delta f}$) | High spectral resolution at low frequencies; geometrically spaced temporal-frequency bins capture fundamental frequency ($F_0$) perturbations. | Computationally intensive; high matrix transformation latency on CPU. | Candidate for future ensemble model |
| **Log Mel-Spectrogram** | 2D Time-Frequency Mel-scaled energy | Directly compatible with 2D Computer Vision architectures (ResNet, MobileNet, EfficientNet). | High-frequency details are smoothed by Mel filterbank integration. | **Primary Visual/CNN Feature** for spectrogram backbones |
| **Raw Waveform (End-to-End)** | Direct 1D time-domain samples | Zero information loss; preserves phase information and sub-sample temporal anomalies (RawNet2, SincNet). | Higher sample dimensionality; requires larger training data to avoid overfitting; slow CPU training. | Reserved for future GPU-scaled stages |

---

## 6. Primary Feature Specifications for Step 11

### 6.1 Linear Frequency Cepstral Coefficients (LFCC)

The LFCC extraction pipeline operates as follows:
1. **Pre-Emphasis Filter:**
   $$y(t) = x(t) - \alpha x(t-1), \quad \alpha = 0.97$$
2. **Short-Time Framing & Windowing:**
   - Frame length: $25\text{ ms}$ ($400$ samples at $16\text{ kHz}$).
   - Hop length: $10\text{ ms}$ ($160$ samples at $16\text{ kHz}$).
   - Window: Hann window $w(n) = 0.5 \left(1 - \cos\left(\frac{2\pi n}{N-1}\right)\right)$.
3. **Power Spectrum (FFT):**
   $$S(m, k) = |X(m, k)|^2, \quad k = 0, \dots, N_{\text{FFT}}/2$$
   with $N_{\text{FFT}} = 512$ or $1024$.
4. **Linear Triangular Filter Bank:**
   - $B$ linearly spaced filters ($B = 40$ or $60$) spanning $0\text{ Hz}$ to $8,000\text{ Hz}$.
5. **Logarithmic Energy & Discrete Cosine Transform (DCT-II):**
   $$\text{LFCC}(m, p) = \sum_{b=1}^B \log(E(m, b)) \cdot \cos\left(\frac{\pi p (b - 0.5)}{B}\right)$$
   Retaining $P = 20$ static cepstral coefficients.
6. **Delta and Delta-Delta (Velocity & Acceleration):**
   - First-order derivatives ($\Delta$) and second-order derivatives ($\Delta\Delta$) are computed across time frames, producing a $(3 \times P) = 60$-dimensional feature vector per frame.
7. **Summary Statistics for Tabular/Linear Classifiers:**
   - Mean and standard deviation across time frames, producing an aggregated $120$-dimensional acoustic vector for CPU-compatible classification.

---

## 7. Compliance Checklist

- [x] Absolute dataset size limit: $\le 10,737,418,240\text{ bytes}$ ($10\text{ GiB}$).
- [x] Standard sampling rate: $16,000\text{ Hz}$ mono float32.
- [x] Zero external binary or heavy neural network dependencies for standard VAD.
- [x] Deterministic floating-point arithmetic with reproducible random seeds.
- [x] Speaker-disjoint partitioning preventing identity leakage.
- [x] Implemented in `ai/audio/preprocessing/feature_extractor.py` (Step 11) with LFCC primary features and optional Log-Mel secondary features.

