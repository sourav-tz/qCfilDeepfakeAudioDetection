# System Architecture: Provenance-Conditioned Cross-View Quantum Intelligence-based Deepfake Acoustic Classifier (PCV-QCFIL)

> **Framework Continuity:** Extends **Q-CFIL** (*Quantum Cross-Feature Interaction Learning*) using Dr. Deepika Saxena's 6-step **Provenance-Conditioned Cross-View Quantum Intelligence** workflow.

---

## 1. End-to-End 6-Step Workflow

```mermaid
flowchart TD
    A["Audio Segment (16 kHz Mono, 3.0 s)"] --> S1["Step 1: Multi-View Feature Extraction<br/>(Spectral + Temporal + Prosodic + Semantic)"]
    M["Container & Device Metadata<br/>(Device Auth, Signature, Timestamp, SHA-256)"] --> S2["Step 2: Provenance-Conditioned<br/>Quantum Encoding & Verification"]

    S1 -->|"View-Specific Train-Only PCA + [0, pi] Angles"| ENC["Provenance-Conditioned<br/>Quantum State |psi(x, m)>"]
    S2 -->|"Provenance Conditioning Vector (4D)"| ENC
    S2 -->|"Verified Provenance Status (Valid / Invalid / Unverified)"| S5

    ENC --> S3["Step 3: Cross-View Quantum Learning<br/>(Structured Entanglement PQC + Pauli-Z Readout)"]
    S3 -->|"Spoof Logit + Quantum Embedding"| S4["Step 4: Uncertainty Estimation<br/>(MC/Shot Disagreement + Mahalanobis OOD)"]
    S4 -->|"p_spoof, Disagreement, OOD Score"| S5["Step 5: Four-Level Trust Decision<br/>(Trusted / Untrusted / Confirmed DeepFake / Uncertain)"]
    S5 --> S6["Step 6: Outcome<br/>Segment & Recording-Level Trust Reports (JSON / CSV)"]
```

---

## 2. Step-by-Step Technical Specification

### Step 1 — Multi-View Feature Extraction (`src/qcfil/features/multiview.py`)
Every standardized 16 kHz, 3.0 s audio segment (`load_and_standardize_audio`, `segment_audio`) is decomposed into **four complementary acoustic views**:

| View | Extracted Frame Descriptors | Utterance/Segment Aggregation | Why It Matters |
|---|---|---|---|
| **Spectral** | 3 Log-Mel band envelopes, 12 LFCCs, spectral centroid/roll-off/bandwidth, phase instantaneous-frequency & group-delay spread | Mean, std, 10th & 90th percentiles | Captures vocoder/synthesis spectral artefacts & phase instabilities |
| **Temporal** | RMS energy, energy velocity (`Δ`), energy acceleration (`Δ²`), zero-crossing rate, onset envelope strength, duration | Mean, std, 10th & 90th percentiles | Captures micro-temporal amplitude & envelope discontinuities |
| **Prosodic** | `YIN` F0 contour (`50–500 Hz`), energy-gated voiced/unvoiced ratio, F0 IQR, F0 `|Δ|` mean, voiced-transition rate, voiced energy ratio | Pitch & rhythm summary statistics | Captures unnatural pitch contours and breathing/cadence anomalies |
| **Semantic** | First 8 MFCCs & `ΔMFCC` trajectories, spectral contrast, spectral flatness, `2–8 Hz` syllabic modulation ratio & entropy | Mean, std, 10th & 90th percentiles + modulation metrics | Captures articulatory-phonetic coherence and syllabic flow |

**Leakage-Free Compression (`ViewSpecificFeaturePipeline`):**
Each view fits its own `StandardScaler`, `PCA(n_components=dims_per_view)`, and `MinMax[0, π]` scaler **strictly on the training partition**:
- **4-Qubit Prototype (`dims_per_view = 1`):** `q0=Spectral, q1=Temporal, q2=Prosodic, q3=Semantic`.
- **8-Qubit Full Model (`dims_per_view = 2`):** `(q0,q1)=Spectral, (q2,q3)=Temporal, (q4,q5)=Prosodic, (q6,q7)=Semantic`.

---

### Step 2 — Provenance-Conditioned Quantum Encoding (`src/qcfil/provenance/verifier.py`)
`ProvenanceVerifier` validates four metadata signals without leaking ground-truth audio labels:
1. **Device Authentication:** Trusted `device_id` and `certificate_id` registry check.
2. **Digital Signature Validity:** HMAC-SHA256 verification over `device_id | certificate_id | timestamp | sha256(audio)`.
3. **Timestamp Consistency:** Non-stale epoch validation bounded by `max_clock_skew_sec`.
4. **Payload Integrity:** Constant-time SHA-256 comparison against the audio buffer.

Outputs:
- `status ∈ {"Valid", "Invalid", "Unverified"}` (passed directly to **Step 5**).
- `conditioning_vector ∈ [0, 1]^4` (passed to **Step 3** quantum encoding).

In **`neutral` benchmark mode** (used on ASVspoof 2019 LA / WaveFake / ASVspoof 2021 DF where cryptographic headers do not exist), `conditioning_vector = [0.5, 0.5, 0.5, 0.5]` produces **zero phase modulation**, ensuring purely acoustic, leakage-free evaluation.

**Quantum Encoding Gate Sequence per Qubit $i$:**
$$|\psi_{\text{enc}}(x, m)\rangle = \bigotimes_{i=0}^{n-1} R_Z(\delta_i(m))\, R_Y(\phi_i(x))\, |0\rangle$$
where $\phi_i(x) \in [0, \pi]$ are train-calibrated acoustic angles and $\delta_i(m) = \frac{\pi}{2}\tanh(W_{\text{prov}}(m - 0.5))_i$ is zero under neutral provenance.

---

### Step 3 — Cross-View Quantum Learning (`src/qcfil/models/quantum_circuits.py`, `hybrid.py`)
Each variational layer $l \in \{1, \dots, L\}$ applies trainable single-qubit rotations $R_Y(\theta_{i,l}), R_Z(\lambda_{i,l})$ followed by **structured cross-view CNOT entanglement**:
- **4-Qubit `cross_view_ring`:** `(0,1), (1,2), (2,3), (3,0)` — couples Spectral ↔ Temporal ↔ Prosodic ↔ Semantic ↔ Spectral.
- **8-Qubit `cross_view_ring`:**
  - *Intra-view pairs:* `(0,1), (2,3), (4,5), (6,7)`
  - *Cross-view bridges:* `(1,2), (3,4), (5,6), (7,0), (0,4), (2,6)`
- **Ablation Topologies:** `cross_view_mesh`, `ring`, `chain`, and `none` (non-entangling baseline).

Readout measures Pauli-Z expectations $z = [\langle Z_0 \rangle, \dots, \langle Z_{n-1} \rangle]$ fed into a dropout-regularized linear classification head $\hat{y} = \sigma(w^\top z + b)$.

---

### Step 4 — Uncertainty Estimation (`src/qcfil/evaluation/uncertainty.py`)
Combines two orthogonal signals calibrated without test labels:
1. **Predictive Disagreement:** Standard deviation of spoof probabilities across `mc_passes` stochastic forward passes (MC Dropout / finite-shot sampling) and across segments of the same recording.
2. **Out-of-Distribution (OOD) Detection:** Regularized Mahalanobis distance $D_M(z) = \sqrt{(z - \mu)^\top \Sigma^{-1}(z - \mu)}$ fit on training quantum embeddings $z$, with threshold $\tau_{\text{OOD}}$ calibrated at the 95th percentile of validation embeddings.

---

### Step 5 & Step 6 — Four-Level Trust Decision & Reports (`src/qcfil/evaluation/trust_decision.py`)

| Trust Level | Condition (`p_spoof`, `is_uncertain`, `provenance_status`) | Operational Interpretation |
|---|---|---|
| **Trusted** | `p_spoof < τ_low`, not uncertain, `provenance == "Valid"` | Genuine speech corroborated by valid device/signature provenance |
| **Confirmed DeepFake** | `p_spoof >= τ_high` (and not uncertain, or `provenance == "Invalid"`) | Strong synthetic acoustic evidence |
| **Untrusted** | `provenance == "Invalid"` (even if acoustic looks genuine), OR `p_spoof < τ_low` with `"Unverified"` provenance | Origin cannot be trusted due to failed or absent cryptographic provenance |
| **Uncertain / Unknown** | `is_uncertain == True` (high disagreement or OOD), OR `τ_low <= p_spoof < τ_high` | Ambiguous or out-of-distribution sample; deferred for human/secondary review |

Outputs **Segment-level** (`SegmentTrustReport`) and **Recording-level** (`RecordingTrustReport`) reports as JSON and CSV.
