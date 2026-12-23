# Q-CFIL: Quantum Cross-Feature Interaction Learning for Robust Deepfake Audio Detection

> **Full Paper Title (Proposed):** *Q-CFIL: A Hybrid Quantum Variational Learning Framework for Cross-Feature Interaction and Generalizable Deepfake Audio Detection*
> **Assignment Context:** Quantum Variational Intelligence for Robust Deepfake Audio Detection

## Research Supervision & Project Details

- **Researcher / Intern:** Sourav Mondal (NIT Kurukshetra, India)
- **Supervisor:** **Dr. Deepika Saxena** — Associate Professor, School of Computer Science & Engineering, Division of Information Systems, **The University of Aizu**, Aizu-Wakamatsu, Japan


---

## 1. Project Overview & Proposed Architecture

**Proposed Framework:** **PCV-QCFIL** (*Provenance-Conditioned Cross-View Quantum Intelligence-based Deepfake Acoustic Classifier*), extending the Q-CFIL assignment with Dr. Deepika Saxena's 6-step research workflow:

1. **Multi-View Feature Extraction:** Spectral (+ phase stability), Temporal, Prosodic, and Semantic views ([`multiview.py`](src/qcfil/features/multiview.py)) with train-only view-preserving PCA & `[0, π]` angle scaling ([`transforms.py`](src/qcfil/features/transforms.py)).
2. **Provenance-Conditioned Quantum Encoding:** Cryptographic/metadata verifier (`device_id`, HMAC signature, timestamp consistency, SHA-256 payload check) + bounded quantum phase modulation (`neutral` mode supported for audio-only benchmarks) ([`verifier.py`](src/qcfil/provenance/verifier.py)).
3. **Cross-View Quantum Learning:** Shallow 4-qubit (1 qubit/view) and 8-qubit (2 qubits/view) PQCs with structured `cross_view_ring` entanglement vs. non-entangling and parameter-matched classical baselines ([`quantum_circuits.py`](src/qcfil/models/quantum_circuits.py), [`hybrid.py`](src/qcfil/models/hybrid.py)).
4. **Uncertainty Estimation:** MC/finite-shot disagreement + training-fit Mahalanobis OOD detection ([`uncertainty.py`](src/qcfil/evaluation/uncertainty.py)).
5. **Four-Level Trust Decision:** `Trusted`, `Untrusted`, `Confirmed DeepFake`, `Uncertain / Unknown` ([`trust_decision.py`](src/qcfil/evaluation/trust_decision.py)).
6. **Outcome:** Segment-level and Recording-level Trust Reports (JSON & CSV).

> Full technical specification: [docs/architecture.md](docs/architecture.md) · Step-by-step runbook: [docs/implementation_guide.md](docs/implementation_guide.md)

**Core Scientific Rules:**
1. **No Quantum Supremacy Assumption:** Never assume quantum circuits outperform classical baselines. Evaluate fairly under identical data splits, comparable tuning effort, and transparent computational/parameter budgets. Negative/null results with sound analysis are valid scientific outcomes.
2. **Strict Execution Order:**
   - Complete the **literature review** (including the mandatory checkpoint on *Scientific Reports*, 12 Nov 2026) and the **Section 15 9-topic study plan** before finalizing any production quantum circuit.
   - Build leakage-free **audio preprocessing** (16 kHz, fixed segment duration, no destructive denoising/silence removal, utterance-grouped manifests) and **multi-view feature extraction**.
   - Establish **strong classical baselines** first.
   - Start with a **4-qubit prototype**, verify parameter-shift gradients and training on a balanced subset, and only then scale to an **8-qubit model**.
3. **No Data Leakage:** Fit scalers, PCA, OOD detectors, and projection layers strictly on training partitions. Never split segments from the same source utterance across train/val/test. Never tune hyperparameters on ASVspoof 2021 DF evaluation labels.

---

## 2. Repository Structure

```text
.
├── README.md                          # Project overview, rules, workflow, and quickstart
├── requirements.txt                   # Pinned/compatible Python dependencies
├── pyproject.toml                     # Package metadata for editable install (`pip install -e .`)
├── .gitignore                         # Ignores raw datasets, caches, checkpoints, secrets, env
├── configs/
│   └── default.yaml                   # Default experimental, preprocessing, feature, and circuit config
├── data/
│   ├── README.md                      # Dataset access, licenses, checksums, and split cautions
│   ├── raw/                           # Unmodified datasets (git-ignored; symlink or download here)
│   ├── manifests/                     # Utterance-grouped CSV/JSON manifests (no leakage)
│   └── features/                      # Cached normalized/extracted features (git-ignored)
├── docs/
│   ├── literature/
│   │   ├── comparison_table.md        # Section 17 required comparison table + 12 Nov 2026 checkpoint
│   │   └── reading_notes.md           # Structured paper notes and verified bibliography metadata
│   └── study_plan/
│       ├── README.md                  # Section 15 9-topic study tracker
│       └── 01..09_*.md                # One-page explanation templates for Topics 1–9
├── notebooks/
│   ├── study/                         # Section 15 working notebooks (01–09)
│   └── exploration/                   # Dataset/feature EDA notebooks
├── src/
│   └── qcfil/                         # Core modular Python package
│       ├── config.py                  # Config dataclasses & YAML loader
│       ├── data/
│       │   ├── manifest.py            # Manifest schema, leakage checks, utterance-grouped splits
│       │   └── preprocessing.py       # 16 kHz mono loading, 3s segmentation, amplitude policy
│       ├── features/
│       │   ├── multiview.py           # Spectral, Phase-related, Temporal/prosodic descriptors
│       │   └── transforms.py          # Train-only scaling, PCA, and group-preserving dim reduction
│       ├── models/
│       │   ├── classical.py           # LFCC+SVM/LogReg, Log-Mel+CNN, Concat+MLP, param-matched
│       │   ├── quantum_circuits.py    # 4-qubit & 8-qubit PennyLane PQCs (ring/chain/non-entangling)
│       │   └── hybrid.py              # PyTorch + PennyLane QNode hybrid classifier & adaptive encoding
│       ├── training/
│       │   └── trainer.py             # Reproducible training loop, multi-seed, early stopping, timing
│       └── evaluation/
│           ├── metrics.py             # EER, ROC-AUC, Precision/Recall/F1, Accuracy, Confusion Matrix
│           └── robustness.py          # E5 audio transformations (codec, resample, noise, gain)
├── scripts/
│   ├── verify_env.py                  # Checks Python, PyTorch, PennyLane, audio I/O & 4-qubit gradients
│   ├── build_manifest.py              # Builds & validates leakage-free dataset manifests
│   └── run_experiment.py              # Entrypoint for E1–E7 experiments
├── experiments/
│   ├── README.md                      # E1–E7 protocol definitions & tracking matrix
│   └── results/                       # Saved JSON/CSV metrics and plots (checkpoints git-ignored)
└── logs/
    ├── weekly/                        # Weekly experiment logs (successes, failures, parameters)
    └── monthly/                       # Monthly 5-part progress reports
```

---

## 3. Experimental Matrix (E1–E7)

| ID | Experiment | Setup | Core Question |
|---|---|---|---|
| **E1** | In-domain baseline | Train/val/test on official ASVspoof 2019 LA partitions | Can the pipeline learn the task under a standard protocol? |
| **E2** | Quantum vs. classical | Compare Q-CFIL vs. classical baselines under identical splits & budgets | Does the quantum model provide measurable value? |
| **E3** | Cross-generator | Hold out synthesis/attack family during training; test on unseen family | Does the detector generalise to unseen generators? |
| **E4** | Cross-dataset | Train on ASVspoof 2019 LA; evaluate on ASVspoof 2021 DF (no test-label tuning) | Does performance transfer across datasets? |
| **E5** | Robustness | Codec compression, resampling, additive noise, volume changes on held-out audio | How sensitive is detection to common transformations? |
| **E6** | Ablation | Remove spectral, phase, temporal, entanglement, or adaptive encoding one at a time | Which components contribute to performance? |
| **E7** | Circuit resources | Compare 4 vs. 8 qubits, 1/2/3 layers, and shot counts | What are the resource–performance trade-offs? |

---

## 4. Quickstart

```bash
# 1. Create and activate Python 3.10 or 3.11 environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies and editable package
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 3. Verify PyTorch + PennyLane + Audio I/O + 4-qubit parameter-shift gradients
python scripts/verify_env.py
```

---

## 5. Research Milestones Checklist

- [ ] **Phase 0:** Environment setup & `verify_env.py` green
- [ ] **Phase 1:** Literature review + Section 17 comparison table (incl. *Scientific Reports* 12 Nov 2026 checkpoint)
- [ ] **Phase 2:** Section 15 Study Plan (Topics 1–9: 1-page notes + working notebooks)
- [ ] **Phase 3:** Dataset manifests (ASVspoof 2019 LA, WaveFake, ASVspoof 2021 DF) & preprocessing pipeline
- [ ] **Phase 4:** Multi-view features (Spectral, Phase, Temporal) & leakage-free train-only transforms
- [ ] **Phase 5:** Classical baselines (LFCC+SVM/LogReg, Log-Mel+CNN, Concat+MLP, Parameter-matched)
- [ ] **Phase 6:** 4-qubit prototype (gradient verification + balanced subset check) -> 8-qubit scaling
- [ ] **Phase 7:** Full E1–E7 experimental suite, multi-seed evaluation, and final report
