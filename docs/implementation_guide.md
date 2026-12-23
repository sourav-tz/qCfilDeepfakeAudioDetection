# Implementation & Execution Guide

This guide documents how to set up the environment, prepare the ASVspoof 2019 LA dataset, verify gradients, run the 6-step PCV-QCFIL pipeline, and execute Experiments E1–E7.

---

## 1. Environment Setup (Python 3.12 / 3.10+)

```bash
# Create virtual environment using Python 3.12 (or 3.10/3.11)
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
source .venv/bin/activate

# Install pinned dependencies and editable qcfil package
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Verify PyTorch, PennyLane, audio I/O, and 4-qubit parameter-shift gradients
python scripts/verify_env.py

# Run unit & integration smoke tests
pytest -v
```

---

## 2. Dataset Setup: ASVspoof 2019 LA

- **Assigned Source:** `https://www.kaggle.com/datasets/anishsarkar22/asvpoof-2019-dataset-la`
- **Target Raw Directory (git-ignored):** `data/raw/asvspoof2019_la/`

### Build Leakage-Free Manifests
Once extracted under `data/raw/asvspoof2019_la/`, generate verified `train.csv`, `val.csv`, `test.csv`, and `all_splits.csv` manifests (automatically checking that zero `source_utterance` IDs span multiple splits):

```bash
python scripts/build_manifest.py \
  --dataset-root data/raw/asvspoof2019_la \
  --output-dir data/manifests/asvspoof2019_la
```

---

## 3. Running the 6-Step PCV-QCFIL Pipeline

### Step A: 4-Qubit Prototype & Parameter-Matched Classical Comparison
Always validate the 4-qubit prototype against a parameter-matched classical baseline on a balanced subset before scaling:

```bash
# 4-qubit Provenance-Conditioned Cross-View Quantum Classifier
python scripts/run_pcv_qcfil.py \
  --config configs/default.yaml \
  --manifest-dir data/manifests/asvspoof2019_la \
  --output-dir experiments/results/pcv_qcfil_4q \
  --model quantum \
  --seed 42 \
  --max-train-per-class 200 \
  --max-eval-per-class 100

# Parameter-matched classical baseline under identical data & transforms
python scripts/run_pcv_qcfil.py \
  --config configs/default.yaml \
  --manifest-dir data/manifests/asvspoof2019_la \
  --output-dir experiments/results/pcv_qcfil_4q \
  --model classical_matched \
  --seed 42 \
  --max-train-per-class 200 \
  --max-eval-per-class 100
```

Outputs generated in `--output-dir`:
- `summary_<model>_seed<seed>.json`: Utterance & segment EER, ROC-AUC, Precision, Recall, F1, Accuracy, Confusion Matrix, trainable parameters, training time, and angle clipping rates.
- `trust_reports_<model>_seed<seed>.json` and `.csv`: Segment-level and recording-level 4-level Trust Reports (`Trusted`, `Untrusted`, `Confirmed DeepFake`, `Uncertain / Unknown`) with disagreement & Mahalanobis OOD metrics.

---

## 4. Synthetic Smoke Benchmark (No Dataset Required)

To verify training convergence, parameter counts, and leakage-free PCA/angle transforms on synthetic data at any time:

```bash
python scripts/run_experiment.py --model quantum --seed 42
python scripts/run_experiment.py --model classical_matched --seed 42
```

---

## 5. Research Discipline Checklist Before Scaling to 8 Qubits

1. Confirm `scripts/verify_env.py` and `pytest -v` pass with zero errors.
2. Confirm `data/manifests/asvspoof2019_la/all_splits.csv` passes `validate_no_leakage`.
3. Complete 4-qubit multi-seed comparison (`seeds: [42, 123, 456]`) against `ParameterMatchedMLP` and `entanglement: none`.
4. Scale `quantum.n_qubits` from `4` to `8` (`dims_per_view=2`, `cross_view_ring`) and log all observations in `logs/weekly/`.
