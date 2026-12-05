# Experimental Protocol (Experiments E1–E7, Section 9)

All experiments must use **fixed random seeds** (`>=3` seeds initially, `>=5` for final comparisons), identical data partitions, and identical evaluation protocols.

---

## Required Experiments

| ID | Experiment | Training / Testing Setup | Question Answered |
|---|---|---|---|
| **E1** | In-domain baseline | Train/val/test on official ASVspoof 2019 LA partitions | Can the pipeline learn the task under a standard protocol? |
| **E2** | Quantum vs. classical | Compare Q-CFIL vs. all classical baselines using identical partitions & comparable tuning effort | Does the quantum model provide measurable value? |
| **E3** | Cross-generator | Hold out one or more synthesis/attack families during training; test on held-out family | Does the detector generalise to unseen generators? |
| **E4** | Cross-dataset | Train on ASVspoof 2019 LA; evaluate on ASVspoof 2021 DF **without** tuning on test labels | Does performance transfer across datasets? |
| **E5** | Robustness | Apply documented codec compression, resampling, additive noise, and volume changes to held-out audio | How sensitive is detection to common transformations? |
| **E6** | Ablation | Remove spectral, phase, temporal, entanglement, or adaptive encoding one at a time | Which components contribute to performance? |
| **E7** | Circuit resources | Compare 4 vs. 8 qubits, `L=1/2/3` layers, and selected shot counts | What are the resource–performance trade-offs? |

---

## Required Baselines (Section 9.2)
1. `LFCC + SVM` or `LFCC + Logistic Regression`
2. `Log-Mel + compact CNN`
3. `Multi-view Feature Concatenation + MLP`
4. `Parameter-matched Classical MLP` (matched trainable parameter count to Q-CFIL)
5. `Non-entangling PQC` (same single-qubit rotations, CNOTs removed)
6. `Entangling Q-CFIL PQC` (4-qubit prototype -> 8-qubit full model)

---

## Required Metrics (Section 9.3)
- **EER** (lower is better; state calculation protocol and segment vs. utterance level)
- **ROC-AUC**
- **Precision, Recall, F1-score** (report positive class definition `spoof=1` and threshold selection method)
- **Accuracy** (never report alone)
- **Confusion Matrix**
- **Runtime & Quantum Resources:** training time, inference time, circuit depth, trainable parameter count, shots, and simulator/device used.
- *(Note: Do NOT report min t-DCF unless official ASV system scores and official protocol are available.)*
