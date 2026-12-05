# Study Topic 06: Variational Quantum Classifiers (VQCs)

**Target Notebook:** `notebooks/study_plan/06_variational_classifiers.ipynb`
**Key Concepts:** Quantum circuit as a trainable classifier, classical linear head `sigmoid(w^T z + b)`, binary cross-entropy loss, classical optimizers (Adam).

## 1. Decision Boundary & Objective
*(Explain how expectation values `z` feed into a classical logistic head and how BCE loss updates both quantum parameters `θ` and classical weights `w, b`.)*

## 2. Training Behavior on Toy Data
*(Reflect on convergence speed, local minima, and sensitivity to initialization on a toy 2D/4D binary classification task.)*

## 3. Connection to Q-CFIL
*(Why compare a VQC against a parameter-matched classical MLP on the exact same encoded features?)*

## 4. Notebook Verification Checklist
- [ ] Trained a 4-qubit VQC on a synthetic toy dataset (e.g., two moons / parity / 4D Gaussian)
- [ ] Logged training loss, validation loss, and decision accuracy over epochs
