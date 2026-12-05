# Study Topic 07: Quantum Gradients & Parameter-Shift Rule

**Target Notebook:** `notebooks/study_plan/07_quantum_gradients.ipynb`
**Key Concepts:** Parameter-shift rule `∂f/∂θ = 0.5 · [f(θ + π/2) - f(θ - π/2)]`, finite-difference comparison, finite-shot variance, and PennyLane `diff_method`.

## 1. Derivation & Exactness
*(Explain why the parameter-shift rule is exact for gates whose generators have two eigenvalues `±1/2`, unlike small-step finite differences under shot noise.)*

## 2. Finite-Shot Estimates
*(Analyze how shot count `S` affects gradient variance `O(1/√S)` and optimization stability.)*

## 3. Connection to Q-CFIL
*(Before running full audio experiments, parameter-shift gradients on the 4-qubit Q-CFIL circuit must be verified numerically.)*

## 4. Notebook Verification Checklist
- [ ] Implemented manual parameter-shift gradient and matched PennyLane `qml.grad`
- [ ] Compared analytic vs. finite-shot (`shots=100, 1000, 10000`) gradient variance
