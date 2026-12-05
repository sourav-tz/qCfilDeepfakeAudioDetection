# Study Topic 01: Qubit and State-Vector Basics

**Target Notebook:** `notebooks/study/01_qubit_basics.ipynb`
**Key Concepts:** Computational basis (`|0⟩`, `|1⟩`), superposition (`α|0⟩ + β|1⟩`, `|α|² + |β|² = 1`), Born rule measurement probabilities, tensor products (`⊗`), and Bloch-sphere geometry.

## 1. Mathematical Summary
*(Write a concise ~1-page explanation in your own words covering state normalization, global vs. relative phase, multi-qubit tensor product spaces, and measurement in the computational basis.)*

## 2. Intuition & Bloch Sphere Notes
*(Explain how a single-qubit pure state maps to `(θ, φ)` on the Bloch sphere, and what happens geometrically upon measurement.)*

## 3. Connection to Q-CFIL
*(How does representing `N` audio features across `N` qubits map into a `2^N`-dimensional Hilbert space?)*

## 4. Notebook Verification Checklist
- [ ] Constructed normalized state vectors in NumPy / PennyLane `default.qubit`
- [ ] Verified Born probabilities via analytic state-vector vs. finite-shot sampling
- [ ] Verified tensor product dimension scaling (`2^n`) for 2 and 4 qubits
