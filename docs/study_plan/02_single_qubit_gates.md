# Study Topic 02: Single-Qubit Gates

**Target Notebook:** `notebooks/study_plan/02_single_qubit_gates.ipynb`
**Key Concepts:** Pauli-X/Y/Z, Hadamard (`H`), parameterized rotations `RX(θ)`, `RY(θ)`, `RZ(θ)`.

## 1. Matrix Representations & Unitarity
*(Summarize the unitary matrices for `X, Y, Z, H` and `RX, RY, RZ`, noting `U†U = I`.)*

## 2. Bloch-Sphere Rotations
*(Describe how `RY(φ)` maps `|0⟩` onto real amplitudes `cos(φ/2)|0⟩ + sin(φ/2)|1⟩` and why `RY` + `RZ` can reach arbitrary single-qubit states up to global phase.)*

## 3. Connection to Q-CFIL
*(Q-CFIL uses `RY(φ_i)` for angle encoding and trainable `RY(θ_{i,l})`, `RZ(λ_{i,l})` in each variational layer.)*

## 4. Notebook Verification Checklist
- [ ] Simulated `X`, `Y`, `Z`, `H` on `|0⟩` and `|1⟩`
- [ ] Swept `RY(θ)` and `RZ(λ)` over `[0, 2π]` and plotted `<Z>` expectation curves
