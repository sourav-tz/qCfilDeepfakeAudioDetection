# Study Topic 04: Parameterized Quantum Circuits (PQCs)

**Target Notebook:** `notebooks/study_plan/04_parameterized_circuits.ipynb`
**Key Concepts:** Trainable gate parameters `θ`, layered ansatz `U(θ) = U_L(θ_L)...U_1(θ_1)`, circuit depth, parameter count, Pauli-Z expectation values `⟨Z_i⟩`.

## 1. Ansatz Structure & Expressibility
*(Document the trade-off between shallow circuits (`L=1, 2`) and deeper circuits (`L>=3`), including parameter counts and gate depths.)*

## 2. Expectation Value Readout
*(Explain `⟨ψ(x,θ)|Z_i|ψ(x,θ)⟩ ∈ [-1, 1]` and optional two-qubit correlations `⟨Z_i Z_j⟩`.)*

## 3. Connection to Q-CFIL
*(Specify exact gate order, connectivity, and parameter count for Q-CFIL's 4-qubit and 8-qubit ansätze.)*

## 4. Notebook Verification Checklist
- [ ] Built a multi-layer `RY + RZ + CNOT` ansatz in PennyLane
- [ ] Verified parameter count (`2 * n_qubits * n_layers`) and drew circuit diagram
- [ ] Inspected `⟨Z_i⟩` outputs across random initializations
