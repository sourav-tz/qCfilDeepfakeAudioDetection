# Study Topic 03: Multi-Qubit Gates and Entanglement

**Target Notebook:** `notebooks/study_plan/03_multiqubit_entanglement.ipynb`
**Key Concepts:** `CNOT` (`CX`), controlled rotations, Bell-state preparation (`(|00⟩ + |11⟩)/√2`), product states vs. entangled states, chain vs. ring connectivity.

## 1. Product vs. Entangled States
*(Explain why a product state `⊗_i |ψ_i⟩` cannot capture cross-qubit correlations in state space, whereas entanglement creates non-factorizable joint states.)*

## 2. CNOT & Circuit Connectivity
*(Compare nearest-neighbour chain `(0,1), (1,2), ..., (n-2,n-1)` vs. ring connectivity adding `(n-1, 0)`.)*

## 3. Connection to Q-CFIL
*(Why is a non-entangling PQC baseline essential in E2/E6 to verify whether entanglement genuinely helps cross-feature interaction learning?)*

## 4. Notebook Verification Checklist
- [ ] Prepared all four Bell states and verified measurement correlations
- [ ] Verified reduced density matrix purity / entanglement entropy vs. product states
- [ ] Visualized 4-qubit and 8-qubit chain vs. ring CNOT topologies
