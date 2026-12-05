# Study Topic 09: Practical Limitations of VQCs

**Target Notebook:** `notebooks/study_plan/09_practical_limitations.ipynb`
**Key Concepts:** Barren plateaus (exponential gradient decay with qubit count/depth), shot noise, state-vector simulator runtime scaling `O(2^n)`, hardware noise, and fair classical comparison.

## 1. Barren Plateaus & Trainability
*(Summarize McClean et al. 2018 & Cerezo et al. 2021: why global observables and deep random circuits cause vanishing gradients, and how shallow local `⟨Z_i⟩` measurements mitigate this.)*

## 2. Computational Cost & Fair Benchmarking
*(Compare wall-clock time per epoch of a 4-qubit/8-qubit simulator vs. a parameter-matched classical MLP.)*

## 3. Connection to Q-CFIL
*(Justifies starting at 4 qubits with `L=2`, logging runtime/depth/shots in E7, and reporting negative results transparently if classical models match or beat Q-CFIL.)*

## 4. Notebook Verification Checklist
- [ ] Measured gradient variance across depths `L=1..6` and qubits `n=2, 4, 8`
- [ ] Benchmarked simulation runtime per batch for analytic vs. finite-shot modes
