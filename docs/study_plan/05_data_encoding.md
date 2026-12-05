# Study Topic 05: Quantum Data Encoding

**Target Notebook:** `notebooks/study_plan/05_data_encoding.ipynb`
**Key Concepts:** Angle encoding (`⊗ RY(φ_i)|0⟩`) vs. amplitude encoding, feature normalization, scaling bounds `(a, b)`, clipping rate, and data-loading depth/cost.

## 1. Angle vs. Amplitude Encoding
*(Compare `O(1)` circuit depth with `N` qubits for angle encoding vs. `O(log N)` qubits with exponential state-preparation depth for amplitude encoding.)*

## 2. Normalization, Scaling & Clipping Policy
*(Document `φ_i = π · (x_i - a) / (b - a)` where `a, b` come strictly from training statistics, and why clipping out-of-range test values must be logged.)*

## 3. Connection to Q-CFIL
*(Map the 4D prototype and 8D multi-view feature vectors—Spectral, Phase, Temporal—to qubit indices cleanly.)*

## 4. Notebook Verification Checklist
- [ ] Implemented train-only min-max/quantile scaling into `[0, π]`
- [ ] Logged clipping rate on simulated out-of-distribution test samples
- [ ] Compared angle encoding resource cost against amplitude encoding
