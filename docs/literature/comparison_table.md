# Section 17: Required Literature Review Comparison Table

> **Mandatory Literature Checkpoint (Section 7):**
> Before finalizing the Q-CFIL circuit architecture, read **"Quantum gate optimization in hybrid neural networks for deepfake audio detection"** (*Scientific Reports*, published online 12 November 2026: `https://www.nature.com/articles/s41598-026-79425-x`).
> Identify a **specific, evidence-backed difference** between Q-CFIL and existing work. If strong overlap is found, revise the research question rather than claiming a minor gate-count tweak as novelty.

---

## Comparison Matrix

| Paper | Dataset(s) | Audio Features | Quantum Circuit / Qubits | Training & Baselines | Code Availability | Limitations / Opportunity for Q-CFIL |
|---|---|---|---|---|---|---|
| **2026 Quantum Deepfake-Audio Paper** (*Sci. Rep.*, 12 Nov 2026) — *"Quantum gate optimization in hybrid neural networks for deepfake audio detection"* | *TBD after reading* | *TBD after reading* | *TBD after reading* | *TBD after reading* | *TBD after reading* | *TBD: Identify specific, evidence-backed gap* |
| **Paper 1** *(e.g., Schuld et al., 2018 — Circuit-centric quantum classifiers)* | | | | | | |
| **Paper 2** *(e.g., Farhi & Neven, 2018 — Classification with QNNs)* | | | | | | |
| **Paper 3** *(e.g., Hybrid QML audio/speech or ASVspoof baseline paper)* | | | | | | |
| **Q-CFIL (Proposed)** | ASVspoof 2019 LA, WaveFake, ASVspoof 2021 DF (+ optional MLAAD) | Multi-view: Spectral, Phase-related, Temporal/prosodic (4D prototype -> 8D full) | Angle encoding (`RY`), trainable `RY+RZ` + ring/chain CNOTs (`L=2`), Pauli-Z expectations; vs. non-entangling PQC | PyTorch + PennyLane (`parameter-shift`), multi-seed, vs. LFCC+SVM, Log-Mel+CNN, Concat+MLP, param-matched classical | Open & reproducible in this repo | Focus on cross-feature interaction learning & unseen-generator / cross-dataset generalisation |

---

## Mandatory Checkpoint Sign-Off (12 Nov 2026 *Scientific Reports* Paper)

- **Paper URL:** https://www.nature.com/articles/s41598-026-79425-x
- **Date Read:** `YYYY-MM-DD`
- **Verified Citation Metadata:** *(Author list, volume, article number, DOI)*
- **Key Overlap Analysis:**
- **Specific, Evidence-Backed Differentiation of Q-CFIL:**
- **Decision on Research Question / Circuit Design:** *(Keep as proposed / Revise)*
