# Section 15: Essential Study Plan — Quantum Variational Circuits

Complete this 9-topic sequence **before** implementing the final Q-CFIL circuit.
For each topic, complete:
1. A **one-page explanation** in `docs/study_plan/`
2. A **small working notebook** in `notebooks/study/`

---

## Study Progress Tracker

| Order | Topic | What to Understand / Implement | One-Page Note | Working Notebook | Status |
|---|---|---|---|---|---|
| 1 | Qubit and state-vector basics | `\|0⟩`, `\|1⟩`, superposition, measurement, tensor products, Bloch-sphere intuition | [01_qubit_basics.md](01_qubit_basics.md) | `notebooks/study/01_qubit_basics.ipynb` | `[ ] Pending` |
| 2 | Single-qubit gates | Pauli-X/Y/Z, Hadamard, RX, RY, RZ; rotation angles & state evolution | [02_single_qubit_gates.md](02_single_qubit_gates.md) | `notebooks/study/02_single_qubit_gates.ipynb` | `[ ] Pending` |
| 3 | Multi-qubit gates and entanglement | CNOT/CX, controlled ops, Bell-state preparation, circuit connectivity | [03_multiqubit_entanglement.md](03_multiqubit_entanglement.md) | `notebooks/study/03_multiqubit_entanglement.ipynb` | `[ ] Pending` |
| 4 | Parameterized quantum circuits | Trainable gate parameters, ansatz/layers, circuit execution, expectation values | [04_parameterized_circuits.md](04_parameterized_circuits.md) | `notebooks/study/04_parameterized_circuits.ipynb` | `[ ] Pending` |
| 5 | Data encoding | Angle vs. amplitude encoding, normalization, scaling, depth & data-loading cost | [05_data_encoding.md](05_data_encoding.md) | `notebooks/study/05_data_encoding.ipynb` | `[ ] Pending` |
| 6 | Variational quantum classifiers | Quantum circuit as trainable classifier, classical optimizer, loss function | [06_variational_classifiers.md](06_variational_classifiers.md) | `notebooks/study/06_variational_classifiers.ipynb` | `[ ] Pending` |
| 7 | Quantum gradients | Parameter-shift rule, finite-shot estimates, gradient verification | [07_quantum_gradients.md](07_quantum_gradients.md) | `notebooks/study/07_quantum_gradients.ipynb` | `[ ] Pending` |
| 8 | Hybrid quantum-classical training | Connect PennyLane QNode to PyTorch; joint training of circuit + classical head | [08_hybrid_training.md](08_hybrid_training.md) | `notebooks/study/08_hybrid_training.ipynb` | `[ ] Pending` |
| 9 | Practical limitations | Barren plateaus, shot noise, simulator cost, hardware noise, fair classical comparisons | [09_practical_limitations.md](09_practical_limitations.md) | `notebooks/study/09_practical_limitations.ipynb` | `[ ] Pending` |

---

## Primary Study References (Section 16A)
- PennyLane Variational Classifier Tutorial: `https://pennylane.ai/demos/tutorial_variational_classifier`
- PennyLane Quantum Gradients / Stochastic Parameter-Shift: `https://pennylane.ai/demos/tutorial_stochastic_parameter_shift`
- PennyLane Multiclass Variational Classification: `https://pennylane.ai/demos/tutorial_multiclass_classification`
- PennyLane Official Docs: `https://docs.pennylane.ai/`
- IBM Quantum Learning — QVC & QNN: `https://qiskit.qotlabs.org/learning/courses/quantum-machine-learning/qvc-qnn`
- IBM Quantum Learning — Ansatz & Variational Forms: `https://qiskit.qotlabs.org/learning/courses/variational-algorithm-design/ansaetze-and-variational-forms`
- IBM Quantum Learning — Variational Quantum Algorithms: `https://qiskit.qotlabs.org/learning/courses/utility-scale-quantum-computing/variational-quantum-algorithms`
