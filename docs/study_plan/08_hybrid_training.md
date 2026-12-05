# Study Topic 08: Hybrid Quantum-Classical Training (PyTorch + PennyLane)

**Target Notebook:** `notebooks/study_plan/08_hybrid_training.ipynb`
**Key Concepts:** `qml.qnn.TorchLayer` / `interface="torch"`, end-to-end autograd through a QNode, joint optimization of classical projection/head + PQC weights.

## 1. Autograd Integration
*(Document tensor shapes, batching behavior, `float32` vs `float64` precision handling between PyTorch and PennyLane, and device placement.)*

## 2. Joint Optimization Dynamics
*(Discuss learning rates for classical vs. quantum parameters and early stopping based strictly on validation loss/EER.)*

## 3. Connection to Q-CFIL
*(Prototype the exact `nn.Module` flow: multi-view features -> projection/scaling -> 4-qubit QNode -> `⟨Z⟩` -> linear head -> logit.)*

## 4. Notebook Verification Checklist
- [ ] Connected a PennyLane QNode (`interface="torch"`) inside `torch.nn.Module`
- [ ] Verified non-zero gradients on both classical head and quantum circuit weights
- [ ] Trained end-to-end on a small balanced subset with early stopping
