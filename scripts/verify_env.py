"""Verify software environment, package versions, and 4-qubit parameter-shift gradients (Appendix A2 & Section 6.4)."""

from __future__ import annotations

import platform
import sys

import numpy as np


def main() -> None:
    print("=== Q-CFIL Environment Verification ===")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")

    for pkg in ("torch", "pennylane", "librosa", "soundfile", "sklearn", "scipy", "pandas", "matplotlib"):
        try:
            mod = __import__(pkg)
            print(f"  [OK] {pkg}: {getattr(mod, '__version__', 'installed')}")
        except ImportError as exc:
            print(f"  [MISSING] {pkg}: {exc}")
            sys.exit(1)

    import torch
    import pennylane as qml
    from qcfil.models.hybrid import QCFILHybridClassifier

    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")

    # Verify 4-qubit prototype parameter-shift gradients against finite differences
    torch.manual_seed(42)
    model = QCFILHybridClassifier(n_qubits=4, n_layers=2, entanglement="ring", diff_method="parameter-shift")
    model.eval()
    x = torch.tensor([[0.4, 1.1, 2.0, 2.7]], dtype=torch.float32)
    y = torch.tensor([1.0], dtype=torch.float32)

    logits = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()

    q_grad = model.q_weights.grad.detach().clone()
    assert q_grad is not None and torch.any(q_grad != 0), "Quantum gradients are zero or None!"

    # Numerical check on one quantum weight using finite differences
    eps = 1e-3
    with torch.no_grad():
        orig = model.q_weights[0, 0, 0].item()
        model.q_weights[0, 0, 0] = orig + eps
        l_plus = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).item()
        model.q_weights[0, 0, 0] = orig - eps
        l_minus = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).item()
        model.q_weights[0, 0, 0] = orig

    fd_grad = (l_plus - l_minus) / (2 * eps)
    ps_grad = float(q_grad[0, 0, 0].item())
    diff = abs(fd_grad - ps_grad)
    print(f"4-qubit parameter-shift grad[0,0,0]={ps_grad:.6f}, finite-diff={fd_grad:.6f}, |diff|={diff:.2e}")
    assert np.isfinite(ps_grad) and diff < 1e-3, "Parameter-shift gradient mismatch!"
    print(f"Circuit summary: {model.resource_summary}")
    print("Environment and 4-qubit gradient check PASSED.")


if __name__ == "__main__":
    main()
