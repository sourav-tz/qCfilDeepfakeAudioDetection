"""Hybrid PyTorch + PennyLane Q-CFIL classifier (Section 6.3 & 6.5)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from qcfil.models.quantum_circuits import build_qcfil_qnode, circuit_resource_summary


class AdaptiveFeatureEncoding(nn.Module):
    """Optional Section 6.5 adaptive encoding: phi_i = alpha_i * x_i with bounded alpha_i."""

    def __init__(self, n_features: int, alpha_min: float = 0.5, alpha_max: float = 1.5) -> None:
        super().__init__()
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.gate = nn.Linear(n_features, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.gate(x))
        return weights * x


class QCFILHybridClassifier(nn.Module):
    """Hybrid quantum-classical classifier connecting a PennyLane QNode to a classical head."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        entanglement: str = "ring",
        device_name: str = "default.qubit",
        diff_method: str = "parameter-shift",
        shots: int | None = None,
        adaptive_encoding: bool = False,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.shots = shots

        self.resource_summary = circuit_resource_summary(
            n_qubits=n_qubits,
            n_layers=n_layers,
            entanglement=entanglement,
            shots=shots,
        )
        self.qnode = build_qcfil_qnode(
            n_qubits=n_qubits,
            n_layers=n_layers,
            entanglement=entanglement,
            device_name=device_name,
            diff_method=diff_method,
            shots=shots,
        )

        self.adaptive = AdaptiveFeatureEncoding(n_qubits) if adaptive_encoding else None
        self.q_weights = nn.Parameter(
            torch.empty(n_layers, n_qubits, 2, dtype=torch.float32).uniform_(-math.pi / 4, math.pi / 4)
        )
        self.head = nn.Linear(n_qubits, 1)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        """Compute spoof logits from [0, pi]-scaled input angles of shape (B, n_qubits)."""
        if angles.ndim != 2 or angles.shape[1] != self.n_qubits:
            raise ValueError(f"Expected input shape (B, {self.n_qubits}), got {tuple(angles.shape)}.")

        encoded = self.adaptive(angles) if self.adaptive is not None else angles
        q_out = self.qnode(encoded.to(dtype=torch.float64), self.q_weights.to(dtype=torch.float64))
        if isinstance(q_out, (list, tuple)):
            q_vec = torch.stack(q_out, dim=-1)
        else:
            q_vec = q_out
        q_vec = q_vec.to(dtype=self.head.weight.dtype, device=self.head.weight.device)
        return self.head(q_vec).squeeze(-1)
