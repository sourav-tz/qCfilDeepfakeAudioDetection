"""Hybrid PyTorch + PennyLane Provenance-Conditioned Cross-View Quantum Classifier (Steps 2 & 3)."""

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
    """Provenance-Conditioned Cross-View Hybrid Quantum-Classical Classifier."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        entanglement: str = "cross_view_ring",
        device_name: str = "default.qubit",
        diff_method: str = "parameter-shift",
        shots: int | None = None,
        adaptive_encoding: bool = False,
        provenance_dim: int = 4,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.diff_method = diff_method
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
        # Maps centered provenance vector (prov - 0.5) in [-0.5, 0.5] to bounded RZ shift in [-pi/2, pi/2].
        # Neutral provenance (0.5 everywhere) yields zero shift -> exact acoustic-only behavior.
        self.prov_proj = nn.Linear(provenance_dim, n_qubits, bias=False)
        nn.init.zeros_(self.prov_proj.weight)

        self.q_weights = nn.Parameter(
            torch.empty(n_layers, n_qubits, 2, dtype=torch.float32).uniform_(-math.pi / 4, math.pi / 4)
        )
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.head = nn.Linear(n_qubits, 1)

    def _run_qnode(self, encoded: torch.Tensor, prov_shifts: torch.Tensor) -> torch.Tensor:
        """Execute QNode, falling back to per-sample calls when batched inputs are trainable under parameter-shift."""
        enc64 = encoded.to(dtype=torch.float64)
        prov64 = prov_shifts.to(dtype=torch.float64)
        w64 = self.q_weights.to(dtype=torch.float64)

        if self.diff_method == "parameter-shift" and (enc64.requires_grad or prov64.requires_grad):
            rows = []
            for b in range(enc64.shape[0]):
                out_b = self.qnode(enc64[b], prov64[b], w64)
                vec_b = torch.stack(out_b, dim=-1) if isinstance(out_b, (list, tuple)) else out_b
                rows.append(vec_b)
            q_vec = torch.stack(rows, dim=0)
        else:
            q_out = self.qnode(enc64, prov64, w64)
            q_vec = torch.stack(q_out, dim=-1) if isinstance(q_out, (list, tuple)) else q_out

        return q_vec.to(dtype=self.head.weight.dtype, device=self.head.weight.device)

    def forward(
        self,
        angles: torch.Tensor,
        provenance_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute spoof logits from [0, pi]-scaled angles and optional provenance conditioning."""
        if angles.ndim != 2 or angles.shape[1] != self.n_qubits:
            raise ValueError(f"Expected input shape (B, {self.n_qubits}), got {tuple(angles.shape)}.")

        encoded = self.adaptive(angles) if self.adaptive is not None else angles

        if provenance_cond is None:
            prov_shifts = torch.zeros_like(encoded)
        else:
            centered = provenance_cond.to(dtype=encoded.dtype, device=encoded.device) - 0.5
            if torch.all(centered == 0):
                prov_shifts = torch.zeros_like(encoded)
            else:
                prov_shifts = (math.pi / 2.0) * torch.tanh(self.prov_proj(centered))

        q_vec = self._run_qnode(encoded, prov_shifts)
        return self.head(self.dropout(q_vec)).squeeze(-1)

    def quantum_embedding(
        self,
        angles: torch.Tensor,
        provenance_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return Pauli-Z quantum expectation features before the classical head (for OOD detection)."""
        encoded = self.adaptive(angles) if self.adaptive is not None else angles
        if provenance_cond is None:
            prov_shifts = torch.zeros_like(encoded)
        else:
            centered = provenance_cond.to(dtype=encoded.dtype, device=encoded.device) - 0.5
            if torch.all(centered == 0):
                prov_shifts = torch.zeros_like(encoded)
            else:
                prov_shifts = (math.pi / 2.0) * torch.tanh(self.prov_proj(centered))
        return self._run_qnode(encoded, prov_shifts)
