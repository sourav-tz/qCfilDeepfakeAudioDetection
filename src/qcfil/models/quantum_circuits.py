"""PennyLane Parameterized Quantum Circuits (PQCs) for Q-CFIL (Section 6.1–6.3)."""

from __future__ import annotations

from dataclasses import dataclass

import pennylane as qml


@dataclass(frozen=True)
class CircuitResourceSummary:
    n_qubits: int
    n_layers: int
    entanglement: str
    shots: int | None
    quantum_params: int
    cnots_per_layer: int
    total_cnots: int
    estimated_gate_depth: int


def get_entangling_pairs(n_qubits: int, entanglement: str) -> list[tuple[int, int]]:
    """Return CNOT wire pairs for chain, ring, or non-entangling topologies."""
    if entanglement == "none" or n_qubits < 2:
        return []
    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "chain":
        return pairs
    if entanglement == "ring":
        if n_qubits > 2:
            pairs.append((n_qubits - 1, 0))
        return pairs
    raise ValueError(f"Unknown entanglement topology: {entanglement}")


def circuit_resource_summary(
    n_qubits: int,
    n_layers: int,
    entanglement: str = "ring",
    shots: int | None = None,
) -> CircuitResourceSummary:
    """Compute transparent quantum resource counts for reporting (Section 6.2 & E7)."""
    pairs = get_entangling_pairs(n_qubits, entanglement)
    cnots_per_layer = len(pairs)
    # Depth estimate: 1 RY encoding layer + n_layers * (2 single-qubit layers + CNOT depth)
    cnot_depth = 0 if cnots_per_layer == 0 else (2 if entanglement == "chain" else min(n_qubits, 3))
    depth = 1 + n_layers * (2 + cnot_depth)
    return CircuitResourceSummary(
        n_qubits=n_qubits,
        n_layers=n_layers,
        entanglement=entanglement,
        shots=shots,
        quantum_params=2 * n_qubits * n_layers,
        cnots_per_layer=cnots_per_layer,
        total_cnots=cnots_per_layer * n_layers,
        estimated_gate_depth=depth,
    )


def build_qcfil_qnode(
    n_qubits: int = 4,
    n_layers: int = 2,
    entanglement: str = "ring",
    device_name: str = "default.qubit",
    diff_method: str = "parameter-shift",
    shots: int | None = None,
):
    """Build a PennyLane QNode implementing angle encoding + RY/RZ variational layers + Pauli-Z readout."""
    dev = qml.device(device_name, wires=n_qubits, shots=shots)
    pairs = get_entangling_pairs(n_qubits, entanglement)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        # 1. Angle encoding layer: |psi(x)> = tensor_i RY(phi_i)|0>
        for i in range(n_qubits):
            qml.RY(inputs[..., i], wires=i)

        # 2. Variational layers: trainable RY + RZ followed by nearest-neighbour CNOTs
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            for ctrl, tgt in pairs:
                qml.CNOT(wires=[ctrl, tgt])

        # 3. Pauli-Z expectation values on all qubits
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit
