"""PennyLane Parameterized Quantum Circuits (PQCs) for Q-CFIL & PCV-QCFIL (Steps 2 & 3)."""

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
    """Return CNOT wire pairs for standard and structured cross-view topologies."""
    if entanglement == "none" or n_qubits < 2:
        return []

    if entanglement == "chain":
        return [(i, i + 1) for i in range(n_qubits - 1)]

    if entanglement == "ring":
        pairs = [(i, i + 1) for i in range(n_qubits - 1)]
        if n_qubits > 2:
            pairs.append((n_qubits - 1, 0))
        return pairs

    if entanglement == "cross_view_ring":
        # Structured entanglement: intra-view coupling first (when >=8 qubits, 2 qubits/view),
        # then cyclic + complementary cross-view bridges across Spectral/Temporal/Prosodic/Semantic.
        if n_qubits == 4:
            return [(0, 1), (1, 2), (2, 3), (3, 0)]
        if n_qubits == 8:
            intra = [(0, 1), (2, 3), (4, 5), (6, 7)]
            inter = [(1, 2), (3, 4), (5, 6), (7, 0), (0, 4), (2, 6)]
            return intra + inter
        return get_entangling_pairs(n_qubits, "ring")

    if entanglement == "cross_view_mesh":
        if n_qubits == 4:
            return [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
        return get_entangling_pairs(n_qubits, "cross_view_ring")

    raise ValueError(f"Unknown entanglement topology: {entanglement}")


def circuit_resource_summary(
    n_qubits: int,
    n_layers: int,
    entanglement: str = "cross_view_ring",
    shots: int | None = None,
) -> CircuitResourceSummary:
    """Compute transparent quantum resource counts for reporting (Section 6.2 & E7)."""
    pairs = get_entangling_pairs(n_qubits, entanglement)
    cnots_per_layer = len(pairs)
    cnot_depth = 0 if cnots_per_layer == 0 else (2 if entanglement == "chain" else min(n_qubits, 4))
    depth = 2 + n_layers * (2 + cnot_depth)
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
    entanglement: str = "cross_view_ring",
    device_name: str = "default.qubit",
    diff_method: str = "parameter-shift",
    shots: int | None = None,
):
    """Build a PennyLane QNode supporting provenance-conditioned angle encoding + structured entanglement."""
    dev = qml.device(device_name, wires=n_qubits, shots=shots)
    pairs = get_entangling_pairs(n_qubits, entanglement)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, prov_shifts, weights):
        # 1. Angle encoding + Provenance-conditioned phase modulation (Step 2)
        for i in range(n_qubits):
            qml.RY(inputs[..., i], wires=i)
            qml.RZ(prov_shifts[..., i], wires=i)

        # 2. Structured Cross-View Quantum Learning layers (Step 3)
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            for ctrl, tgt in pairs:
                qml.CNOT(wires=[ctrl, tgt])

        # 3. Pauli-Z expectation values on all qubits
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit
