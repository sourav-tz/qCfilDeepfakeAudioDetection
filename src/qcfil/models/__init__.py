"""Classical baselines, PennyLane PQCs, and hybrid Q-CFIL models."""

from qcfil.models.classical import (
    CompactLogMelCNN,
    FeatureConcatMLP,
    ParameterMatchedMLP,
    build_sklearn_baseline,
    count_trainable_parameters,
)
from qcfil.models.hybrid import QCFILHybridClassifier
from qcfil.models.quantum_circuits import build_qcfil_qnode, circuit_resource_summary

__all__ = [
    "CompactLogMelCNN",
    "FeatureConcatMLP",
    "ParameterMatchedMLP",
    "QCFILHybridClassifier",
    "build_qcfil_qnode",
    "build_sklearn_baseline",
    "circuit_resource_summary",
    "count_trainable_parameters",
]
