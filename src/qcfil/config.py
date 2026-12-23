"""Configuration management and deterministic seeding utilities for Q-CFIL / PCV-QCFIL."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class PreprocessingConfig:
    target_sample_rate: int = 16000
    mono: bool = True
    segment_duration_sec: float = 3.0
    short_audio_policy: str = "repeat_pad"
    long_audio_policy: str = "fixed_chunks"
    amplitude_policy: str = "peak_normalize_only"
    peak_target: float = 0.95


@dataclass
class FeatureConfig:
    views: list[str] = field(default_factory=lambda: ["spectral", "temporal", "prosodic", "semantic"])
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 40
    n_lfcc: int = 20
    dim_reduction: str = "view_pca"
    n_qubits_prototype: int = 4
    n_qubits_full: int = 8
    angle_scaling: str = "minmax_pi"
    clip_angles: bool = True


@dataclass
class ProvenanceConfig:
    mode: str = "neutral"
    max_clock_skew_sec: float = 300.0


@dataclass
class QuantumConfig:
    device: str = "default.qubit"
    diff_method: str = "parameter-shift"
    n_qubits: int = 4
    n_layers: int = 2
    entanglement: str = "cross_view_ring"
    shots: int | None = None
    adaptive_encoding: bool = False


@dataclass
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 0.005
    weight_decay: float = 1e-4
    early_stopping_patience: int = 8
    optimizer: str = "adam"
    loss: str = "bce_with_logits"


@dataclass
class UncertaintyTrustConfig:
    mc_passes: int = 8
    disagreement_threshold: float = 0.12
    ood_percentile: float = 95.0
    tau_low: float = 0.35
    tau_high: float = 0.65


@dataclass
class QCFILConfig:
    name: str = "q-cfil-deepfake-audio"
    model_family: str = "pcv_qcfil"
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456])
    preprocessing_version: str = "v1.0"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    uncertainty_and_trust: UncertaintyTrustConfig = field(default_factory=UncertaintyTrustConfig)
    raw: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path) -> QCFILConfig:
    """Load a YAML configuration file into a structured QCFILConfig."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    proj = data.get("project", {})
    return QCFILConfig(
        name=proj.get("name", "q-cfil-deepfake-audio"),
        model_family=proj.get("model_family", "pcv_qcfil"),
        seeds=list(proj.get("seeds", [42, 123, 456])),
        preprocessing_version=proj.get("preprocessing_version", "v1.0"),
        preprocessing=PreprocessingConfig(**data.get("preprocessing", {})),
        features=FeatureConfig(**data.get("features", {})),
        provenance=ProvenanceConfig(**data.get("provenance", {})),
        quantum=QuantumConfig(**data.get("quantum", {})),
        training=TrainingConfig(**data.get("training", {})),
        uncertainty_and_trust=UncertaintyTrustConfig(**data.get("uncertainty_and_trust", {})),
        raw=data,
    )


def set_global_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
