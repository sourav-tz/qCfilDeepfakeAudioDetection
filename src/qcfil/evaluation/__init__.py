"""Evaluation metrics and E5 audio robustness transformations."""

from qcfil.evaluation.metrics import aggregate_utterance_scores, compute_binary_metrics, compute_eer
from qcfil.evaluation.robustness import (
    add_white_noise_snr,
    apply_gain_db,
    bandlimit_codec_proxy,
    resample_degrade,
)

__all__ = [
    "add_white_noise_snr",
    "aggregate_utterance_scores",
    "apply_gain_db",
    "bandlimit_codec_proxy",
    "compute_binary_metrics",
    "compute_eer",
    "resample_degrade",
]
