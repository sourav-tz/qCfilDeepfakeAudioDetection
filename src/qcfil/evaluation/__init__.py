"""Evaluation metrics, uncertainty estimation, trust decision, and E5 robustness transforms."""

from qcfil.evaluation.metrics import aggregate_utterance_scores, compute_binary_metrics, compute_eer
from qcfil.evaluation.robustness import (
    add_white_noise_snr,
    apply_gain_db,
    bandlimit_codec_proxy,
    resample_degrade,
)
from qcfil.evaluation.trust_decision import (
    RecordingTrustReport,
    SegmentTrustReport,
    TrustLevel,
    build_trust_reports,
    decide_trust_level,
    export_trust_reports,
)
from qcfil.evaluation.uncertainty import UncertaintyEstimate, UncertaintyEstimator

__all__ = [
    "RecordingTrustReport",
    "SegmentTrustReport",
    "TrustLevel",
    "UncertaintyEstimate",
    "UncertaintyEstimator",
    "add_white_noise_snr",
    "aggregate_utterance_scores",
    "apply_gain_db",
    "bandlimit_codec_proxy",
    "build_trust_reports",
    "compute_binary_metrics",
    "compute_eer",
    "decide_trust_level",
    "export_trust_reports",
    "resample_degrade",
]
