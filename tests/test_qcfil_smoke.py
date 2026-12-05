"""Unit and smoke tests for Q-CFIL data integrity, transforms, metrics, and models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qcfil.data.manifest import validate_no_leakage
from qcfil.data.preprocessing import segment_audio
from qcfil.evaluation.metrics import compute_binary_metrics
from qcfil.features.transforms import TrainOnlyFeaturePipeline
from qcfil.models.quantum_circuits import circuit_resource_summary


def test_manifest_detects_utterance_leakage():
    df = pd.DataFrame([
        {"source_utterance": "utt_001", "split": "train"},
        {"source_utterance": "utt_001", "split": "test"},
    ])
    with pytest.raises(ValueError, match="Utterance leakage detected"):
        validate_no_leakage(df)


def test_segment_audio_fixed_duration():
    sr = 16000
    short_sig = np.ones(8000, dtype=np.float32)
    segs = segment_audio(short_sig, sample_rate=sr, segment_duration_sec=3.0, short_policy="zero_pad")
    assert len(segs) == 1
    assert len(segs[0]) == 48000
    assert np.all(segs[0][8000:] == 0.0)


def test_train_only_pipeline_bounds_and_clipping():
    rng = np.random.default_rng(0)
    x_train = rng.normal(0.0, 1.0, size=(50, 10))
    x_test = np.full((5, 10), 100.0)  # Deliberately out of training range

    pipe = TrainOnlyFeaturePipeline(n_components=4, use_pca=True, clip_angles=True)
    a_train, stats_tr = pipe.fit_transform(x_train)
    a_test, stats_te = pipe.transform(x_test)

    assert a_train.shape == (50, 4)
    assert stats_tr.clipping_rate == 0.0
    assert np.all((a_test >= 0.0) & (a_test <= np.pi + 1e-6))
    assert stats_te.clipping_rate > 0.0


def test_circuit_resource_summary():
    ring_4 = circuit_resource_summary(n_qubits=4, n_layers=2, entanglement="ring")
    none_4 = circuit_resource_summary(n_qubits=4, n_layers=2, entanglement="none")
    assert ring_4.quantum_params == 16
    assert ring_4.total_cnots == 8
    assert none_4.total_cnots == 0


def test_compute_binary_metrics():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = compute_binary_metrics(y_true, y_score)
    assert m["eer"] == 0.0
    assert m["roc_auc"] == 1.0
