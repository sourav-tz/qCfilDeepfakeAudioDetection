"""Unit and smoke tests for all 6 steps of PCV-QCFIL & Q-CFIL data integrity."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
import torch

from qcfil.data.manifest import validate_no_leakage
from qcfil.data.preprocessing import segment_audio
from qcfil.evaluation.metrics import compute_binary_metrics
from qcfil.evaluation.trust_decision import (
    SegmentTrustReport,
    TrustLevel,
    build_trust_reports,
    decide_trust_level,
)
from qcfil.evaluation.uncertainty import UncertaintyEstimator
from qcfil.features.multiview import MultiViewExtractor
from qcfil.features.transforms import TrainOnlyFeaturePipeline, ViewSpecificFeaturePipeline
from qcfil.models.hybrid import QCFILHybridClassifier
from qcfil.models.quantum_circuits import circuit_resource_summary
from qcfil.provenance.verifier import (
    ProvenanceMetadata,
    ProvenanceVerifier,
    compute_audio_sha256,
    sign_provenance_payload,
)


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


def test_four_view_extractor_and_view_specific_pipeline():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)

    extractor = MultiViewExtractor(sample_rate=sr, views=("spectral", "temporal", "prosodic", "semantic"))
    res = extractor.extract(sig)
    assert set(res.groups) == {"spectral", "temporal", "prosodic", "semantic"}
    assert np.all(np.isfinite(res.vector))

    rng = np.random.default_rng(1)
    x_tr = rng.normal(0.0, 1.0, size=(30, len(res.vector))).astype(np.float32)
    pipe = ViewSpecificFeaturePipeline(groups=res.groups, dims_per_view=1)
    angles, stats = pipe.fit_transform(x_tr)
    assert angles.shape == (30, 4)
    assert stats.view_mapping == ["spectral", "temporal", "prosodic", "semantic"]


def test_train_only_pipeline_bounds_and_clipping():
    rng = np.random.default_rng(0)
    x_train = rng.normal(0.0, 1.0, size=(50, 10))
    x_test = np.full((5, 10), 100.0)

    pipe = TrainOnlyFeaturePipeline(n_components=4, use_pca=True, clip_angles=True)
    a_train, stats_tr = pipe.fit_transform(x_train)
    a_test, stats_te = pipe.transform(x_test)

    assert a_train.shape == (50, 4)
    assert stats_tr.clipping_rate == 0.0
    assert np.all((a_test >= 0.0) & (a_test <= np.pi + 1e-6))
    assert stats_te.clipping_rate > 0.0


def test_provenance_verifier_valid_invalid_neutral():
    sig = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    secret = b"test_device_secret_key"
    sha = compute_audio_sha256(sig)
    now = time.time()
    sig_hex = sign_provenance_payload(secret, "dev_01", "cert_A", now, sha)

    verifier = ProvenanceVerifier(trusted_device_keys={"dev_01": secret}, valid_certificates={"cert_A"})
    ok = verifier.verify(
        ProvenanceMetadata(
            device_id="dev_01",
            certificate_id="cert_A",
            signature_hex=sig_hex,
            timestamp_utc=now,
            expected_sha256=sha,
            mode="verified",
        ),
        signal=sig,
        reference_now_utc=now,
    )
    assert ok.status == "Valid"
    assert ok.confidence == 1.0

    bad = verifier.verify(
        ProvenanceMetadata(
            device_id="dev_01",
            certificate_id="cert_A",
            signature_hex="deadbeef",
            timestamp_utc=now,
            expected_sha256=sha,
            mode="verified",
        ),
        signal=sig,
        reference_now_utc=now,
    )
    assert bad.status == "Invalid"
    assert bad.confidence < 1.0

    neutral = verifier.verify(ProvenanceMetadata(mode="neutral"), signal=sig)
    assert neutral.status == "Unverified"
    assert neutral.confidence == 0.5


def test_cross_view_quantum_circuit_and_gradients():
    model = QCFILHybridClassifier(n_qubits=4, n_layers=2, entanglement="cross_view_ring")
    x = torch.tensor([[0.5, 1.2, 2.1, 2.8]], dtype=torch.float32)
    prov = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    logits = model(x, prov)
    logits.sum().backward()
    assert model.q_weights.grad is not None
    assert torch.any(model.q_weights.grad != 0)

    ring_8 = circuit_resource_summary(n_qubits=8, n_layers=2, entanglement="cross_view_ring")
    none_8 = circuit_resource_summary(n_qubits=8, n_layers=2, entanglement="none")
    assert ring_8.quantum_params == 32
    assert ring_8.total_cnots == 20
    assert none_8.total_cnots == 0


def test_uncertainty_and_four_level_trust_decision():
    rng = np.random.default_rng(7)
    train_emb = rng.normal(0.0, 0.2, size=(40, 4))
    est = UncertaintyEstimator(disagreement_threshold=0.12, ood_percentile=95.0).fit_ood(train_emb)
    out = est.score_batch(
        probs_mean=np.array([0.1, 0.9, 0.1]),
        disagreement=np.array([0.01, 0.02, 0.01]),
        embeddings=np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [10.0, 10.0, 10.0, 10.0]]),
    )
    assert out[0].is_uncertain is False
    assert out[2].is_ood is True
    assert out[2].is_uncertain is True

    lvl_trusted, _ = decide_trust_level(0.10, out[0], "Valid")
    lvl_fake, _ = decide_trust_level(0.90, out[1], "Valid")
    lvl_untrusted, _ = decide_trust_level(0.10, out[0], "Invalid")
    lvl_uncertain, _ = decide_trust_level(0.10, out[2], "Valid")

    assert lvl_trusted == TrustLevel.TRUSTED
    assert lvl_fake == TrustLevel.CONFIRMED_DEEPFAKE
    assert lvl_untrusted == TrustLevel.UNTRUSTED
    assert lvl_uncertain == TrustLevel.UNCERTAIN_UNKNOWN

    reports = build_trust_reports([
        SegmentTrustReport("s1", "u1", 0.10, 0.01, 0.2, 0.1, False, "Valid", lvl_trusted.value, "ok"),
        SegmentTrustReport("s2", "u1", 0.12, 0.01, 0.3, 0.1, False, "Valid", lvl_trusted.value, "ok"),
    ])
    assert len(reports) == 1
    assert reports[0].trust_level == TrustLevel.TRUSTED.value


def test_compute_binary_metrics():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = compute_binary_metrics(y_true, y_score)
    assert m["eer"] == 0.0
    assert m["roc_auc"] == 1.0
