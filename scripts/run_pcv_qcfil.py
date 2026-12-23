"""End-to-end 6-step PCV-QCFIL runner (Manifest -> 4-View Features -> Provenance -> Cross-View Quantum -> Uncertainty -> 4-Level Trust Report)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from qcfil.config import load_config, set_global_seed
from qcfil.data.manifest import load_manifest
from qcfil.data.preprocessing import load_and_standardize_audio, segment_audio
from qcfil.evaluation.metrics import aggregate_utterance_scores, compute_binary_metrics
from qcfil.evaluation.trust_decision import (
    SegmentTrustReport,
    build_trust_reports,
    decide_trust_level,
    export_trust_reports,
)
from qcfil.evaluation.uncertainty import UncertaintyEstimator
from qcfil.features.multiview import MultiViewExtractor
from qcfil.features.transforms import ViewSpecificFeaturePipeline
from qcfil.models.classical import ParameterMatchedMLP
from qcfil.models.hybrid import QCFILHybridClassifier
from qcfil.provenance.verifier import ProvenanceMetadata, ProvenanceVerifier
from qcfil.training.trainer import fit_binary_classifier, predict_scores


def _sample_balanced(df: pd.DataFrame, max_per_class: int | None, seed: int) -> pd.DataFrame:
    if max_per_class is None:
        return df.reset_index(drop=True)
    parts = []
    for lbl in (0, 1):
        sub = df[df["label"] == lbl]
        n = min(len(sub), max_per_class)
        if n > 0:
            parts.append(sub.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def extract_manifest_segments(
    df: pd.DataFrame,
    extractor: MultiViewExtractor,
    target_sr: int = 16000,
    segment_duration_sec: float = 3.0,
    max_segments_per_utt: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Extract fixed-duration segments and 4-view features without cross-split leakage."""
    feats: list[np.ndarray] = []
    labels: list[int] = []
    utt_ids: list[str] = []
    seg_ids: list[str] = []
    groups_ref: list[str] = []

    for row in df.itertuples(index=False):
        audio_path = Path(row.file_path)
        if not audio_path.exists():
            continue
        sig, _ = load_and_standardize_audio(audio_path, target_sr=target_sr, file_id=row.file_id)
        segs = segment_audio(sig, sample_rate=target_sr, segment_duration_sec=segment_duration_sec)
        for seg_idx, seg in enumerate(segs[:max_segments_per_utt]):
            res = extractor.extract(seg)
            if not groups_ref:
                groups_ref = res.groups
            feats.append(res.vector)
            labels.append(int(row.label))
            utt_ids.append(str(row.source_utterance))
            seg_ids.append(f"{row.file_id}_seg{seg_idx:02d}")

    if not feats:
        raise RuntimeError("No audio files could be loaded from manifest.")
    return np.vstack(feats), np.asarray(labels, dtype=np.int64), utt_ids, seg_ids, groups_ref


def _load_or_extract(
    split_name: str,
    df: pd.DataFrame,
    extractor: MultiViewExtractor,
    cfg,
    max_per_class: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """Cache raw extracted multi-view features under data/features/ for fast baseline comparisons."""
    cache_dir = Path("data/features")
    cache_dir.mkdir(parents=True, exist_ok=True)
    views_tag = "_".join(cfg.features.views)
    n_tag = f"n{max_per_class}" if max_per_class is not None else "all"
    cache_file = cache_dir / f"pcv_{split_name}_{n_tag}_seed{seed}_{views_tag}.npz"

    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=False)
        print(f"[cache hit] {split_name}: loaded {data['x'].shape} from {cache_file}")
        return (
            data["x"],
            data["y"],
            data["utt_ids"].tolist(),
            data["seg_ids"].tolist(),
            data["groups"].tolist(),
        )

    print(f"[extracting] {split_name}: {len(df)} utterances...")
    x, y, utt_ids, seg_ids, groups = extract_manifest_segments(
        df, extractor, cfg.preprocessing.target_sample_rate, cfg.preprocessing.segment_duration_sec
    )
    np.savez_compressed(
        cache_file,
        x=x,
        y=y,
        utt_ids=np.array(utt_ids),
        seg_ids=np.array(seg_ids),
        groups=np.array(groups),
    )
    print(f"[cached] {split_name}: {x.shape} -> {cache_file}")
    return x, y, utt_ids, seg_ids, groups


def run_pipeline(
    config_path: Path,
    manifest_dir: Path,
    output_dir: Path,
    model_type: str,
    seed: int,
    max_train_per_class: int | None,
    max_eval_per_class: int | None,
) -> dict:
    """Execute the full 6-step PCV-QCFIL workflow on a manifest-backed dataset."""
    cfg = load_config(config_path)
    set_global_seed(seed)

    train_df = _sample_balanced(load_manifest(manifest_dir / "train.csv"), max_train_per_class, seed)
    val_df = _sample_balanced(load_manifest(manifest_dir / "val.csv"), max_eval_per_class, seed)
    test_df = _sample_balanced(load_manifest(manifest_dir / "test.csv"), max_eval_per_class, seed)

    # Step 1: Multi-View Feature Extraction (Spectral + Temporal + Prosodic + Semantic)
    extractor = MultiViewExtractor(
        sample_rate=cfg.preprocessing.target_sample_rate,
        n_fft=cfg.features.n_fft,
        hop_length=cfg.features.hop_length,
        win_length=cfg.features.win_length,
        n_mels=cfg.features.n_mels,
        n_lfcc=cfg.features.n_lfcc,
        views=tuple(cfg.features.views),
    )

    x_tr, y_tr, _, _, groups = _load_or_extract(
        "train", train_df, extractor, cfg, max_train_per_class, seed
    )
    x_va, y_va, utt_va, _, _ = _load_or_extract(
        "val", val_df, extractor, cfg, max_eval_per_class, seed
    )
    x_te, y_te, utt_te, seg_te, _ = _load_or_extract(
        "test", test_df, extractor, cfg, max_eval_per_class, seed
    )

    dims_per_view = max(1, cfg.quantum.n_qubits // len(cfg.features.views))
    pipe = ViewSpecificFeaturePipeline(
        groups=groups,
        view_order=tuple(cfg.features.views),
        dims_per_view=dims_per_view,
        clip_angles=cfg.features.clip_angles,
        random_state=seed,
    )
    a_tr, st_tr = pipe.fit_transform(x_tr)
    a_va, st_va = pipe.transform(x_va)
    a_te, st_te = pipe.transform(x_te)

    # Step 2: Provenance Verification (neutral mode for benchmark audio without signed metadata)
    verifier = ProvenanceVerifier(max_clock_skew_sec=cfg.provenance.max_clock_skew_sec)
    neutral_prov = verifier.verify(ProvenanceMetadata(mode="neutral"))
    p_tr = np.tile(neutral_prov.conditioning_vector, (len(a_tr), 1))
    p_va = np.tile(neutral_prov.conditioning_vector, (len(a_va), 1))
    p_te = np.tile(neutral_prov.conditioning_vector, (len(a_te), 1))

    # Step 3: Cross-View Quantum Learning vs Parameter-Matched Classical Baseline
    n_in = a_tr.shape[1]
    if model_type == "quantum":
        model = QCFILHybridClassifier(
            n_qubits=n_in,
            n_layers=cfg.quantum.n_layers,
            entanglement=cfg.quantum.entanglement,
            device_name=cfg.quantum.device,
            diff_method=cfg.quantum.diff_method,
            shots=cfg.quantum.shots,
            adaptive_encoding=cfg.quantum.adaptive_encoding,
        )
        tr_ds = TensorDataset(torch.from_numpy(a_tr), torch.from_numpy(p_tr), torch.from_numpy(y_tr))
        va_ds = TensorDataset(torch.from_numpy(a_va), torch.from_numpy(p_va), torch.from_numpy(y_va))
    else:
        model = ParameterMatchedMLP(in_dim=n_in, hidden_dim=4)
        tr_ds = TensorDataset(torch.from_numpy(a_tr), torch.from_numpy(y_tr))
        va_ds = TensorDataset(torch.from_numpy(a_va), torch.from_numpy(y_va))

    tr_loader = DataLoader(tr_ds, batch_size=cfg.training.batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=cfg.training.batch_size)

    train_res = fit_binary_classifier(
        model,
        tr_loader,
        va_loader,
        epochs=cfg.training.epochs,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        patience=cfg.training.early_stopping_patience,
    )

    _, val_probs = predict_scores(model, va_loader, torch.device("cpu"))
    val_utt_y, val_utt_p = aggregate_utterance_scores(utt_va, y_va, val_probs)
    val_metrics = compute_binary_metrics(val_utt_y, val_utt_p)

    # Step 4: Uncertainty Estimation (Disagreement + OOD Detection)
    unc_est = UncertaintyEstimator(
        disagreement_threshold=cfg.uncertainty_and_trust.disagreement_threshold,
        ood_percentile=cfg.uncertainty_and_trust.ood_percentile,
    )
    with torch.no_grad():
        if isinstance(model, QCFILHybridClassifier):
            emb_tr = model.quantum_embedding(torch.from_numpy(a_tr), torch.from_numpy(p_tr)).numpy()
            emb_va = model.quantum_embedding(torch.from_numpy(a_va), torch.from_numpy(p_va)).numpy()
            emb_te = model.quantum_embedding(torch.from_numpy(a_te), torch.from_numpy(p_te)).numpy()
            mc_mean, mc_dis = unc_est.predict_mc_probs(
                model,
                torch.from_numpy(a_te),
                n_passes=cfg.uncertainty_and_trust.mc_passes,
                provenance_cond=torch.from_numpy(p_te),
            )
        else:
            emb_tr, emb_va, emb_te = a_tr, a_va, a_te
            mc_mean, mc_dis = unc_est.predict_mc_probs(
                model, torch.from_numpy(a_te), n_passes=cfg.uncertainty_and_trust.mc_passes
            )

    unc_est.fit_ood(emb_tr, emb_va)
    unc_list = unc_est.score_batch(mc_mean, mc_dis, emb_te)

    # Step 5 & 6: Four-Level Trust Decision + Segment/Recording Trust Reports
    seg_reports: list[SegmentTrustReport] = []
    for seg_id, utt_id, u_item in zip(seg_te, utt_te, unc_list):
        t_level, rationale = decide_trust_level(
            p_spoof=u_item.mean_prob,
            uncertainty=u_item,
            provenance_status=neutral_prov.status,
            tau_low=cfg.uncertainty_and_trust.tau_low,
            tau_high=cfg.uncertainty_and_trust.tau_high,
        )
        seg_reports.append(
            SegmentTrustReport(
                segment_id=seg_id,
                source_utterance=utt_id,
                p_spoof=u_item.mean_prob,
                disagreement=u_item.disagreement,
                ood_distance=u_item.ood_distance,
                uncertainty_score=u_item.uncertainty_score,
                is_uncertain=u_item.is_uncertain,
                provenance_status=neutral_prov.status,
                trust_level=t_level.value,
                rationale=rationale,
            )
        )

    rec_reports = build_trust_reports(
        seg_reports,
        tau_low=cfg.uncertainty_and_trust.tau_low,
        tau_high=cfg.uncertainty_and_trust.tau_high,
    )
    export_trust_reports(
        rec_reports,
        json_path=output_dir / f"trust_reports_{model_type}_seed{seed}.json",
        csv_path=output_dir / f"trust_reports_{model_type}_seed{seed}.csv",
    )

    test_seg_metrics = compute_binary_metrics(y_te, mc_mean, threshold=float(val_metrics["eer_threshold"]))
    te_utt_y, te_utt_p = aggregate_utterance_scores(utt_te, y_te, mc_mean)
    test_utt_metrics = compute_binary_metrics(te_utt_y, te_utt_p, threshold=float(val_metrics["eer_threshold"]))

    summary = {
        "model_type": model_type,
        "seed": seed,
        "n_qubits_or_dims": n_in,
        "view_mapping": st_tr.view_mapping,
        "trainable_params": train_res.trainable_params,
        "train_time_sec": round(train_res.train_time_sec, 3),
        "clipping_rate": {"train": st_tr.clipping_rate, "val": st_va.clipping_rate, "test": st_te.clipping_rate},
        "val_utterance_metrics": val_metrics,
        "test_segment_metrics": test_seg_metrics,
        "test_utterance_metrics": test_utt_metrics,
        "n_recording_trust_reports": len(rec_reports),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"summary_{model_type}_seed{seed}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-step PCV-QCFIL deepfake audio pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests/asvspoof2019_la"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/pcv_qcfil"))
    parser.add_argument("--model", choices=["quantum", "classical_matched"], default="quantum")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-class", type=int, default=100)
    parser.add_argument("--max-eval-per-class", type=int, default=50)
    args = parser.parse_args()

    res = run_pipeline(
        args.config,
        args.manifest_dir,
        args.output_dir,
        args.model,
        args.seed,
        args.max_train_per_class,
        args.max_eval_per_class,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
