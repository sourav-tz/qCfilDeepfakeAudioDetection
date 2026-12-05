"""Experiment runner entrypoint for Q-CFIL (E1–E7, Section 9.1).

Starts with a balanced synthetic or manifest-backed sanity run; extend per experiment protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from qcfil.config import load_config, set_global_seed
from qcfil.evaluation.metrics import compute_binary_metrics
from qcfil.features.transforms import TrainOnlyFeaturePipeline
from qcfil.models.classical import ParameterMatchedMLP
from qcfil.models.hybrid import QCFILHybridClassifier
from qcfil.training.trainer import fit_binary_classifier, predict_scores


def run_balanced_smoke_benchmark(config_path: Path, model_type: str, seed: int) -> dict:
    """Run a small balanced 4-qubit / parameter-matched classical smoke benchmark."""
    cfg = load_config(config_path)
    set_global_seed(seed)

    rng = np.random.default_rng(seed)
    n_train, n_val, n_test, raw_dim = 120, 40, 40, 12

    def make_split(n: int):
        y = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=np.int64)
        rng.shuffle(y)
        x = rng.normal(0.0, 1.0, size=(n, raw_dim)).astype(np.float32)
        # Inject non-linear cross-feature interaction signal for smoke verification
        x[:, 0] += 0.8 * (y * 2 - 1)
        x[:, 1] += 0.6 * (y * 2 - 1) * np.sign(x[:, 2])
        return x, y

    x_train, y_train = make_split(n_train)
    x_val, y_val = make_split(n_val)
    x_test, y_test = make_split(n_test)

    # Leakage-free train-only transform
    pipeline = TrainOnlyFeaturePipeline(
        n_components=cfg.quantum.n_qubits,
        use_pca=True,
        clip_angles=cfg.features.clip_angles,
        random_state=seed,
    )
    a_train, train_stats = pipeline.fit_transform(x_train)
    a_val, val_stats = pipeline.transform(x_val)
    a_test, test_stats = pipeline.transform(x_test)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(a_train), torch.from_numpy(y_train)), batch_size=16, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(a_val), torch.from_numpy(y_val)), batch_size=32)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(a_test), torch.from_numpy(y_test)), batch_size=32)

    if model_type == "quantum":
        model = QCFILHybridClassifier(
            n_qubits=cfg.quantum.n_qubits,
            n_layers=cfg.quantum.n_layers,
            entanglement=cfg.quantum.entanglement,
            device_name=cfg.quantum.device,
            diff_method=cfg.quantum.diff_method,
            shots=cfg.quantum.shots,
            adaptive_encoding=cfg.quantum.adaptive_encoding,
        )
    elif model_type == "classical_matched":
        model = ParameterMatchedMLP(in_dim=cfg.quantum.n_qubits, hidden_dim=3)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    train_res = fit_binary_classifier(
        model,
        train_loader,
        val_loader,
        epochs=min(cfg.training.epochs, 10),
        lr=cfg.training.learning_rate,
        patience=cfg.training.early_stopping_patience,
    )

    _, val_probs = predict_scores(model, val_loader, torch.device("cpu"))
    val_metrics = compute_binary_metrics(y_val, val_probs)
    _, test_probs = predict_scores(model, test_loader, torch.device("cpu"))
    test_metrics = compute_binary_metrics(y_test, test_probs, threshold=float(val_metrics["eer_threshold"]))

    return {
        "model_type": model_type,
        "seed": seed,
        "trainable_params": train_res.trainable_params,
        "train_time_sec": round(train_res.train_time_sec, 3),
        "clipping_rate": {
            "train": train_stats.clipping_rate,
            "val": val_stats.clipping_rate,
            "test": test_stats.clipping_rate,
        },
        "test_metrics": test_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Q-CFIL experiment runner.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", choices=["quantum", "classical_matched"], default="quantum")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/smoke_result.json"))
    args = parser.parse_args()

    res = run_balanced_smoke_benchmark(args.config, args.model, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
