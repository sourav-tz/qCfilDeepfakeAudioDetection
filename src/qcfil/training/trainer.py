"""Reproducible PyTorch training loop with validation-only early stopping (Section 6.4)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from qcfil.evaluation.metrics import compute_binary_metrics


@dataclass
class TrainResult:
    history: list[dict[str, float]] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_val_eer: float = 1.0
    best_val_auc: float = 0.0
    best_epoch: int = 0
    train_time_sec: float = 0.0
    trainable_params: int = 0


def _unpack_batch(batch: tuple, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if len(batch) == 2:
        x_b, y_b = batch
        return x_b.to(device), None, y_b.to(device, dtype=torch.float32)
    if len(batch) == 3:
        x_b, p_b, y_b = batch
        return x_b.to(device), p_b.to(device), y_b.to(device, dtype=torch.float32)
    raise ValueError(f"Expected 2-tuple or 3-tuple batch, got length {len(batch)}.")


def _forward_logits(model: nn.Module, x_b: torch.Tensor, p_b: torch.Tensor | None) -> torch.Tensor:
    if p_b is not None:
        return model(x_b, p_b)
    return model(x_b)


@torch.no_grad()
def predict_scores(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, spoof_probabilities) for all batches in loader."""
    model.eval()
    ys: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    for batch in loader:
        x_b, p_b, y_b = _unpack_batch(batch, device)
        logits = _forward_logits(model, x_b, p_b)
        p = torch.sigmoid(logits).cpu().numpy()
        probs.append(p)
        ys.append(y_b.cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs)


def fit_binary_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    device: torch.device | None = None,
) -> TrainResult:
    """Train a classical or hybrid binary classifier with early stopping on validation loss."""
    dev = device or torch.device("cpu")
    model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    result = TrainResult(trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch in train_loader:
            x_b, p_b, y_b = _unpack_batch(batch, dev)
            optimizer.zero_grad()
            logits = _forward_logits(model, x_b, p_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                x_b, p_b, y_b = _unpack_batch(batch, dev)
                logits = _forward_logits(model, x_b, p_b)
                val_losses.append(float(criterion(logits, y_b).item()))

        mean_train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        mean_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        y_val, p_val = predict_scores(model, val_loader, dev)
        val_metrics = compute_binary_metrics(y_val, p_val)

        result.history.append({
            "epoch": float(epoch),
            "train_loss": mean_train_loss,
            "val_loss": mean_val_loss,
            "val_eer": val_metrics["eer"],
            "val_auc": val_metrics["roc_auc"],
        })

        if mean_val_loss < result.best_val_loss - 1e-6:
            result.best_val_loss = mean_val_loss
            result.best_val_eer = val_metrics["eer"]
            result.best_val_auc = val_metrics["roc_auc"]
            result.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    result.train_time_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return result
