"""Anti-spoofing & classification metrics: EER, ROC-AUC, P/R/F1, Accuracy, Confusion Matrix (Section 9.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate (EER) and its operating threshold from ROC curve interpolation."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    abs_diff = np.abs(fpr - fnr)
    idx = int(np.argmin(abs_diff))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thresh = float(thresholds[idx])
    return eer, thresh


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float | list[list[int]]]:
    """Compute EER, ROC-AUC, Precision, Recall, F1, Accuracy, and Confusion Matrix (spoof=1)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    eer, eer_thresh = compute_eer(y_true, y_score)
    op_thresh = eer_thresh if threshold is None else float(threshold)
    y_pred = (y_score >= op_thresh).astype(int)

    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary", zero_division=0
    )
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "eer": eer,
        "eer_threshold": eer_thresh,
        "operating_threshold": op_thresh,
        "roc_auc": auc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": acc,
        "confusion_matrix": cm,
    }


def aggregate_utterance_scores(
    utterance_ids: list[str] | np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate segment-level scores into utterance-level scores by mean pooling."""
    df = pd.DataFrame({
        "source_utterance": utterance_ids,
        "y_true": np.asarray(y_true).astype(int),
        "y_score": np.asarray(y_score, dtype=float),
    })
    grouped = df.groupby("source_utterance", as_index=False).agg({"y_true": "first", "y_score": "mean"})
    return grouped["y_true"].to_numpy(), grouped["y_score"].to_numpy()
