"""Step 4: Uncertainty Estimation (Predictive Disagreement + Out-of-Distribution Detection)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class UncertaintyEstimate:
    mean_prob: float
    disagreement: float         # Predictive std across MC passes / ensemble / segments
    ood_distance: float         # Regularized Mahalanobis distance from training distribution
    ood_normalized: float       # Distance divided by validation calibration threshold
    uncertainty_score: float    # Combined score in [0, 1]
    is_ood: bool
    is_uncertain: bool


class UncertaintyEstimator:
    """Estimate predictive disagreement and Mahalanobis OOD score without test leakage."""

    def __init__(
        self,
        disagreement_threshold: float = 0.12,
        ood_percentile: float = 95.0,
        cov_reg: float = 1e-3,
    ) -> None:
        self.disagreement_threshold = disagreement_threshold
        self.ood_percentile = ood_percentile
        self.cov_reg = cov_reg
        self.mean_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.ood_threshold_: float = float("inf")
        self.is_fitted_: bool = False

    def fit_ood(self, train_embeddings: np.ndarray, val_embeddings: np.ndarray | None = None) -> "UncertaintyEstimator":
        """Fit Mahalanobis distribution on training embeddings and calibrate threshold on val."""
        z_tr = np.asarray(train_embeddings, dtype=np.float64)
        self.mean_ = np.mean(z_tr, axis=0)
        centered = z_tr - self.mean_
        cov = np.cov(centered, rowvar=False) if z_tr.shape[0] > 1 else np.eye(z_tr.shape[1])
        cov = np.atleast_2d(cov) + self.cov_reg * np.eye(z_tr.shape[1])
        self.precision_ = np.linalg.inv(cov)

        cal_data = np.asarray(val_embeddings, dtype=np.float64) if val_embeddings is not None else z_tr
        cal_dists = self.mahalanobis_distance(cal_data)
        self.ood_threshold_ = float(np.percentile(cal_dists, self.ood_percentile))
        self.ood_threshold_ = max(self.ood_threshold_, 1e-6)
        self.is_fitted_ = True
        return self

    def mahalanobis_distance(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance for rows of embeddings (N, D)."""
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("UncertaintyEstimator must be fitted with fit_ood() first.")
        z = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        diff = z - self.mean_
        dists_sq = np.einsum("ni,ij,nj->n", diff, self.precision_, diff)
        return np.sqrt(np.maximum(dists_sq, 0.0))

    @torch.no_grad()
    def predict_mc_probs(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
        n_passes: int = 8,
        provenance_cond: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run stochastic forward passes (MC dropout / finite-shot noise) to quantify disagreement."""
        was_training = model.training
        # Enable dropout layers if present while keeping BatchNorm in eval mode
        model.eval()
        for mod in model.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()

        pass_probs: list[np.ndarray] = []
        for _ in range(max(1, n_passes)):
            if provenance_cond is not None:
                logits = model(inputs, provenance_cond)
            else:
                logits = model(inputs)
            pass_probs.append(torch.sigmoid(logits).cpu().numpy())

        model.train(was_training)
        stacked = np.stack(pass_probs, axis=0)  # (P, B)
        return np.mean(stacked, axis=0), np.std(stacked, axis=0)

    def score_batch(
        self,
        probs_mean: np.ndarray,
        disagreement: np.ndarray,
        embeddings: np.ndarray,
    ) -> list[UncertaintyEstimate]:
        """Produce per-sample uncertainty & OOD diagnostics."""
        dists = self.mahalanobis_distance(embeddings) if self.is_fitted_ else np.zeros(len(probs_mean))
        results: list[UncertaintyEstimate] = []
        for p, dis, dist in zip(probs_mean, disagreement, dists):
            ood_norm = float(dist / self.ood_threshold_) if self.is_fitted_ else 0.0
            is_ood = bool(self.is_fitted_ and dist > self.ood_threshold_)
            dis_norm = float(min(1.0, dis / max(self.disagreement_threshold, 1e-6)))
            # Combined bounded uncertainty score
            u_score = float(min(1.0, 0.5 * dis_norm + 0.5 * min(1.0, max(0.0, ood_norm - 0.5))))
            is_uncertain = bool(is_ood or dis >= self.disagreement_threshold)
            results.append(
                UncertaintyEstimate(
                    mean_prob=float(p),
                    disagreement=float(dis),
                    ood_distance=float(dist),
                    ood_normalized=ood_norm,
                    uncertainty_score=u_score,
                    is_ood=is_ood,
                    is_uncertain=is_uncertain,
                )
            )
        return results
