"""Leakage-free feature normalization, dimensionality reduction, and angle scaling (Section 5.4 & 6.1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class TransformStats:
    clipping_rate: float
    explained_variance_ratio: list[float] | None = None
    view_mapping: list[str] | None = None


class TrainOnlyFeaturePipeline:
    """Fit normalization, optional PCA, and [0, pi] angle bounds strictly on training data."""

    def __init__(
        self,
        n_components: int = 4,
        use_pca: bool = True,
        clip_angles: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.use_pca = use_pca
        self.clip_angles = clip_angles
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=random_state) if use_pca else None
        self.train_min_: np.ndarray | None = None
        self.train_max_: np.ndarray | None = None
        self.is_fitted_: bool = False

    def fit(self, x_train: np.ndarray) -> "TrainOnlyFeaturePipeline":
        """Fit scaler, optional PCA, and angle bounds on x_train ONLY."""
        z = self.scaler.fit_transform(x_train)
        if self.pca is not None:
            z = self.pca.fit_transform(z)
        elif z.shape[1] != self.n_components:
            raise ValueError(
                f"Expected {self.n_components} features when use_pca=False, got {z.shape[1]}."
            )

        self.train_min_ = np.min(z, axis=0)
        self.train_max_ = np.max(z, axis=0)
        self.is_fitted_ = True
        return self

    def transform(self, x: np.ndarray) -> tuple[np.ndarray, TransformStats]:
        """Transform features into [0, pi] angles and report clipping rate."""
        if not self.is_fitted_ or self.train_min_ is None or self.train_max_ is None:
            raise RuntimeError("TrainOnlyFeaturePipeline must be fit on training data first.")

        z = self.scaler.transform(x)
        if self.pca is not None:
            z = self.pca.transform(z)

        denom = np.where((self.train_max_ - self.train_min_) > 1e-8, self.train_max_ - self.train_min_, 1.0)
        angles = np.pi * (z - self.train_min_) / denom

        out_of_bounds = (angles < -1e-9) | (angles > np.pi + 1e-9)
        clipping_rate = float(np.mean(out_of_bounds))
        if self.clip_angles:
            angles = np.clip(angles, 0.0, np.pi)

        evr = self.pca.explained_variance_ratio_.tolist() if self.pca is not None else None
        return angles.astype(np.float32), TransformStats(
            clipping_rate=clipping_rate,
            explained_variance_ratio=evr,
        )

    def fit_transform(self, x_train: np.ndarray) -> tuple[np.ndarray, TransformStats]:
        return self.fit(x_train).transform(x_train)


class ViewSpecificFeaturePipeline:
    """View-preserving train-only scaler + PCA per acoustic view (Section 5.4 option c).

    Maps each view (e.g., spectral, temporal, prosodic, semantic) to `dims_per_view` qubits
    so qubit registers retain explicit semantic correspondence to each acoustic view.
    """

    def __init__(
        self,
        groups: list[str],
        view_order: tuple[str, ...] = ("spectral", "temporal", "prosodic", "semantic"),
        dims_per_view: int = 1,
        clip_angles: bool = True,
        random_state: int = 42,
    ) -> None:
        self.view_order = tuple(v for v in view_order if v in set(groups))
        if not self.view_order:
            raise ValueError("None of the specified views exist in feature groups.")

        self.dims_per_view = dims_per_view
        self.clip_angles = clip_angles
        self.random_state = random_state
        self.view_indices_: dict[str, list[int]] = {
            view: [idx for idx, g in enumerate(groups) if g == view] for view in self.view_order
        }
        self.pipelines_: dict[str, TrainOnlyFeaturePipeline] = {}
        self.view_mapping_: list[str] = []
        self.is_fitted_: bool = False

    def fit(self, x_train: np.ndarray) -> "ViewSpecificFeaturePipeline":
        self.pipelines_.clear()
        self.view_mapping_.clear()
        for view in self.view_order:
            cols = self.view_indices_[view]
            n_comp = min(self.dims_per_view, len(cols), x_train.shape[0])
            pipe = TrainOnlyFeaturePipeline(
                n_components=n_comp,
                use_pca=True,
                clip_angles=self.clip_angles,
                random_state=self.random_state,
            )
            pipe.fit(x_train[:, cols])
            self.pipelines_[view] = pipe
            self.view_mapping_.extend([view] * n_comp)
        self.is_fitted_ = True
        return self

    def transform(self, x: np.ndarray) -> tuple[np.ndarray, TransformStats]:
        if not self.is_fitted_:
            raise RuntimeError("ViewSpecificFeaturePipeline must be fit on training data first.")

        parts: list[np.ndarray] = []
        clip_rates: list[float] = []
        evrs: list[float] = []
        for view in self.view_order:
            cols = self.view_indices_[view]
            angles_v, stats_v = self.pipelines_[view].transform(x[:, cols])
            parts.append(angles_v)
            clip_rates.append(stats_v.clipping_rate)
            if stats_v.explained_variance_ratio:
                evrs.extend(stats_v.explained_variance_ratio)

        combined = np.concatenate(parts, axis=1).astype(np.float32)
        return combined, TransformStats(
            clipping_rate=float(np.mean(clip_rates)),
            explained_variance_ratio=evrs,
            view_mapping=list(self.view_mapping_),
        )

    def fit_transform(self, x_train: np.ndarray) -> tuple[np.ndarray, TransformStats]:
        return self.fit(x_train).transform(x_train)
