"""Classical baseline models for fair comparison (Section 9.2)."""

from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_sklearn_baseline(kind: str = "logreg", random_state: int = 42, c_value: float = 1.0) -> Pipeline:
    """Build LFCC + LogisticRegression or LFCC + RBF-SVM baseline with train-only scaling."""
    if kind == "logreg":
        clf = LogisticRegression(C=c_value, max_iter=1000, random_state=random_state)
    elif kind == "svm":
        clf = SVC(C=c_value, kernel="rbf", probability=True, random_state=random_state)
    else:
        raise ValueError(f"Unsupported sklearn baseline kind: {kind}")

    return Pipeline([("scaler", StandardScaler()), ("classifier", clf)])


class CompactLogMelCNN(nn.Module):
    """Compact 2D CNN baseline operating on Log-Mel spectrograms (B, 1, n_mels, T)."""

    def __init__(self, hidden_channels: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


class FeatureConcatMLP(nn.Module):
    """Standard MLP baseline over concatenated multi-view features."""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ParameterMatchedMLP(nn.Module):
    """Compact classical MLP matching the low parameter budget of Q-CFIL (Section 9.2).

    Example: for an 8-qubit, 2-layer PQC + linear head, quantum params = 32, head = 9 (total 41).
    With in_dim=8 and hidden_dim=4, Linear(8,4) + Linear(4,1) = 36 + 5 = 41 parameters.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
