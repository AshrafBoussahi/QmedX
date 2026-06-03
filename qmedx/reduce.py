"""reduce.py — Dimensionality-reduction base class and implementations.

All reducers follow the sklearn ``fit / transform`` convention.
``n_components`` is set by the :class:`~qmedx.experiment.Experiment` to match
the encoder's required input size, but can also be set manually.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


# ── Base ──────────────────────────────────────────────────────────────────────

class Reducer(ABC):
    """Abstract base for dimensionality reducers."""

    def __init__(self, n_components: int = 8) -> None:
        self.n_components = n_components
        self._fitted      = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Reducer":
        """Fit the reducer to training data."""

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X`` to ``n_components`` dimensions."""

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def about(self) -> dict:
        return {"name": self.__class__.__name__, "n_components": self.n_components}


# ── Implementations ───────────────────────────────────────────────────────────

class SparseRandomProjection(Reducer):
    """Random sparse projection (sklearn).

    Unsupervised and training-free — the fastest reducer and a strong
    baseline when the intrinsic dimensionality is already low.
    Johnson-Lindenstrauss guarantees approximate pairwise distances.
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SparseRandomProjection":
        from sklearn.random_projection import SparseRandomProjection as _SRP
        self._proj   = _SRP(n_components=self.n_components, random_state=42)
        self._proj.fit(X)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._proj.transform(X).astype(np.float32)


class PCA(Reducer):
    """PCA (sklearn).

    Unsupervised; preserves the directions of maximum variance.
    ``n_components`` controls the truncation dimension.
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "PCA":
        from sklearn.decomposition import PCA as _PCA
        self._pca    = _PCA(n_components=self.n_components, random_state=42)
        self._pca.fit(X)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._pca.transform(X).astype(np.float32)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        """Fraction of variance explained per component (available after fit)."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._pca.explained_variance_ratio_


class AutoEncoder(Reducer):
    """Small MLP autoencoder (PyTorch) trained to reconstruct X — no labels used.

    The bottleneck hidden size equals ``n_components``.  Supervised information is
    deliberately excluded so that the representation is not biased toward the labels
    during the compression step.

    Parameters
    ----------
    n_components : int
        Bottleneck (encoding) dimension.
    hidden : int
        Width of the single hidden layer in encoder and decoder.
    epochs : int
    lr : float
    batch_size : int
    device : str
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        n_components: int  = 8,
        hidden:       int  = 256,
        epochs:       int  = 200,
        lr:           float = 1e-3,
        batch_size:   int  = 256,
        device:       str  = "cpu",
    ) -> None:
        super().__init__(n_components)
        self.hidden     = hidden
        self.epochs     = epochs
        self.lr         = lr
        self.batch_size = batch_size
        self.device     = device

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "AutoEncoder":
        import torch
        import torch.nn as nn

        d      = X.shape[1]
        dev    = torch.device(self.device)

        self._enc = nn.Sequential(
            nn.Linear(d, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.n_components),
        ).to(dev)
        dec = nn.Sequential(
            nn.Linear(self.n_components, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, d),
        ).to(dev)

        opt = torch.optim.Adam(
            list(self._enc.parameters()) + list(dec.parameters()), lr=self.lr
        )
        Xt = torch.tensor(X, dtype=torch.float32)

        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for start in range(0, len(Xt), self.batch_size):
                b     = Xt[perm[start : start + self.batch_size]].to(dev)
                loss  = nn.functional.mse_loss(dec(self._enc(b)), b)
                opt.zero_grad(); loss.backward(); opt.step()

        self._enc.eval()
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self._enc(torch.tensor(X, dtype=torch.float32))
        return out.cpu().numpy().astype(np.float32)


class LinearLayer(Reducer):
    """Supervised linear map d -> n_components (PyTorch, cross-entropy trained).

    A trainable classical linear layer that receives the true labels during
    compression.  Using this reducer in place of the unsupervised alternatives
    directly measures how much of the downstream quantum-classifier accuracy is
    attributable to the *classical* pre-processing versus the variational quantum
    circuit — a direct ablation for the paper's quantum-contribution analysis.

    Parameters
    ----------
    n_components : int
        Output dimension of the linear map.
    epochs : int
    lr : float
    batch_size : int
    device : str
    """

    def __init__(
        self,
        n_components: int  = 8,
        epochs:       int  = 200,
        lr:           float = 1e-3,
        batch_size:   int  = 256,
        device:       str  = "cpu",
    ) -> None:
        super().__init__(n_components)
        self.epochs     = epochs
        self.lr         = lr
        self.batch_size = batch_size
        self.device     = device

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearLayer":
        import torch
        import torch.nn as nn

        d, n_cls = X.shape[1], int(y.max()) + 1
        dev      = torch.device(self.device)

        self._linear = nn.Linear(d, self.n_components, bias=True).to(dev)
        head         = nn.Linear(self.n_components, n_cls).to(dev)
        opt          = torch.optim.Adam(
            list(self._linear.parameters()) + list(head.parameters()), lr=self.lr
        )
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)

        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for start in range(0, len(Xt), self.batch_size):
                b   = perm[start : start + self.batch_size]
                xb  = Xt[b].to(dev)
                yb  = yt[b].to(dev)
                loss = nn.functional.cross_entropy(head(self._linear(xb)), yb)
                opt.zero_grad(); loss.backward(); opt.step()

        self._linear.eval()
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self._linear(torch.tensor(X, dtype=torch.float32))
        return out.cpu().numpy().astype(np.float32)
