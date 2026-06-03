"""normalize.py — Normalizer base class and concrete implementations.

All normalizers are stateless (no fit step) and work on 2-D arrays
(n_samples, n_features) or 1-D vectors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


# ── Base ──────────────────────────────────────────────────────────────────────

class Normalizer(ABC):
    """Abstract base for feature normalizers."""

    @abstractmethod
    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize features.  Works on shape (n, d) or (d,)."""

    @abstractmethod
    def about(self) -> dict:
        """Return a serialisable description of this normalizer."""

    def output_dim(self, in_dim: int) -> int:
        """Output feature dimension given ``in_dim`` input features.

        Defaults to identity (no dimension change).
        """
        return in_dim


# ── Implementations ───────────────────────────────────────────────────────────

class L2Normalizer(Normalizer):
    """Row-wise L2 normalization: x / ||x||_2."""

    def about(self) -> dict:
        return {"name": "L2Normalizer"}

    def normalize(self, x: np.ndarray) -> np.ndarray:
        was_1d = x.ndim == 1
        if was_1d:
            x = x[np.newaxis, :]
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        out = x / norms
        return out[0] if was_1d else out


class ISPNormalizer(Normalizer):
    """Inverse Stereographic Projection (ISP).

    Maps R^d -> S^d (unit sphere in R^(d+1)).
    ``output_dim(d) = d + 1``.
    """

    def about(self) -> dict:
        return {"name": "NormalizerISP"}

    def output_dim(self, in_dim: int) -> int:
        return in_dim + 1

    def normalize(self, x: np.ndarray) -> np.ndarray:
        reshaped = False
        if len(x.shape) == 1:
            x = np.reshape(x, (1, -1))
            reshaped = True
        new_shape        = list(x.shape)
        new_shape[1]    += 1
        order            = "F" if x.flags.fnc else "C"
        padded           = np.empty(new_shape, dtype=x.dtype, order=order)
        padded[: x.shape[0], : x.shape[1]] = x
        squared_norms    = np.einsum("ij,ij->i", x, x)
        padded[:, -1]    = (squared_norms - 1) / 2
        padded           = 2 * padded / (squared_norms.reshape(-1, 1) + 1)
        if reshaped:
            return padded.flatten()
        return padded

    def norm(self, x: np.ndarray) -> float:   # noqa: D102
        return 1.0


# ── Public aliases ────────────────────────────────────────────────────────────

#: Shorthand for :class:`L2Normalizer`.
L2 = L2Normalizer
#: Shorthand for :class:`ISPNormalizer`.
ISP = ISPNormalizer


# ── Compose ───────────────────────────────────────────────────────────────────

class Compose(Normalizer):
    """Apply a list of normalizers in sequence.

    Parameters
    ----------
    normalizers : list[Normalizer]
        Applied left-to-right.

    Examples
    --------
    >>> norm = Compose([L2(), ISP()])
    >>> X_normed = norm.normalize(X)   # L2 first, then ISP
    """

    def __init__(self, normalizers: list[Normalizer]) -> None:
        if not normalizers:
            raise ValueError("Compose requires at least one normalizer.")
        self.normalizers = list(normalizers)

    def about(self) -> dict:
        return {
            "name"  : "Compose",
            "chain" : [n.about() for n in self.normalizers],
        }

    def output_dim(self, in_dim: int) -> int:
        d = in_dim
        for n in self.normalizers:
            d = n.output_dim(d)
        return d

    def dim_delta(self, in_dim: int = 0) -> int:
        """Return ``output_dim(in_dim) - in_dim`` (the total dimension added)."""
        return self.output_dim(in_dim) - in_dim

    def normalize(self, x: np.ndarray) -> np.ndarray:
        for n in self.normalizers:
            x = n.normalize(x)
        return x
