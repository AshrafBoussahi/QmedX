"""tests/test_geometry.py — Unit tests for qmedx.geometry on synthetic data.

Run with:  python -m pytest tests/ -v
"""

import numpy as np
import pytest

from qmedx.geometry import (
    effective_rank,
    twonn,
    fisher_ratio,
    svm_margin,
    knn_consistency,
    reconstruction_loss,
    compute_all,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(0)


def _make_separable(n: int = 200, d: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated Gaussian clusters."""
    X0 = RNG.standard_normal((n // 2, d))
    X1 = RNG.standard_normal((n // 2, d)) + 5.0
    X  = np.vstack([X0, X1]).astype(np.float32)
    y  = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    return X, y


def _make_low_rank(n: int = 200, d: int = 64, rank: int = 4) -> np.ndarray:
    """Random matrix with exactly `rank` non-zero singular values."""
    U = RNG.standard_normal((n, rank))
    V = RNG.standard_normal((rank, d))
    return (U @ V).astype(np.float32)


# ── effective_rank ────────────────────────────────────────────────────────────

class TestEffectiveRank:
    def test_low_rank_returns_small_value(self):
        X  = _make_low_rank(rank=2)
        er = effective_rank(X)
        assert 1.0 <= er <= 5.0, f"Expected effective rank ~2, got {er:.2f}"

    def test_full_rank_returns_larger_value(self):
        X  = RNG.standard_normal((200, 32)).astype(np.float32)
        er = effective_rank(X)
        assert er > 5.0

    def test_output_is_positive_float(self):
        X, _ = _make_separable()
        assert isinstance(effective_rank(X), float)
        assert effective_rank(X) > 0


# ── twonn ─────────────────────────────────────────────────────────────────────

class TestTwoNN:
    def test_1d_manifold(self):
        """Samples on a 1-D line in high-dim space should give ID ≈ 1."""
        t = RNG.uniform(0, 1, (300, 1))
        X = np.hstack([t, np.zeros((300, 31))]).astype(np.float32)
        d = twonn(X)
        assert 0.5 < d < 3.0, f"Expected ~1 for 1D manifold, got {d:.2f}"

    def test_output_is_positive(self):
        X, _ = _make_separable()
        d    = twonn(X)
        assert d > 0

    def test_subsampling_does_not_crash(self):
        X = RNG.standard_normal((6000, 16)).astype(np.float32)
        d = twonn(X)
        assert np.isfinite(d)


# ── fisher_ratio ──────────────────────────────────────────────────────────────

class TestFisherRatio:
    def test_well_separated_is_large(self):
        X, y = _make_separable()
        fr   = fisher_ratio(X, y)
        assert fr > 1.0, f"Expected FR >> 1 for separated clusters, got {fr:.4f}"

    def test_overlapping_is_small(self):
        X0   = RNG.standard_normal((100, 16))
        X1   = RNG.standard_normal((100, 16))   # identical distribution
        X    = np.vstack([X0, X1]).astype(np.float32)
        y    = np.array([0] * 100 + [1] * 100, dtype=np.int64)
        fr   = fisher_ratio(X, y)
        assert fr < 0.5

    def test_single_class_returns_zero(self):
        X = RNG.standard_normal((50, 8)).astype(np.float32)
        y = np.zeros(50, dtype=np.int64)
        assert fisher_ratio(X, y) == 0.0


# ── svm_margin ────────────────────────────────────────────────────────────────

class TestSVMMargin:
    def test_returns_dict_with_keys(self):
        X, y = _make_separable(d=16)
        out  = svm_margin(X, y)
        assert "svm_mean_margin" in out
        assert "svm_min_margin"  in out

    def test_margins_positive(self):
        X, y = _make_separable(d=16)
        out  = svm_margin(X, y)
        assert out["svm_mean_margin"] > 0
        assert out["svm_min_margin"]  > 0

    def test_separated_has_larger_margin(self):
        X_sep, y_sep = _make_separable(d=16)
        X_ov         = RNG.standard_normal((200, 16)).astype(np.float32)
        y_ov         = (X_ov[:, 0] > 0).astype(np.int64)   # noisy boundary
        m_sep = svm_margin(X_sep, y_sep)["svm_mean_margin"]
        m_ov  = svm_margin(X_ov,  y_ov )["svm_mean_margin"]
        assert m_sep > m_ov


# ── knn_consistency ───────────────────────────────────────────────────────────

class TestKNNConsistency:
    def test_returns_dict_with_keys(self):
        X, y = _make_separable(d=16)
        out  = knn_consistency(X, y, n_trials=3)
        assert "knn_consistency_mean" in out
        assert "knn_consistency_std"  in out

    def test_high_for_separated(self):
        X, y = _make_separable(d=16)
        out  = knn_consistency(X, y, n_trials=3)
        assert out["knn_consistency_mean"] > 0.9

    def test_low_for_random(self):
        X = RNG.standard_normal((200, 16)).astype(np.float32)
        y = RNG.integers(0, 2, 200).astype(np.int64)
        out = knn_consistency(X, y, n_trials=3)
        assert out["knn_consistency_mean"] < 0.7


# ── reconstruction_loss ───────────────────────────────────────────────────────

class TestReconstructionLoss:
    def test_full_rank_loss_is_small_with_many_components(self):
        X, _ = _make_separable(d=8)
        loss = reconstruction_loss(X, n_components=8)
        assert loss < 0.05

    def test_few_components_has_higher_loss(self):
        X, _ = _make_separable(d=32)
        assert reconstruction_loss(X, 2) > reconstruction_loss(X, 16)

    def test_range_is_valid(self):
        X, _ = _make_separable()
        loss = reconstruction_loss(X, n_components=4)
        assert 0.0 <= loss <= 1.0


# ── compute_all ───────────────────────────────────────────────────────────────

class TestComputeAll:
    def test_returns_all_keys(self):
        X, y     = _make_separable(d=16)
        metrics  = compute_all(X, y, n_qubits=4)
        expected = {
            "effective_rank", "twonn", "fisher_ratio",
            "svm_mean_margin", "svm_min_margin",
            "knn_consistency_mean", "knn_consistency_std",
            "reconstruction_loss",
        }
        assert expected.issubset(metrics.keys())

    def test_all_values_finite(self):
        X, y    = _make_separable(d=16)
        metrics = compute_all(X, y, n_qubits=4)
        for k, v in metrics.items():
            assert np.isfinite(v), f"Metric {k} is not finite: {v}"
