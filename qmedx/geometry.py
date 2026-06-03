"""geometry.py — Intrinsic-geometry metrics and visualisation helpers.

All metrics operate on raw (original) feature arrays so that measurements
are independent of the quantum pipeline choices.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ── Metrics ───────────────────────────────────────────────────────────────────

def effective_rank(X: np.ndarray) -> float:
    """Effective rank via spectral entropy: exp(H), H = -sum(p * log p).

    Roy & Vetterli (2007). A low effective rank indicates the embedding
    is concentrated in a low-dimensional subspace.
    """
    _, s, _ = np.linalg.svd(X, full_matrices=False)
    s = s[s > 1e-10]
    p = s / s.sum()
    H = -float(np.sum(p * np.log(p + 1e-15)))
    return float(np.exp(H))


def twonn(X: np.ndarray, random_state: int = 42) -> float:
    """TwoNN intrinsic-dimensionality estimator (Facco et al. 2017).

    Uses the empirical distribution of the ratio r2/r1 (2nd to 1st
    nearest-neighbour distance) to estimate the Pareto slope d = 1/mean(log mu).
    Sub-sampled to 5 000 points when n > 5 000.
    """
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    if n > 5_000:
        X = X[rng.choice(n, 5_000, replace=False)]
        n = 5_000

    D = pairwise_distances(X, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    D_sorted = np.sort(D, axis=1)
    r1, r2 = D_sorted[:, 0], D_sorted[:, 1]

    mu = r2 / (r1 + 1e-15)
    mu = mu[mu > 1.0]
    if len(mu) == 0:
        return float("nan")

    return float(1.0 / np.mean(np.log(mu)))


def fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Mean pairwise Fisher discriminant ratio across all class pairs.

    FR(i,j) = mean_f[ (mu_if - mu_jf)^2 / (var_if + var_jf) ].
    """
    classes = np.unique(y)
    if len(classes) < 2:
        return 0.0

    stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for c in classes:
        Xc = X[y == c]
        stats[c] = (Xc.mean(axis=0), Xc.var(axis=0) + 1e-12)

    ratios = []
    for i, ci in enumerate(classes):
        for cj in classes[i + 1 :]:
            mu_diff_sq = (stats[ci][0] - stats[cj][0]) ** 2
            ratios.append(float(np.mean(mu_diff_sq / (stats[ci][1] + stats[cj][1]))))
    return float(np.mean(ratios))


def svm_margin(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> dict:
    """Fit a LinearSVC (OvR) and return mean and min geometric margins (1 / ||w||)."""
    scaler = StandardScaler()
    Xs  = scaler.fit_transform(X)
    clf = LinearSVC(C=C, max_iter=5_000, dual=True)
    clf.fit(Xs, y)
    norms   = np.linalg.norm(clf.coef_, axis=1)
    margins = 1.0 / (norms + 1e-12)
    return {
        "svm_mean_margin": float(margins.mean()),
        "svm_min_margin" : float(margins.min()),
    }


def knn_consistency(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    n_trials: int = 10,
    random_state: int = 42,
) -> dict:
    """k-NN label consistency — average test accuracy over random 80/20 splits.

    A high value indicates that local neighbourhoods are label-homogeneous,
    i.e. the manifold is well-separated per class.
    """
    rng    = np.random.default_rng(random_state)
    n      = len(y)
    scores = []
    for _ in range(n_trials):
        idx   = rng.permutation(n)
        cut   = int(0.8 * n)
        tr, te = idx[:cut], idx[cut:]
        clf   = KNeighborsClassifier(n_neighbors=k)
        clf.fit(X[tr], y[tr])
        scores.append(float(clf.score(X[te], y[te])))
    return {
        "knn_consistency_mean": float(np.mean(scores)),
        "knn_consistency_std" : float(np.std(scores)),
    }


def reconstruction_loss(X: np.ndarray, n_components: int) -> float:
    """Fraction of variance NOT explained by the top ``n_components`` PCA directions.

    Proxy for information lost when compressing to ``n_components`` dimensions.
    """
    n_comp = min(n_components, X.shape[1], X.shape[0] - 1)
    pca    = PCA(n_components=n_comp)
    pca.fit(X)
    return float(1.0 - pca.explained_variance_ratio_.sum())


def compute_all(X: np.ndarray, y: np.ndarray, n_qubits: int) -> dict:
    """Run all geometry metrics and return a flat result dict."""
    metrics: dict = {}
    metrics["effective_rank"]       = effective_rank(X)
    metrics["twonn"]                = twonn(X)
    metrics["fisher_ratio"]         = fisher_ratio(X, y)
    metrics.update(svm_margin(X, y))
    metrics.update(knn_consistency(X, y))
    metrics["reconstruction_loss"]  = reconstruction_loss(X, n_qubits)
    return metrics


# ── Visualisation ─────────────────────────────────────────────────────────────

def _bar_style(ax, x, vals, title, ylabel, color):
    ax.bar(x, vals, color=color, alpha=0.87, zorder=3, width=0.65)
    ax.set_xticks(x)
    ax.set_title(title, fontweight="bold", pad=4)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--", zorder=0)
    ax.set_facecolor("#FAFAFA")


def plot_geometry_summary(
    results: list[dict],
    dataset: str,
    highlight_model: str = "dinov3_vits16",
    save_path: str | None = None,
) -> None:
    """Two-panel plot: effective_rank bars (left) and TwoNN bars (right).

    The ``highlight_model`` bar is coloured orange; all others are blue/purple.
    A flat TwoNN profile across models indicates uniformly low intrinsic
    dimensionality — a desirable property for quantum compression.

    Parameters
    ----------
    results : list[dict]
        Each dict must have keys ``"model"``, ``"effective_rank"``, ``"twonn"``.
    dataset : str
        Used in the figure title.
    highlight_model : str
        Model name to accent (default: ``"dinov3_vits16"``).
    save_path : str | None
        If given, save the figure to this path; otherwise call ``plt.show()``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models    = [r["model"] for r in results]
    eff_ranks = [r.get("effective_rank", 0.0) for r in results]
    twonns    = [r.get("twonn", 0.0)          for r in results]
    x         = np.arange(len(models))

    hi_er = ["#E6932A" if m == highlight_model else "#2C7BB6" for m in models]
    hi_tn = ["#E6932A" if m == highlight_model else "#8B5CF6" for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))
    fig.suptitle(f"{dataset} — Representational Geometry", fontsize=14, fontweight="bold")

    _bar_style(ax1, x, eff_ranks, "Effective Rank", "Effective Rank", hi_er)
    _bar_style(ax2, x, twonns,
               "TwoNN Intrinsic Dim  (flat = uniformly low ID)",
               "TwoNN",  hi_tn)

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=55, ha="right", fontsize=6.5)

    patch_label = f"{highlight_model} (highlighted)"
    import matplotlib.patches as mpatches
    fig.legend(
        handles=[mpatches.Patch(color="#E6932A", label=patch_label)],
        loc="upper right", fontsize=8,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_separability(
    results: list[dict],
    dataset: str,
    save_path: str | None = None,
) -> None:
    """Three-panel separability plot: Fisher ratio, SVM mean margin, KNN consistency.

    Draws per-dataset, per-model bars — never averaged across datasets.

    Parameters
    ----------
    results : list[dict]
        Each dict must have ``"model"``, ``"fisher_ratio"``,
        ``"svm_mean_margin"``, ``"knn_consistency_mean"``.
    dataset : str
        Used in the figure title.
    save_path : str | None
        Save path or ``None`` to display interactively.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [r["model"] for r in results]
    x      = np.arange(len(models))

    metrics_cfg = [
        ("fisher_ratio",          "Fisher Ratio",     "#E6932A"),
        ("svm_mean_margin",       "SVM Mean Margin",  "#3BAA5E"),
        ("knn_consistency_mean",  "KNN Consistency",  "#8B5CF6"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    fig.suptitle(
        f"{dataset} — Class-Separability Metrics (per model, no cross-dataset averaging)",
        fontsize=13, fontweight="bold",
    )

    for ax, (key, title, color) in zip(axes, metrics_cfg):
        vals = [r.get(key, 0.0) for r in results]
        _bar_style(ax, x, vals, title, title, color)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=55, ha="right", fontsize=6.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)
