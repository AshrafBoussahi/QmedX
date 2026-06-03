"""data.py — Load pre-extracted .npy features for a dataset/model pair.

Features live at:
    <root>/<dataset>/<model>/<split>/features.npy
    <root>/<dataset>/<model>/<split>/labels.npy

where <root> defaults to the sibling "Features Extracted" folder on the Desktop.
Override via the QMEDX_FEATURES_ROOT environment variable or set_features_root().
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# ── Root location ─────────────────────────────────────────────────────────────

_DEFAULT_ROOT: Path = Path("/mnt/c/Users/Ashra/Desktop/Features Extracted")
_features_root: Path = _DEFAULT_ROOT

VALID_DATASETS = frozenset({"Covid", "Lung", "Skin", "SkinAugmented"})
VALID_SPLITS   = frozenset({"train", "test"})


def set_features_root(path: str | Path) -> None:
    """Override the default root directory that contains the extracted features."""
    global _features_root
    _features_root = Path(path)


def get_features_root() -> Path:
    """Return the active features root (env-var > set_features_root > default)."""
    env = os.environ.get("QMEDX_FEATURES_ROOT")
    return Path(env) if env else _features_root


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_features(
    dataset: str,
    model: str,
    split: str = "train",
    dtype: type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Load pre-extracted features and labels.

    Parameters
    ----------
    dataset : str
        One of "Covid", "Lung", "Skin", "SkinAugmented".
    model : str
        Backbone name exactly as stored on disk, e.g. ``"dinov3_vits16"``.
    split : str
        ``"train"`` or ``"test"``.
    dtype :
        NumPy dtype to cast features to (default ``float32``).

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,)  — integer class labels
    """
    if dataset not in VALID_DATASETS:
        raise ValueError(
            f"dataset must be one of {sorted(VALID_DATASETS)}, got {dataset!r}"
        )
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    root      = get_features_root()
    feat_path = root / dataset / model / split / "features.npy"
    lbl_path  = root / dataset / model / split / "labels.npy"

    if not feat_path.exists():
        raise FileNotFoundError(
            f"Features not found at:\n  {feat_path}\n"
            "Check QMEDX_FEATURES_ROOT or call qmedx.data.set_features_root()."
        )
    if not lbl_path.exists():
        raise FileNotFoundError(f"Labels not found at:\n  {lbl_path}")

    X = np.load(feat_path).astype(dtype)
    y = np.load(lbl_path).astype(np.int64)
    return X, y


def load_train_test(
    dataset: str,
    model: str,
    dtype: type = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper that returns (X_train, y_train, X_test, y_test)."""
    X_tr, y_tr = load_features(dataset, model, split="train", dtype=dtype)
    X_te, y_te = load_features(dataset, model, split="test",  dtype=dtype)
    return X_tr, y_tr, X_te, y_te


def list_models(dataset: str) -> list[str]:
    """Return all model names available for a dataset (sorted alphabetically)."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    root = get_features_root()
    base = root / dataset
    if not base.exists():
        raise FileNotFoundError(f"Dataset folder not found: {base}")
    return sorted(
        d.name for d in base.iterdir()
        if d.is_dir() and not d.name.startswith("_")
    )
