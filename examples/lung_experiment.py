"""examples/lung_experiment.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QmedX-based equivalent of the original lung-classification script.

QmedX components used
---------------------
  StronglyEntangling   — ansatz definition (block type + entangler)
  HybridQuantumClassifier — classical-pre-processor → TorchLayer VQC → head
  TorchTrainer         — AdamW + CrossEntropyLoss + LR scheduler + early stop

Data, DataLoader setup, and artifact saving are handled locally here
(matching the original script exactly) because those helpers aren't yet
part of the package.

Run
---
    cd QmedX
    python examples/lung_experiment.py
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Dataset

# ── make qmedx importable when running from examples/ ────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qmedx.ansatz  import StronglyEntangling
from qmedx.hybrid  import HybridQuantumClassifier
from qmedx.train   import TorchTrainer

# =============================================================================
# ① PATH CONFIGURATION  — edit these two lines
# =============================================================================

FEATURE_ROOT = Path("/mnt/c/Users/Ashra/Desktop/Features Extracted")
DATASET      = "Lung"
OUTPUT_ROOT  = Path(__file__).resolve().parent.parent / "lung-qmedx-results"

# Backbones to run  (subset of what's on disk — any that exist will be used)
BACKBONES_WANTED: List[str] = [
    "dinov3_convnext_large"
]

# =============================================================================
# ② REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# =============================================================================
# ③ DATA HELPERS
# =============================================================================

class FeatureDataset(Dataset):
    """Thin wrapper around pre-extracted .npy feature/label arrays."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        assert len(X) == len(y), "X and y must have the same number of samples."
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


def load_split(backbone: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load features + labels for ``FEATURE_ROOT / DATASET / backbone / split``."""
    base = FEATURE_ROOT / DATASET / backbone / split
    feat_path = base / "features.npy"
    lbl_path  = base / "labels.npy"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features not found: {feat_path}")
    return np.load(feat_path), np.load(lbl_path)


def stratified_split(
    y: np.ndarray,
    val_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Return stratified train / val index lists from a label array."""
    rng          = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx:   list[int] = []
    for cls in sorted(set(y.tolist())):
        idx = np.where(y == cls)[0].tolist()
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction))) if len(idx) > 1 else 0
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def discover_backbones(wanted: List[str]) -> List[str]:
    """Return the subset of ``wanted`` that have both train/ and val/ folders."""
    found = []
    for name in wanted:
        base = FEATURE_ROOT / DATASET / name
        if (
            (base / "train" / "features.npy").exists()
            and (base / "test"   / "features.npy").exists()
        ):
            found.append(name)
        else:
            print(f"  [SKIP] {name} — train/test features not found under {base}")
    return found


# =============================================================================
# ④ BACKBONE PRESETS  (match the original script exactly)
# =============================================================================

def backbone_preset(backbone_name: str) -> dict:
    if backbone_name.startswith("dinov3_vit"):
        return dict(
            n_qubits=8, q_depth=4,
            input_dropout=0.30, hidden_dropout=0.40, head_dropout=0.25,
            label_smoothing=0.10, weight_decay=5e-3,
            learning_rate=8e-4, epochs=100, batch_size=256,
            val_fraction=0.20, patience=15, min_delta=1e-4, max_grad_norm=1.0,
        )
    return dict(
        n_qubits=8, q_depth=4,
        input_dropout=0.20, hidden_dropout=0.30, head_dropout=0.20,
        label_smoothing=0.05, weight_decay=1e-3,
        learning_rate=1e-3, epochs=100, batch_size=256,
        val_fraction=0.20, patience=15, min_delta=1e-4, max_grad_norm=1.0,
    )


# =============================================================================
# ⑤ ARTIFACT HELPERS
# =============================================================================

def save_confusion_matrix(out_dir: Path, y_true, y_pred, title: str) -> None:
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {title}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im, ax=ax)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")


def save_training_curves(out_dir: Path, history: dict, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axes[0,0].plot(history["train_loss"],    label="Train", marker="o", ms=3)
    axes[0,0].plot(history["val_loss"],      label="Val",   marker="x", ms=3)
    axes[0,0].set_title("Loss"); axes[0,0].legend(); axes[0,0].grid(True)

    axes[0,1].plot(history["train_acc"],     label="Train", marker="o", ms=3)
    axes[0,1].plot(history["val_acc"],       label="Val",   marker="x", ms=3)
    axes[0,1].set_title("Accuracy"); axes[0,1].legend(); axes[0,1].grid(True)

    axes[1,0].plot(history["train_f1_macro"], label="Train", marker="o", ms=3)
    axes[1,0].plot(history["val_f1_macro"],   label="Val",   marker="x", ms=3)
    axes[1,0].set_title("Macro F1"); axes[1,0].legend(); axes[1,0].grid(True)

    axes[1,1].plot(history["lr"], label="LR", marker="o", ms=3)
    axes[1,1].set_title("Learning Rate"); axes[1,1].legend(); axes[1,1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_classification_report(out_dir: Path, y_true, y_pred) -> None:
    report_txt  = classification_report(y_true, y_pred, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    (out_dir / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )


def save_epoch_csv(out_dir: Path, epoch_rows: list[dict]) -> None:
    if not epoch_rows:
        return
    with open(out_dir / "epoch_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_rows)


# =============================================================================
# ⑥ SINGLE-BACKBONE EXPERIMENT
# =============================================================================

def run_backbone(backbone: str) -> dict:
    preset   = backbone_preset(backbone)
    exp_dir  = OUTPUT_ROOT / backbone
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Backbone : {backbone}")
    print(f"  Qubits   : {preset['n_qubits']}   Depth : {preset['q_depth']}")
    print(f"  Out      : {exp_dir}")
    print(f"{'='*60}")

    # ── Load data ─────────────────────────────────────────────────────────
    X_train_full, y_train_full = load_split(backbone, "train")
    X_val,        y_val        = load_split(backbone, "test")

    feature_dim  = X_train_full.shape[1]
    num_classes  = int(max(y_train_full.max(), y_val.max())) + 1

    print(f"  feature_dim={feature_dim}  num_classes={num_classes}")
    print(f"  train={len(X_train_full)}  val={len(X_val)}")

    # ── Stratified split inside training for early-stopping ───────────────
    tr_idx, es_idx = stratified_split(
        y_train_full, val_fraction=preset["val_fraction"], seed=42
    )

    num_workers = 0 if os.name == "nt" else min(2, os.cpu_count() or 0)
    pin_memory  = torch.cuda.is_available()

    def make_loader(X, y, shuffle):
        return DataLoader(
            FeatureDataset(X, y),
            batch_size=preset["batch_size"],
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    train_loader    = make_loader(X_train_full[tr_idx],  y_train_full[tr_idx],  shuffle=True)
    earlystop_loader= make_loader(X_train_full[es_idx],  y_train_full[es_idx],  shuffle=False)
    val_loader      = make_loader(X_val,                 y_val,                 shuffle=False)

    # ── Build model  (QmedX: HybridQuantumClassifier + StronglyEntangling) ─
    # block="fully_connected" mirrors Ansatz.fully_connected from the original
    # script.  Swap for "efficient_su2" or "circular" as needed.
    ansatz = StronglyEntangling(block="fully_connected", layers=preset["q_depth"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = HybridQuantumClassifier(
        feature_dim      = feature_dim,
        n_qubits         = preset["n_qubits"],
        ansatz           = ansatz,
        num_classes      = num_classes,
        data_reuploading = True,          # matches original script's reupload=True
        input_dropout    = preset["input_dropout"],
        hidden_dropout   = preset["hidden_dropout"],
        head_dropout     = preset["head_dropout"],
    ).to(device)

    print(f"  Device : {device}")
    print(f"  Ansatz : {ansatz.about()}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params : {total_params:,}")

    # ── Train  (QmedX: TorchTrainer) ──────────────────────────────────────
    trainer = TorchTrainer(
        lr              = preset["learning_rate"],
        epochs          = preset["epochs"],
        weight_decay    = preset["weight_decay"],
        label_smoothing = preset["label_smoothing"],
        patience        = preset["patience"],
        min_delta       = preset["min_delta"],
        max_grad_norm   = preset["max_grad_norm"],
        verbose         = True,
    )

    print(f"\n  Training (max {preset['epochs']} epochs, patience {preset['patience']}) …")
    fit_result = trainer.fit(
        model,
        train_loader,
        earlystop_loader,
        out_dir=exp_dir,
    )

    # ── Final evaluation on held-out val set ──────────────────────────────
    print("\n  Evaluating on held-out val set …")
    eval_result = trainer.evaluate(model, val_loader)

    y_true = eval_result["y_true"]
    y_pred = eval_result["y_pred"]
    y_prob = eval_result["y_prob"]

    # ── Save artifacts ────────────────────────────────────────────────────
    save_confusion_matrix(exp_dir, y_true, y_pred, backbone)
    save_training_curves(exp_dir, fit_result["history"], backbone)
    save_classification_report(exp_dir, y_true, y_pred)
    save_epoch_csv(exp_dir, fit_result["epoch_rows"])

    metrics     = eval_result["metrics"]
    full_result = {
        "backbone"         : backbone,
        "status"           : "done",
        "device"           : str(device),
        "feature_dim"      : feature_dim,
        "num_classes"      : num_classes,
        "n_qubits"         : preset["n_qubits"],
        "q_depth"          : preset["q_depth"],
        "ansatz_block"     : ansatz.block,
        "data_reuploading" : True,
        "epochs_ran"       : len(fit_result["history"]["train_loss"]),
        "best_epoch"       : fit_result["best_epoch"],
        "best_val_f1"      : fit_result["best_val_f1"],
        "val_loss"         : eval_result["loss"],
        **{f"val_{k}": v for k, v in metrics.items()},
    }

    (exp_dir / "metrics.json").write_text(
        json.dumps({**full_result, "history": fit_result["history"]}, indent=2),
        encoding="utf-8",
    )

    summary = (
        f"Backbone      : {backbone}\n"
        f"Best epoch    : {fit_result['best_epoch']}\n"
        f"Best val F1   : {fit_result['best_val_f1']:.6f}\n"
        f"Val accuracy  : {metrics['accuracy']:.6f}\n"
        f"Val macro F1  : {metrics['f1_macro']:.6f}\n"
    )
    (exp_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(f"\n{summary}")

    return full_result


# =============================================================================
# ⑦ MAIN
# =============================================================================

def main() -> None:
    set_seed(42)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    backbones = discover_backbones(BACKBONES_WANTED)
    if not backbones:
        raise FileNotFoundError(
            f"No backbones found under {FEATURE_ROOT / DATASET}.\n"
            f"Expected: {FEATURE_ROOT / DATASET}/<backbone>/train|val/*.npy"
        )
    print(f"[INFO] Running {len(backbones)} backbone(s): {backbones}")

    all_results: list[dict] = []
    for backbone in backbones:
        try:
            result = run_backbone(backbone)
        except Exception as exc:
            print(f"  [ERROR] {backbone}: {exc}")
            result = {"backbone": backbone, "status": "error", "reason": str(exc)}
        all_results.append(result)

    # ── Combined summary ──────────────────────────────────────────────────
    summary_rows = [
        {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        for r in all_results
    ]
    summary_path = OUTPUT_ROOT / "results_summary.json"
    summary_path.write_text(
        json.dumps({"results": summary_rows}, indent=2), encoding="utf-8"
    )

    csv_path = OUTPUT_ROOT / "results_summary.csv"
    if summary_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\n[DONE] Summary saved to {OUTPUT_ROOT}")
    for r in summary_rows:
        status = r.get("status", "?")
        if status == "done":
            print(
                f"  {r['backbone']:<30s}  "
                f"acc={r.get('val_accuracy', float('nan')):.4f}  "
                f"f1={r.get('val_f1_macro', float('nan')):.4f}  "
                f"best_epoch={r.get('best_epoch', '?')}"
            )
        else:
            print(f"  {r['backbone']:<30s}  [{status}] {r.get('reason','')}")


if __name__ == "__main__":
    main()
