"""train.py — Training utilities for variational quantum classifiers.

:class:`AdamWTrainer`
    Drives a plain PennyLane QNode with PennyLane's AdamOptimizer
    (parameter-shift compatible).  Used by :class:`~qmedx.experiment.Experiment`.

:class:`TorchTrainer`
    Full PyTorch training loop for :class:`~qmedx.hybrid.HybridQuantumClassifier`
    (or any ``nn.Module``).  Provides AdamW, CrossEntropyLoss with label
    smoothing, ReduceLROnPlateau scheduling, early stopping, gradient clipping,
    and per-epoch metric history.

:func:`linear_probe`
    Stand-alone logistic-regression baseline on encoder-ready features.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


# ── Trainer ───────────────────────────────────────────────────────────────────

class AdamWTrainer:
    """Train a PennyLane QNode using the AdamOptimizer with a hinge loss.

    Parameters
    ----------
    lr : float
        Learning rate (default 0.01).
    epochs : int
        Full passes over the training set (default 100).
    batch_size : int | None
        Samples per gradient step.  ``None`` uses the full training set.
    verbose : bool
        Print loss every 10 epochs when ``True``.
    random_state : int
        Seed for batch sampling reproducibility.
    """

    def __init__(
        self,
        lr:           float = 0.01,
        epochs:       int   = 100,
        batch_size:   int | None = None,
        verbose:      bool  = False,
        random_state: int   = 42,
    ) -> None:
        self.lr           = lr
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.verbose      = verbose
        self.random_state = random_state

    def train(
        self,
        qnode,
        params:  np.ndarray,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> tuple[np.ndarray, list[float]]:
        """Minimise the hinge loss  L = mean(max(0, 1 - y * <Z>)).

        Parameters
        ----------
        qnode : callable
            PennyLane QNode with signature ``(inputs, params) -> float``.
        params : np.ndarray
            Initial trainable parameters (shape from
            :meth:`~qmedx.ansatz.StronglyEntangling.param_shape`).
        X_train : np.ndarray, shape (n, d)
        y_train : np.ndarray of {0, 1}

        Returns
        -------
        params : np.ndarray
            Trained parameters.
        losses : list[float]
            Per-epoch mean hinge loss.
        """
        import pennylane as qml

        rng    = np.random.default_rng(self.random_state)
        opt    = qml.AdamOptimizer(stepsize=self.lr)
        labels = (2 * y_train.astype(float) - 1)      # {0,1} -> {-1,+1}
        n      = len(X_train)
        bs     = n if self.batch_size is None else min(self.batch_size, n)

        def cost(p: np.ndarray) -> float:
            idx   = rng.choice(n, size=bs, replace=False)
            total = sum(
                np.maximum(0.0, 1.0 - labels[i] * qnode(X_train[i], p))
                for i in idx
            )
            return total / bs

        losses: list[float] = []
        for ep in range(self.epochs):
            params, loss_val = opt.step_and_cost(cost, params)
            losses.append(float(loss_val))
            if self.verbose and ep % 10 == 0:
                print(f"  [AdamWTrainer] epoch {ep:4d}  loss={loss_val:.4f}")

        return params, losses

    def about(self) -> dict:
        return {
            "name"       : "AdamWTrainer",
            "lr"         : self.lr,
            "epochs"     : self.epochs,
            "batch_size" : self.batch_size,
        }


# ── TorchTrainer ──────────────────────────────────────────────────────────────

class TorchTrainer:
    """Full PyTorch training loop for hybrid quantum (or classical) nn.Modules.

    Mirrors the training setup of the original lung-classification script:
    AdamW optimiser, cross-entropy with label smoothing,
    ReduceLROnPlateau scheduler, patience-based early stopping, and
    gradient clipping.

    Parameters
    ----------
    lr : float
        Initial learning rate (default ``1e-3``).
    epochs : int
        Maximum training epochs (default ``100``).
    weight_decay : float
        AdamW weight-decay regularisation (default ``1e-3``).
    label_smoothing : float
        Label-smoothing parameter for ``CrossEntropyLoss`` (default ``0.05``).
    patience : int
        Early-stopping patience in epochs (default ``15``).
    min_delta : float
        Minimum improvement in val macro-F1 to reset the patience counter
        (default ``1e-4``).
    max_grad_norm : float
        Maximum L2 norm for gradient clipping (default ``1.0``).
    lr_factor : float
        ReduceLROnPlateau reduction factor (default ``0.5``).
    lr_patience : int
        Epochs without improvement before the scheduler reduces the LR
        (default ``5``).
    min_lr : float
        Minimum LR floor for the scheduler (default ``1e-6``).
    verbose : bool
        Print a summary line each epoch when ``True``.
    """

    def __init__(
        self,
        lr:              float = 1e-3,
        epochs:          int   = 100,
        weight_decay:    float = 1e-3,
        label_smoothing: float = 0.05,
        patience:        int   = 15,
        min_delta:       float = 1e-4,
        max_grad_norm:   float = 1.0,
        lr_factor:       float = 0.5,
        lr_patience:     int   = 5,
        min_lr:          float = 1e-6,
        verbose:         bool  = True,
    ) -> None:
        self.lr              = lr
        self.epochs          = epochs
        self.weight_decay    = weight_decay
        self.label_smoothing = label_smoothing
        self.patience        = patience
        self.min_delta       = min_delta
        self.max_grad_norm   = max_grad_norm
        self.lr_factor       = lr_factor
        self.lr_patience     = lr_patience
        self.min_lr          = min_lr
        self.verbose         = verbose

    # ── Public API ─────────────────────────────────────────────────────────

    def fit(
        self,
        model,
        train_loader,
        val_loader,
        out_dir=None,
    ) -> dict:
        """Train ``model`` and return history + checkpoint metadata.

        Parameters
        ----------
        model : nn.Module
            The model to train (moved to the detected device automatically).
        train_loader : DataLoader
            Batches used for gradient updates.
        val_loader : DataLoader
            Batches used for early-stopping metric (macro-F1 on val loss).
        out_dir : str | Path | None
            If provided, the best model state-dict is saved to
            ``out_dir/best_model.pth`` when a new best is found.

        Returns
        -------
        dict with keys:

        ``history`` : dict of lists
            ``train_loss``, ``train_acc``, ``train_f1_macro``,
            ``val_loss``, ``val_acc``, ``val_f1_macro``, ``lr``.
        ``epoch_rows`` : list[dict]
            One dict per epoch with all scalar metrics — ready for CSV export.
        ``best_epoch`` : int
        ``best_val_f1`` : float
        ``best_model_path`` : str | None
        """
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from pathlib import Path

        device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model     = model.to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
        optimizer = optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min",
            factor=self.lr_factor, patience=self.lr_patience, min_lr=self.min_lr,
        )

        best_val_f1    = -1.0
        best_epoch     = 0
        patience_ctr   = 0
        best_model_path = None

        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            best_model_path = str(out_dir / "best_model.pth")

        history: dict[str, list] = {
            "train_loss": [], "train_acc": [], "train_f1_macro": [],
            "val_loss":   [], "val_acc":   [], "val_f1_macro":   [],
            "lr": [],
        }
        epoch_rows: list[dict] = []

        for ep in range(self.epochs):
            # ── Training pass ─────────────────────────────────────────────
            tr_loss, tr_m, _, _, _ = self._run_epoch(
                model, train_loader, criterion, device, optimizer
            )
            # ── Validation pass ───────────────────────────────────────────
            va_loss, va_m, _, _, _ = self._run_epoch(
                model, val_loader, criterion, device, optimizer=None
            )

            scheduler.step(va_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])

            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_m["accuracy"])
            history["train_f1_macro"].append(tr_m["f1_macro"])
            history["val_loss"].append(va_loss)
            history["val_acc"].append(va_m["accuracy"])
            history["val_f1_macro"].append(va_m["f1_macro"])
            history["lr"].append(current_lr)

            row = {
                "epoch": ep + 1,
                "train_loss": tr_loss,
                **{f"train_{k}": v for k, v in tr_m.items()},
                "val_loss": va_loss,
                **{f"val_{k}": v for k, v in va_m.items()},
                "lr": current_lr,
            }
            epoch_rows.append(row)

            if self.verbose:
                print(
                    f"  epoch {ep + 1:4d}/{self.epochs}  "
                    f"tr_loss={tr_loss:.4f}  tr_f1={tr_m['f1_macro']:.4f}  "
                    f"va_loss={va_loss:.4f}  va_f1={va_m['f1_macro']:.4f}  "
                    f"lr={current_lr:.2e}"
                )

            # ── Early stopping ────────────────────────────────────────────
            if va_m["f1_macro"] > best_val_f1 + self.min_delta:
                best_val_f1 = va_m["f1_macro"]
                best_epoch  = ep + 1
                patience_ctr = 0
                if best_model_path:
                    import torch
                    torch.save(model.state_dict(), best_model_path)
            else:
                patience_ctr += 1
                if patience_ctr >= self.patience:
                    if self.verbose:
                        print(f"  [EarlyStopping] stopped at epoch {ep + 1}")
                    break

        # Restore best weights if available
        if best_model_path:
            import torch
            from pathlib import Path
            p = Path(best_model_path)
            if p.exists():
                model.load_state_dict(torch.load(best_model_path, map_location=device))

        return {
            "history"         : history,
            "epoch_rows"      : epoch_rows,
            "best_epoch"      : best_epoch,
            "best_val_f1"     : best_val_f1,
            "best_model_path" : best_model_path,
        }

    def evaluate(self, model, loader) -> dict:
        """Run one forward pass over ``loader`` and return metrics + predictions.

        Parameters
        ----------
        model : nn.Module  (already on the correct device)
        loader : DataLoader

        Returns
        -------
        dict with keys:
            ``loss`` : float,
            ``metrics`` : dict (same keys as :func:`~qmedx.metrics.compute_metrics`),
            ``y_true`` : list[int],
            ``y_pred`` : list[int],
            ``y_prob`` : np.ndarray, shape (n, n_classes)
        """
        import torch
        import torch.nn as nn

        device    = next(model.parameters()).device
        criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
        loss, metrics, y_true, y_pred, y_prob = self._run_epoch(
            model, loader, criterion, device, optimizer=None
        )
        return {
            "loss"    : loss,
            "metrics" : metrics,
            "y_true"  : y_true,
            "y_pred"  : y_pred,
            "y_prob"  : y_prob,
        }

    def about(self) -> dict:
        return {
            "name"            : "TorchTrainer",
            "lr"              : self.lr,
            "epochs"          : self.epochs,
            "weight_decay"    : self.weight_decay,
            "label_smoothing" : self.label_smoothing,
            "patience"        : self.patience,
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    def _run_epoch(self, model, loader, criterion, device, optimizer):
        """Single train or eval pass.  Returns (loss, metrics, y_true, y_pred, y_prob)."""
        import torch
        import numpy as np
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        is_train = optimizer is not None
        model.train(is_train)

        total_loss = 0.0
        y_true_all, y_pred_all, y_prob_batches = [], [], []

        ctx = torch.enable_grad() if is_train else torch.no_grad()
        with ctx:
            for feats, labels in loader:
                feats  = feats.to(device)
                labels = labels.to(device)

                if is_train:
                    optimizer.zero_grad(set_to_none=True)

                logits = model(feats)
                loss   = criterion(logits, labels)

                if is_train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.max_grad_norm
                    )
                    optimizer.step()

                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                preds = probs.argmax(axis=1)

                total_loss += float(loss.item())
                y_true_all.extend(labels.detach().cpu().numpy().tolist())
                y_pred_all.extend(preds.tolist())
                y_prob_batches.append(probs)

        y_prob = np.concatenate(y_prob_batches, axis=0) if y_prob_batches else None
        avg_loss = total_loss / max(1, len(loader))

        # Inline lightweight metrics (avoids importing metrics.py here)
        metrics = {
            "accuracy"  : float(accuracy_score(y_true_all, y_pred_all)),
            "f1_macro"  : float(f1_score(y_true_all, y_pred_all, average="macro",    zero_division=0)),
            "f1_weighted": float(f1_score(y_true_all, y_pred_all, average="weighted", zero_division=0)),
            "precision_macro": float(precision_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
            "recall_macro"   : float(recall_score(y_true_all, y_pred_all, average="macro",    zero_division=0)),
        }
        return avg_loss, metrics, y_true_all, y_pred_all, y_prob


# ── Linear probe ──────────────────────────────────────────────────────────────

def linear_probe(
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    X_test:       np.ndarray,
    y_test:       np.ndarray,
    random_state: int = 42,
) -> float:
    """Fit a logistic-regression classifier and return test accuracy.

    Intended as the classical baseline ablation: it evaluates what accuracy a
    purely linear model can achieve on the same encoder-ready features that the
    quantum classifier receives, on the *same* test split.

    Parameters
    ----------
    X_train, y_train : training split of encoder-ready features.
    X_test,  y_test  : test split of encoder-ready features.

    Returns
    -------
    float
        Test accuracy in [0, 1].
    """
    clf = LogisticRegression(max_iter=2000, random_state=random_state)
    clf.fit(X_train, y_train)
    return float(clf.score(X_test, y_test))
