"""experiment.py — End-to-end experiment orchestrator.

:class:`Experiment` wires together every component, runs the full pipeline,
and exposes a :meth:`export_cepheus` method that writes the hardware payload
and a standalone pyQuil script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .encode  import Encoder
from .ansatz  import StronglyEntangling
from .normalize import Normalizer, Compose
from .reduce  import Reducer
from .train   import AdamWTrainer, linear_probe
from .model   import build_qnode, predict_batch
from .geometry import compute_all


class Experiment:
    """Wire components and run a full quantum-classification experiment.

    Parameters
    ----------
    data : tuple
        Either ``(X, y)`` — will be split 80/20 stratified internally — or
        ``(X_train, y_train, X_test, y_test)`` for explicit splits.
    normalizer : Normalizer
        Applied after reduction.  ``Compose([L2(), ISP()])`` is the recommended
        default.
    reducer : Reducer
        Dimensionality reduction.  ``n_components`` is set automatically so
        that the post-normalisation feature size matches
        ``encoder.required_input_dim(n_qubits)``.
    encoder : Encoder
        Feature map that encodes reduced+normalised features into a quantum
        state.
    ansatz : StronglyEntangling
        Variational quantum circuit block.
    n_qubits : int
        Number of qubits for the QPU / simulator.
    trainer : AdamWTrainer
        Optimizer for the variational parameters.
    test_size : float
        Fraction used for testing when only ``(X, y)`` is supplied (default 0.2).
    random_state : int
        Global seed for train/test split and parameter initialisation.

    Examples
    --------
    >>> from qmedx.data import load_features
    >>> from qmedx.normalize import Compose, L2, ISP
    >>> from qmedx.reduce import SparseRandomProjection
    >>> from qmedx.encode import AngularEncoding
    >>> from qmedx.ansatz import StronglyEntangling
    >>> from qmedx.train import AdamWTrainer
    >>> from qmedx.experiment import Experiment
    >>>
    >>> X, y = load_features("Covid", "dinov3_vits16")
    >>> exp = Experiment(
    ...     data=(X, y),
    ...     normalizer=Compose([L2(), ISP()]),
    ...     reducer=SparseRandomProjection(),
    ...     encoder=AngularEncoding(reupload=True),
    ...     ansatz=StronglyEntangling(block="cepheus_native", layers=3),
    ...     n_qubits=8,
    ...     trainer=AdamWTrainer(lr=0.01, epochs=100),
    ... )
    >>> result = exp.run()
    >>> exp.export_cepheus("out/")
    """

    def __init__(
        self,
        data:         tuple,
        normalizer:   Normalizer,
        reducer:      Reducer,
        encoder:      Encoder,
        ansatz:       StronglyEntangling,
        n_qubits:     int,
        trainer:      AdamWTrainer,
        test_size:    float = 0.2,
        random_state: int   = 42,
    ) -> None:
        self.data         = data
        self.normalizer   = normalizer
        self.reducer      = reducer
        self.encoder      = encoder
        self.ansatz       = ansatz
        self.n_qubits     = n_qubits
        self.trainer      = trainer
        self.test_size    = test_size
        self.random_state = random_state

        # Set after run()
        self._result:       dict | None       = None
        self._X_test_enc:   np.ndarray | None = None
        self._y_test:       np.ndarray | None = None
        self._trained_params: np.ndarray | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """Execute the full pipeline.

        Steps
        -----
        1. Unpack / split data.
        2. Resolve ``reducer.n_components`` so that post-normalisation features
           match ``encoder.required_input_dim(n_qubits)``.
        3. Fit reducer on ``X_train``; transform train + test.
        4. Normalise both splits.
        5. Compute geometry metrics on the **original** ``X_train``.
        6. Build QNode, initialise and train parameters.
        7. Evaluate quantum accuracy on test set.
        8. Run linear-probe ablation on the same encoder-ready features.
        9. Return a flat result dict.

        Returns
        -------
        dict
            Keys: all geometry metrics, ``q_acc``, ``lin_acc``,
            ``quantum_gain``, ``trained_params``, ``losses``, ``config``.
        """
        # ── 1. Data ───────────────────────────────────────────────────────
        X_train, y_train, X_test, y_test = self._unpack_data()

        # ── 2. Resolve n_components ───────────────────────────────────────
        required = self.encoder.required_input_dim(self.n_qubits)
        # The normaliser may add dimensions (e.g. ISP adds 1).
        # We need: normaliser.output_dim(n_components) == required
        # => n_components = required - delta, where delta = output_dim(0)
        delta = self.normalizer.output_dim(0) if isinstance(self.normalizer, Compose) \
                else (self.normalizer.output_dim(1) - 1)
        self.reducer.n_components = max(1, required - delta)

        # ── 3. Reduce ─────────────────────────────────────────────────────
        X_tr_r = self.reducer.fit_transform(X_train, y_train)
        X_te_r = self.reducer.transform(X_test)

        # ── 4. Normalise ──────────────────────────────────────────────────
        X_tr_n = self.normalizer.normalize(X_tr_r)
        X_te_n = self.normalizer.normalize(X_te_r)

        # Verify shape matches encoder expectation
        enc_dim = self.encoder.required_input_dim(self.n_qubits)
        if X_tr_n.shape[1] != enc_dim:
            raise RuntimeError(
                f"After reduction + normalisation, feature dim is "
                f"{X_tr_n.shape[1]}, but encoder expects {enc_dim}.  "
                f"(n_components={self.reducer.n_components}, delta={delta})"
            )

        # ── 5. Geometry on original features ─────────────────────────────
        print("[Experiment] Computing geometry metrics …")
        geometry = compute_all(X_train, y_train, self.n_qubits)

        # ── 6. Build QNode + initialise params ────────────────────────────
        qnode = build_qnode(
            self.encoder, self.ansatz, self.n_qubits,
            diff_method="parameter-shift",
        )
        rng    = np.random.default_rng(self.random_state)
        params = rng.uniform(
            -np.pi, np.pi, self.ansatz.param_shape(self.n_qubits)
        ).astype(np.float64)

        # ── 7. Train ──────────────────────────────────────────────────────
        print(
            f"[Experiment] Training QNode  "
            f"({self.n_qubits} qubits, "
            f"{self.ansatz.n_params(self.n_qubits)} params, "
            f"{self.trainer.epochs} epochs) …"
        )
        trained_params, losses = self.trainer.train(
            qnode, params, X_tr_n, y_train
        )

        # ── 8. Evaluate quantum accuracy ──────────────────────────────────
        print("[Experiment] Evaluating …")
        preds  = predict_batch(qnode, trained_params, X_te_n)
        q_acc  = float(np.mean(preds == y_test))

        # ── 9. Linear probe ablation ──────────────────────────────────────
        lin_acc = linear_probe(X_tr_n, y_train, X_te_n, y_test,
                               random_state=self.random_state)

        # ── Store for export_cepheus ──────────────────────────────────────
        self._X_test_enc     = X_te_n
        self._y_test         = y_test
        self._trained_params = trained_params

        result = {
            **geometry,
            "q_acc"         : q_acc,
            "lin_acc"       : lin_acc,
            "quantum_gain"  : q_acc - lin_acc,
            "trained_params": trained_params,
            "losses"        : losses,
            "config"        : self._config(),
        }
        self._result = result

        print(
            f"[Experiment] Done.  q_acc={q_acc:.4f}  "
            f"lin_acc={lin_acc:.4f}  gain={q_acc - lin_acc:+.4f}"
        )
        return result

    def export_cepheus(self, out_dir: str | Path) -> None:
        """Write ``cepheus_payload.npz`` and ``cepheus_run.py`` to *out_dir*.

        Must be called after :meth:`run`.

        Parameters
        ----------
        out_dir : str | Path
            Directory to write the hardware export files into (created if needed).
        """
        if self._trained_params is None:
            raise RuntimeError("Call run() before export_cepheus().")

        from .hardware import export_cepheus as _export
        _export(
            out_dir      = out_dir,
            config       = self._config(),
            trained_params = self._trained_params,
            X_test       = self._X_test_enc,
            y_test       = self._y_test,
        )

    # ── Results persistence ────────────────────────────────────────────────────

    def append_to_csv(self, csv_path: str | Path) -> None:
        """Append the scalar results from :meth:`run` to a CSV file.

        Non-scalar fields (``trained_params``, ``losses``, ``config``) are
        omitted from the CSV row.

        Parameters
        ----------
        csv_path : str | Path
            Path to the results CSV (created if it does not exist).
        """
        if self._result is None:
            raise RuntimeError("Call run() first.")

        skip  = {"trained_params", "losses", "config"}
        row   = {k: v for k, v in self._result.items() if k not in skip}
        row.update(self._flat_config())

        path = Path(csv_path)
        df   = pd.DataFrame([row])
        if path.exists():
            df.to_csv(path, mode="a", header=False, index=False)
        else:
            df.to_csv(path, index=False)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _unpack_data(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(self.data) == 4:
            return self.data  # type: ignore[return-value]
        X, y = self.data
        # train_test_split returns (X_train, X_test, y_train, y_test) —
        # reorder to the (X_train, y_train, X_test, y_test) convention used throughout.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size    = self.test_size,
            random_state = self.random_state,
            stratify     = y,
        )
        return X_train, y_train, X_test, y_test

    def _config(self) -> dict:
        return {
            "n_qubits"    : self.n_qubits,
            "normalizer"  : self.normalizer.about(),
            "reducer"     : self.reducer.about(),
            "encoder"     : self.encoder.about(),
            "ansatz"      : self.ansatz.about(),
            "trainer"     : self.trainer.about(),
        }

    def _flat_config(self) -> dict:
        cfg = self._config()
        return {
            "n_qubits"         : cfg["n_qubits"],
            "normalizer"       : cfg["normalizer"]["name"],
            "reducer"          : cfg["reducer"]["name"],
            "n_components"     : cfg["reducer"]["n_components"],
            "encoder"          : cfg["encoder"]["name"],
            "reupload"         : cfg["encoder"].get("reupload", False),
            "ansatz_block"     : cfg["ansatz"]["block"],
            "ansatz_layers"    : cfg["ansatz"]["layers"],
            "trainer_lr"       : cfg["trainer"]["lr"],
            "trainer_epochs"   : cfg["trainer"]["epochs"],
        }
