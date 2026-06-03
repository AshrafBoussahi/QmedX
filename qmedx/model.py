"""model.py — Build a PennyLane QNode from an encoder + ansatz pair.

The circuit topology:

    Non-reupload (encoder.reupload == False)
    ─────────────────────────────────────────
    H⊗n  →  Encode(x)  →  [Layer_1 ... Layer_L]  →  <Z>₀

    Re-upload (encoder.reupload == True)
    ─────────────────────────────────────────
    H⊗n  →  [Encode(x) → Layer_1]  →  ...  →  [Encode(x) → Layer_L]  →  <Z>₀

Readout: expectation value <Z> on qubit 0.
Classification: sign(<Z>) → 0 if <Z> < 0, else 1.
"""

from __future__ import annotations

import numpy as np

from .encode import Encoder
from .ansatz import StronglyEntangling


def build_qnode(
    encoder:      Encoder,
    ansatz:       StronglyEntangling,
    n_qubits:     int,
    device:       str = "default.qubit",
    diff_method:  str = "parameter-shift",
):
    """Construct and return a PennyLane QNode for binary classification.

    Parameters
    ----------
    encoder : Encoder
        Feature-map encoder (e.g. :class:`~qmedx.encode.AngularEncoding`).
    ansatz : StronglyEntangling
        Variational ansatz block.
    n_qubits : int
        Number of qubits.
    device : str
        PennyLane device string.  Use ``"lightning.qubit"`` for faster CPU
        simulation; ``"default.qubit"`` for compatibility.
    diff_method : str
        Gradient method passed to ``@qml.qnode``.  ``"parameter-shift"`` is
        required for hardware-compatible gradients.

    Returns
    -------
    qnode : callable
        Signature: ``qnode(inputs, params) -> float``

        * ``inputs``  — 1-D NumPy array of length
          ``encoder.required_input_dim(n_qubits)``
        * ``params``  — NumPy array of shape ``ansatz.param_shape(n_qubits)``
        * Returns: ``<Z>`` expectation on qubit 0 (scalar in [-1, +1])
    """
    import pennylane as qml

    dev      = qml.device(device, wires=n_qubits)
    reupload = getattr(encoder, "reupload", False)

    @qml.qnode(dev, diff_method=diff_method)
    def circuit(inputs: np.ndarray, params: np.ndarray) -> float:
        # ── Initialise in uniform superposition ──────────────────────────
        for q in range(n_qubits):
            qml.Hadamard(wires=q)

        # ── Encode + ansatz layers ────────────────────────────────────────
        if reupload:
            # Re-uploading: encode before every layer
            for layer in range(ansatz.layers):
                encoder.apply(inputs, n_qubits)
                ansatz.apply_single_layer(params[layer], n_qubits)
        else:
            # Single encoding, then all layers
            encoder.apply(inputs, n_qubits)
            ansatz.apply(params, n_qubits)

        # ── Readout ───────────────────────────────────────────────────────
        return qml.expval(qml.PauliZ(0))

    return circuit


def predict_batch(
    qnode,
    params: np.ndarray,
    X:      np.ndarray,
) -> np.ndarray:
    """Run the QNode on every row of ``X`` and return binary predictions.

    Parameters
    ----------
    qnode : callable
        A QNode built by :func:`build_qnode`.
    params : np.ndarray
        Trained parameters.
    X : np.ndarray, shape (n_samples, n_features)

    Returns
    -------
    preds : np.ndarray of int, shape (n_samples,)
        0 if <Z> < 0, else 1.
    """
    preds = []
    for x in X:
        z = float(qnode(x, params))
        preds.append(1 if z >= 0.0 else 0)
    return np.array(preds, dtype=np.int64)
