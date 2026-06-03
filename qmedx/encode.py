"""encode.py — Quantum feature encoders.

An encoder translates a classical feature vector into a quantum state by
emitting PennyLane gate operations inside a QNode.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


# ── Base ──────────────────────────────────────────────────────────────────────

class Encoder(ABC):
    """Abstract base for quantum feature encoders."""

    @abstractmethod
    def apply(self, inputs: np.ndarray, n_qubits: int) -> None:
        """Emit PennyLane operations for one encoding pass.

        Must be called inside an active PennyLane QNode context.

        Parameters
        ----------
        inputs : np.ndarray
            1-D feature vector, length ``required_input_dim(n_qubits)``.
        n_qubits : int
        """

    @abstractmethod
    def required_input_dim(self, n_qubits: int) -> int:
        """Feature size required per sample AFTER reduction + normalisation."""

    @abstractmethod
    def about(self) -> dict:
        """Return a serialisable description."""


# ── Implementations ───────────────────────────────────────────────────────────

class AngularEncoding(Encoder):
    """Per-qubit angular feature map with optional data re-uploading.

    For each qubit *i* the following three gates are emitted::

        RY(x_i)
        RZ(x_i)
        RZ(x_i²)

    The quadratic term ``x_i²`` introduces non-linearity without extra qubits.

    Parameters
    ----------
    reupload : bool
        If ``True``, the encoding block is re-applied before **every** ansatz
        layer (data re-uploading, Pérez-Salinas et al. 2020).
        If ``False``, the encoding is applied once before the first layer.

    Notes
    -----
    ``required_input_dim(n_qubits) = n_qubits``.  This is the recommended
    encoder for hardware runs on Cepheus-1 because the circuit depth is O(n).
    """

    def __init__(self, reupload: bool = False) -> None:
        self.reupload = reupload

    def required_input_dim(self, n_qubits: int) -> int:
        return n_qubits

    def about(self) -> dict:
        return {"name": "AngularEncoding", "reupload": self.reupload}

    def apply(self, inputs: np.ndarray, n_qubits: int) -> None:
        import pennylane as qml
        for i in range(n_qubits):
            qml.RY(float(inputs[i]),          wires=i)
            qml.RZ(float(inputs[i]),          wires=i)
            qml.RZ(float(inputs[i] ** 2),     wires=i)


class MottonenEncoding(Encoder):
    """Amplitude encoding via Mottonen state preparation.

    Loads a unit-norm feature vector of length ``2**n_qubits`` directly into the
    computational-basis amplitudes via :func:`qml.MottonenStatePreparation`.

    Notes
    -----
    ``required_input_dim(n_qubits) = 2**n_qubits``.

    This encoding uses deep state-preparation circuits (gate count exponential in
    ``n_qubits``).  It is recommended for **simulation only**; for hardware runs
    on Cepheus prefer :class:`AngularEncoding`.  Data re-uploading is not
    supported because the Mottonen circuit overwrites the entire state register.
    """

    #: Reuploading is not supported for amplitude encoding.
    reupload: bool = False

    def required_input_dim(self, n_qubits: int) -> int:
        return 2 ** n_qubits

    def about(self) -> dict:
        return {"name": "MottonenEncoding"}

    def apply(self, inputs: np.ndarray, n_qubits: int) -> None:
        import pennylane as qml
        norm  = np.linalg.norm(inputs)
        state = inputs / (norm + 1e-15)
        qml.MottonenStatePreparation(state, wires=list(range(n_qubits)))
