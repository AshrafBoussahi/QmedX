"""ansatz.py — Strongly-entangling variational ansatz.

The two-qubit entangler is a nearest-neighbor CZ chain, which is the native
two-qubit gate on Rigetti's Cepheus-1-108Q QPU.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

BlockType = Literal[
    "ry", "ry_rz", "rot", "cepheus_native",
    "fully_connected", "circular", "efficient_su2",
]

_PARAMS_PER_QUBIT: dict[str, int] = {
    "ry"             : 1,
    "ry_rz"          : 2,
    "rot"            : 3,
    "cepheus_native" : 2,
    # CNOT-based blocks — all use the RZ-RY-RZ rotation set (3 params/qubit)
    "fully_connected": 3,   # entangler: CNOT on every pair (i, j), i < j
    "circular"       : 3,   # entangler: CNOT ring (i, (i+1) % n)
    "efficient_su2"  : 3,   # entangler: CNOT nearest-neighbor (i, i+1)
}


class StronglyEntangling:
    """Strongly-entangling ansatz with nearest-neighbor CZ entangler.

    Architecture of one layer::

        [rotation block on each qubit]  ->  CZ(0,1), CZ(1,2), ..., CZ(n-2, n-1)

    Parameters
    ----------
    block : str
        Selects both the per-qubit rotation set and the two-qubit entangler.

        CZ-entangled blocks (Cepheus-1 native two-qubit gate):

        ``"ry"``
            RY only (1 param / qubit).  Entangler: nearest-neighbor CZ.

        ``"ry_rz"``
            RY, RZ (2 params / qubit).  Entangler: nearest-neighbor CZ.

        ``"rot"``
            Euler RZ-RY-RZ (3 params / qubit).  Entangler: nearest-neighbor CZ.

        ``"cepheus_native"``
            RZ-RX(π/2)-RZ (2 free params / qubit); RX(π/2) is fixed.
            Entangler: nearest-neighbor CZ.

        CNOT-entangled blocks (matches the PyTorch/TorchLayer training script):

        ``"fully_connected"``
            Euler RZ-RY-RZ (3 params / qubit).
            Entangler: all-to-all CNOT on every pair (i, j) with i < j.

        ``"circular"``
            Euler RZ-RY-RZ (3 params / qubit).
            Entangler: ring CNOT — (0,1), (1,2), ..., (n-2,n-1), (n-1,0).

        ``"efficient_su2"``
            Euler RZ-RY-RZ (3 params / qubit).
            Entangler: nearest-neighbor CNOT — (0,1), (1,2), ..., (n-2,n-1).
            Mirrors Qiskit's EfficientSU2 ansatz.

    layers : int
        Number of entangling layers (default 3).
    """

    def __init__(self, block: BlockType = "ry_rz", layers: int = 3) -> None:
        if block not in _PARAMS_PER_QUBIT:
            raise ValueError(
                f"block must be one of {list(_PARAMS_PER_QUBIT)}, got {block!r}"
            )
        self.block  = block
        self.layers = layers

    # ── Shape helpers ─────────────────────────────────────────────────────────

    def param_shape(self, n_qubits: int) -> tuple[int, int, int]:
        """Shape of the full parameter tensor: (layers, n_qubits, params_per_qubit)."""
        return (self.layers, n_qubits, _PARAMS_PER_QUBIT[self.block])

    def n_params(self, n_qubits: int) -> int:
        """Total number of trainable parameters."""
        l, q, p = self.param_shape(n_qubits)
        return l * q * p

    # ── Circuit emission ──────────────────────────────────────────────────────

    def apply_single_layer(self, params_layer: np.ndarray, n_qubits: int) -> None:
        """Emit PennyLane ops for **one** ansatz layer (rotations + entangler).

        Parameters
        ----------
        params_layer : np.ndarray, shape (n_qubits, params_per_qubit)
        n_qubits : int
        """
        for q in range(n_qubits):
            self._apply_block(params_layer[q], q)
        self._entangle(n_qubits)

    def _entangle(self, n_qubits: int) -> None:
        """Emit the two-qubit entangling layer appropriate for this block type."""
        import pennylane as qml

        if self.block == "fully_connected":
            # All-to-all CNOT: every pair (i, j) with i < j
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    qml.CNOT(wires=[i, j])

        elif self.block == "circular":
            # Ring CNOT: (0,1), (1,2), ..., (n-1, 0)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])

        elif self.block == "efficient_su2":
            # Nearest-neighbor CNOT: (0,1), (1,2), ..., (n-2, n-1)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        else:
            # CZ nearest-neighbor — Cepheus-1 native two-qubit gate
            for i in range(n_qubits - 1):
                qml.CZ(wires=[i, i + 1])

    def apply(self, params: np.ndarray, n_qubits: int) -> None:
        """Emit PennyLane ops for **all** layers.

        Parameters
        ----------
        params : np.ndarray, shape param_shape(n_qubits)
        n_qubits : int
        """
        for layer in range(self.layers):
            self.apply_single_layer(params[layer], n_qubits)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _apply_block(self, p, wire: int) -> None:
        """Emit the per-qubit rotation block for ``wire``.

        ``p`` may be a NumPy array (plain QNode) or a torch.Tensor slice
        (TorchLayer) — no explicit ``float()`` cast is applied so that
        autograd remains intact in the hybrid case.
        """
        import pennylane as qml

        if self.block == "ry":
            qml.RY(p[0], wires=wire)

        elif self.block == "ry_rz":
            qml.RY(p[0], wires=wire)
            qml.RZ(p[1], wires=wire)

        elif self.block in ("rot", "fully_connected", "circular", "efficient_su2"):
            # All four share the same Euler RZ-RY-RZ rotation set
            qml.RZ(p[0], wires=wire)
            qml.RY(p[1], wires=wire)
            qml.RZ(p[2], wires=wire)

        elif self.block == "cepheus_native":
            # Native Cepheus-1: RZ(θ) · RX(π/2) · RZ(φ)
            qml.RZ(p[0],       wires=wire)
            qml.RX(np.pi / 2,  wires=wire)   # fixed gate
            qml.RZ(p[1],       wires=wire)

    # ── Metadata ──────────────────────────────────────────────────────────────

    def about(self) -> dict:
        return {
            "name"   : "StronglyEntangling",
            "block"  : self.block,
            "layers" : self.layers,
        }
