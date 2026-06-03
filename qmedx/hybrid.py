"""hybrid.py — Hybrid classical-quantum classifier as a PyTorch nn.Module.

:class:`HybridQuantumClassifier` stacks:

    Classical pre-processor  (LayerNorm → Dropout → Linear → GELU → Dropout → Linear)
        ↓  tanh(·) × π  — squashes features into the [-π, π] encoding range
    Variational Quantum Circuit  (qml.qnn.TorchLayer — differentiable, batched)
        ↓
    Quantum LayerNorm
        ↓
    Output head  (Dropout → Linear → logits)

Gradients flow end-to-end through both the classical and quantum layers via
PennyLane's ``interface="torch"`` back-end.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .ansatz import StronglyEntangling, _PARAMS_PER_QUBIT


class HybridQuantumClassifier(nn.Module):
    """Hybrid classical + variational-quantum classifier.

    Parameters
    ----------
    feature_dim : int
        Dimension of the raw input features (after backbone extraction).
    n_qubits : int
        Number of qubits; also the bottleneck dimension of the pre-processor.
    ansatz : StronglyEntangling
        Ansatz object that defines the block type and number of layers.
        Supports all blocks including the CNOT-based ones
        (``"fully_connected"``, ``"circular"``, ``"efficient_su2"``).
    num_classes : int
        Number of output classes (default 2).
    data_reuploading : bool
        If ``True``, the angular encoding is repeated before every ansatz
        layer (data re-uploading, Pérez-Salinas et al. 2020).
    input_dropout : float
        Dropout rate applied to the raw input (default 0.2).
    hidden_dropout : float
        Dropout rate inside the pre-processor MLP (default 0.3).
    head_dropout : float
        Dropout rate before the output linear layer (default 0.2).

    Notes
    -----
    The VQC weight tensor shape is derived automatically from
    ``ansatz.param_shape(n_qubits)``.  The encoding gate sequence per
    qubit is RY(x_i) · RZ(x_i) · RZ(x_i²) — matching the AngularEncoding
    defined in :mod:`qmedx.encode`.
    """

    def __init__(
        self,
        feature_dim:      int,
        n_qubits:         int,
        ansatz:           StronglyEntangling,
        num_classes:      int   = 2,
        data_reuploading: bool  = False,
        input_dropout:    float = 0.2,
        hidden_dropout:   float = 0.3,
        head_dropout:     float = 0.2,
    ) -> None:
        super().__init__()

        self.n_qubits         = n_qubits
        self.ansatz           = ansatz
        self.data_reuploading = data_reuploading

        # ── Classical pre-processor ───────────────────────────────────────
        hidden_dim = max(32, min(256, feature_dim // 2))
        self.preprocess = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(input_dropout),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(hidden_dropout),
            nn.Linear(hidden_dim, n_qubits),
        )

        # ── Post-quantum normalisation ────────────────────────────────────
        self.quantum_norm = nn.LayerNorm(n_qubits)

        # ── Output head ───────────────────────────────────────────────────
        self.output_head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(n_qubits, num_classes),
        )

        # ── Build the TorchLayer VQC ──────────────────────────────────────
        self.vqc = self._build_torchlayer(n_qubits, ansatz, data_reuploading)

    # ── Forward pass ──────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, feature_dim)

        Returns
        -------
        logits : torch.Tensor, shape (batch, num_classes)
        """
        dev = x.device
        x   = self.preprocess(x)
        x   = torch.tanh(x) * np.pi          # squash to encoding range
        # default.qubit is CPU-based: send to CPU, run VQC, return to original device.
        # Gradients flow through .cpu() / .to() so classical layers still train on GPU.
        x   = self.vqc(x.cpu()).to(dev)
        x   = self.quantum_norm(x)
        return self.output_head(x)

    def to(self, *args, **kwargs):
        """Move classical layers to device while keeping TorchLayer weights on CPU.

        ``default.qubit`` is a CPU-only simulator; its parameters must remain on
        CPU regardless of where the rest of the model lives.
        """
        ret = super().to(*args, **kwargs)
        if hasattr(self, "vqc") and hasattr(self.vqc, "weights"):
            self.vqc.weights.data = self.vqc.weights.data.cpu()
        return ret

    # ── VQC builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_torchlayer(
        n_qubits:         int,
        ansatz:           StronglyEntangling,
        data_reuploading: bool,
    ):
        """Construct and return the ``qml.qnn.TorchLayer`` for the VQC.

        The QNode is closed over ``n_qubits``, ``ansatz.block``,
        ``ansatz.layers``, and ``data_reuploading`` so that the TorchLayer
        carries no Python references to the outer ``HybridQuantumClassifier``
        object (avoids pickle issues with multiprocessing DataLoaders).
        """
        import pennylane as qml

        block   = ansatz.block
        layers  = ansatz.layers
        ppq     = _PARAMS_PER_QUBIT[block]
        dev     = qml.device("default.qubit", wires=n_qubits)

        # ── Encoding helper (batched: inputs has shape [batch, n_qubits]) ─
        def _encode(inputs):
            for i in range(n_qubits):
                qml.RY(inputs[:, i],       wires=i)
                qml.RZ(inputs[:, i],       wires=i)
                qml.RZ(inputs[:, i] ** 2,  wires=i)

        # ── Rotation block helper ─────────────────────────────────────────
        def _rotate(weights_layer):
            # weights_layer: shape (n_qubits, ppq) — torch scalars, autograd-safe
            for q in range(n_qubits):
                p = weights_layer[q]
                if block in ("rot", "fully_connected", "circular", "efficient_su2"):
                    qml.RZ(p[0], wires=q)
                    qml.RY(p[1], wires=q)
                    qml.RZ(p[2], wires=q)
                elif block == "ry_rz":
                    qml.RY(p[0], wires=q)
                    qml.RZ(p[1], wires=q)
                elif block == "ry":
                    qml.RY(p[0], wires=q)
                elif block == "cepheus_native":
                    qml.RZ(p[0],      wires=q)
                    qml.RX(np.pi / 2, wires=q)
                    qml.RZ(p[1],      wires=q)

        # ── Entangler helper ──────────────────────────────────────────────
        def _entangle():
            if block == "fully_connected":
                for i in range(n_qubits):
                    for j in range(i + 1, n_qubits):
                        qml.CNOT(wires=[i, j])
            elif block == "circular":
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
            elif block == "efficient_su2":
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            else:
                # CZ nearest-neighbor (Cepheus-1 native)
                for i in range(n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])

        # ── QNode ─────────────────────────────────────────────────────────
        @qml.qnode(dev, interface="torch")
        def qnode(inputs, weights):
            # inputs  : (batch, n_qubits)   — classical features
            # weights : (layers, n_qubits, ppq) — trainable VQC params

            if data_reuploading:
                for l in range(layers):
                    _encode(inputs)
                    _rotate(weights[l])
                    _entangle()
            else:
                _encode(inputs)
                for l in range(layers):
                    _rotate(weights[l])
                    _entangle()

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shape = (layers, n_qubits, ppq)
        return qml.qnn.TorchLayer(qnode, {"weights": weight_shape})

    # ── Convenience ───────────────────────────────────────────────────────

    def about(self) -> dict:
        return {
            "name"             : "HybridQuantumClassifier",
            "n_qubits"         : self.n_qubits,
            "ansatz"           : self.ansatz.about(),
            "data_reuploading" : self.data_reuploading,
        }
