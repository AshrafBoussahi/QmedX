"""qmedx — Quantum Medical-Imaging Classification Research Toolkit.

Compose experiments by chaining components::

    from qmedx.data      import load_features
    from qmedx.normalize import Compose, L2, ISP
    from qmedx.reduce    import SparseRandomProjection
    from qmedx.encode    import AngularEncoding
    from qmedx.ansatz    import StronglyEntangling
    from qmedx.train     import AdamWTrainer
    from qmedx.experiment import Experiment

    X, y   = load_features("Covid", "dinov3_vits16")
    result = Experiment(
        data        = (X, y),
        normalizer  = Compose([L2(), ISP()]),
        reducer     = SparseRandomProjection(),
        encoder     = AngularEncoding(reupload=True),
        ansatz      = StronglyEntangling(block="cepheus_native", layers=3),
        n_qubits    = 8,
        trainer     = AdamWTrainer(lr=0.01, epochs=100),
    ).run()
"""

from .data       import load_features, load_train_test, set_features_root
from .normalize  import L2, ISP, Compose, L2Normalizer, ISPNormalizer
from .reduce     import SparseRandomProjection, PCA, AutoEncoder, LinearLayer
from .encode     import AngularEncoding, MottonenEncoding
from .ansatz     import StronglyEntangling
from .model      import build_qnode, predict_batch
from .train      import AdamWTrainer, TorchTrainer, linear_probe
from .hybrid     import HybridQuantumClassifier
from .experiment import Experiment
from .geometry   import (
    effective_rank, twonn, fisher_ratio, svm_margin,
    knn_consistency, reconstruction_loss, compute_all,
    plot_geometry_summary, plot_separability,
)

__version__ = "0.1.0"
__all__ = [
    # data
    "load_features", "load_train_test", "set_features_root",
    # normalizers
    "L2", "ISP", "Compose", "L2Normalizer", "ISPNormalizer",
    # reducers
    "SparseRandomProjection", "PCA", "AutoEncoder", "LinearLayer",
    # encoders
    "AngularEncoding", "MottonenEncoding",
    # ansatz
    "StronglyEntangling",
    # model
    "build_qnode", "predict_batch",
    # train
    "AdamWTrainer", "TorchTrainer", "linear_probe",
    # hybrid model
    "HybridQuantumClassifier",
    # experiment
    "Experiment",
    # geometry
    "effective_rank", "twonn", "fisher_ratio", "svm_margin",
    "knn_consistency", "reconstruction_loss", "compute_all",
    "plot_geometry_summary", "plot_separability",
]
