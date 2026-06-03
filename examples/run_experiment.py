"""examples/run_experiment.py — Full QmedX usage demonstration.

Run from the QmedX/ root directory:

    python examples/run_experiment.py

Requires PennyLane, scikit-learn, numpy, pandas to be installed.
PyTorch is only required if you swap in AutoEncoder or LinearLayer.
"""

import sys
from pathlib import Path

# Make qmedx importable when running from the examples/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qmedx.data       import load_features, load_train_test
from qmedx.normalize  import L2, ISP, Compose
from qmedx.reduce     import SparseRandomProjection, PCA
from qmedx.encode     import AngularEncoding, MottonenEncoding
from qmedx.ansatz     import StronglyEntangling
from qmedx.train      import AdamWTrainer
from qmedx.experiment import Experiment


# =============================================================================
# Example 1 — Recommended hardware-ready setup
#   Normalizer : L2 then ISP (unit sphere projection)
#   Reducer    : SparseRandomProjection (fast, training-free)
#   Encoder    : AngularEncoding with re-uploading
#   Ansatz     : cepheus_native block (no compiler decomposition on QPU)
# =============================================================================

def example_hardware_ready():
    print("=" * 60)
    print("Example 1: hardware-ready Cepheus config")
    print("=" * 60)

    X, y = load_features("Covid", "dinov3_vits16", split="train")

    exp = Experiment(
        data       = (X, y),
        normalizer = Compose([L2(), ISP()]),
        reducer    = SparseRandomProjection(),
        encoder    = AngularEncoding(reupload=True),
        ansatz     = StronglyEntangling(block="cepheus_native", layers=3),
        n_qubits   = 8,
        trainer    = AdamWTrainer(lr=0.01, epochs=50, verbose=True),
    )

    result = exp.run()

    print("\n── Result summary ──────────────────────────────────────")
    for k, v in result.items():
        if k in {"trained_params", "losses", "config"}:
            continue
        print(f"  {k:<25s}: {v:.4f}" if isinstance(v, float) else f"  {k:<25s}: {v}")

    # Export hardware payload
    #exp.export_cepheus("out/cepheus_example1/")

    # Persist to CSV (appends if file already exists)
    exp.append_to_csv("out/results.csv")
    #print("\nAppended to out/results.csv")


# =============================================================================
# Example 2 — Explicit train/test split
# =============================================================================

def example_explicit_splits():
    print("\n" + "=" * 60)
    print("Example 2: explicit train/test split")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_train_test("Lung", "dinov3_vitb16")

    exp = Experiment(
        data       = (X_train, y_train, X_test, y_test),
        normalizer = L2(),
        reducer    = PCA(),
        encoder    = AngularEncoding(reupload=False),
        ansatz     = StronglyEntangling(block="rot", layers=2),
        n_qubits   = 4,
        trainer    = AdamWTrainer(lr=0.005, epochs=30),
    )

    result = exp.run()
    print(f"\n  q_acc={result['q_acc']:.4f}  lin_acc={result['lin_acc']:.4f}  "
          f"gain={result['quantum_gain']:+.4f}")


# =============================================================================
# Example 3 — Mottonen amplitude encoding (simulation only)
# =============================================================================

def example_mottonen():
    print("\n" + "=" * 60)
    print("Example 3: Mottonen amplitude encoding (simulation only)")
    print("=" * 60)

    X, y = load_features("Skin", "resnet50")

    exp = Experiment(
        data       = (X, y),
        normalizer = ISP(),
        reducer    = SparseRandomProjection(),
        encoder    = MottonenEncoding(),          # requires 2**n_qubits features
        ansatz     = StronglyEntangling(block="ry_rz", layers=3),
        n_qubits   = 3,                           # keeps 2^3=8 features manageable
        trainer    = AdamWTrainer(lr=0.02, epochs=40),
    )

    result = exp.run()
    print(f"\n  q_acc={result['q_acc']:.4f}  lin_acc={result['lin_acc']:.4f}")


# =============================================================================
# Example 4 — Component introspection
# =============================================================================

def example_introspect():
    print("\n" + "=" * 60)
    print("Example 4: component introspection")
    print("=" * 60)

    from qmedx.normalize import Compose, L2, ISP
    from qmedx.reduce    import SparseRandomProjection
    from qmedx.encode    import AngularEncoding
    from qmedx.ansatz    import StronglyEntangling

    norm   = Compose([L2(), ISP()])
    enc    = AngularEncoding(reupload=True)
    ans    = StronglyEntangling(block="cepheus_native", layers=3)
    n_qb   = 8

    print(f"  normalizer    : {norm.about()}")
    print(f"  output_dim(d) : {norm.output_dim(n_qb - 1)} for in_dim={n_qb - 1}")
    print(f"  encoder dim   : {enc.required_input_dim(n_qb)}")
    print(f"  param shape   : {ans.param_shape(n_qb)}")
    print(f"  total params  : {ans.n_params(n_qb)}")


# =============================================================================

if __name__ == "__main__":
    example_hardware_ready()
    # Uncomment to run additional examples:
    # example_explicit_splits()
    # example_mottonen()
    # example_introspect()
