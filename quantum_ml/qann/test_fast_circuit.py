"""fast_circuit must equal PennyLane: <Z> values and the gradients with respect to inputs and weights."""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
from autograd import grad
from pennylane import numpy as pnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_circuit import expvals  # noqa: E402

rng = np.random.default_rng(0)
for d in (2, 4, 6, 8):
    x, W, c = rng.uniform(-3, 3, (5, d)), rng.uniform(0, 6, (3, d, 3)), rng.normal(size=(5, d))

    @qml.qnode(qml.device("default.qubit", wires=d), interface="autograd", diff_method="backprop")
    def circ(x, W):
        for l in range(len(W)):
            qml.AngleEmbedding(x, wires=range(d), rotation="Y")
            qml.StronglyEntanglingLayers(W[l:l + 1], wires=range(d))
        return [qml.expval(qml.PauliZ(i)) for i in range(d)]
    ref = np.asarray(qml.math.stack(circ(x, W), axis=1))
    gref = qml.grad(lambda x, W: pnp.sum(c * pnp.stack(circ(x, W), axis=1)), argnums=[0, 1])(
        pnp.array(x, requires_grad=True), pnp.array(W, requires_grad=True))
    f = lambda x, W: (c * expvals(x, W)).sum()  # noqa: E731
    errs = [np.abs(expvals(x, W) - ref).max(), np.abs(grad(f, 0)(x, W) - gref[0]).max(),
            np.abs(grad(f, 1)(x, W) - gref[1]).max()]
    print(f"d={d} max abs error: value {errs[0]:.1e}, dx {errs[1]:.1e}, dW {errs[2]:.1e}")
    assert max(errs) < 1e-10
print("PASS")
