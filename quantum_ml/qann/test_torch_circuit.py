"""torch_circuit must equal PennyLane (values and gradients) on CPU and GPU; float32 is held to 1e-4."""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from pennylane import numpy as pnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from torch_circuit import expvals  # noqa: E402

assert torch.cuda.is_available(), "no GPU visible to PyTorch"
rng = np.random.default_rng(0)
for d in (2, 4, 6, 8, 10):
    x, W, c = rng.uniform(-3, 3, (5, d)), rng.uniform(0, 6, (3, d, 3)), rng.normal(size=(5, d))

    @qml.qnode(qml.device("default.qubit", wires=d), interface="autograd", diff_method="backprop")
    def circ(x, W):
        for l in range(len(W)):
            qml.AngleEmbedding(x, wires=range(d), rotation="Y")
            qml.StronglyEntanglingLayers(W[l:l + 1], wires=range(d))
        return [qml.expval(qml.PauliZ(i)) for i in range(d)]
    ref = [np.asarray(qml.math.stack(circ(x, W), axis=1))]
    ref += qml.grad(lambda x, W: pnp.sum(c * pnp.stack(circ(x, W), axis=1)), argnums=[0, 1])(
        pnp.array(x, requires_grad=True), pnp.array(W, requires_grad=True))
    for dev, dt, tol in (("cpu", torch.float64, 1e-10), ("cuda", torch.float64, 1e-10),
                         ("cuda", torch.float32, 1e-4)):
        xt, Wt = (torch.tensor(a, device=dev, dtype=dt, requires_grad=True) for a in (x, W))
        z = expvals(xt, Wt)
        (z * torch.tensor(c, device=dev, dtype=dt)).sum().backward()
        err = max(np.abs(t.detach().cpu().numpy() - r).max() for t, r in zip((z, xt.grad, Wt.grad), ref))
        print(f"d={d} {dev} {dt}: max abs error {err:.1e}")
        assert err < tol
print("PASS")
