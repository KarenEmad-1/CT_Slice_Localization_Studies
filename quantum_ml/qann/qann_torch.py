"""GPU version of qann_models.fit_predict for the two quantum networks (qnn, hybrid).

Same initial weights, mini-batches, loss and Adam formula as the CPU version (both draw from the same seeded numpy
generator), so any difference comes from rounding. Single precision by default.
"""
from __future__ import annotations

import numpy as np
import torch

from qann_models import HP, init
from torch_circuit import expvals


def forward(kind, p, x):
    if kind == "qnn":
        s, W, V, b = p
        h = expvals(x * s, W)
    else:
        M, c, W, V, b = p
        z = torch.tanh((x - np.pi / 2) @ M + c)
        h = expvals(np.pi / 2 * (z + 1), W)
    return (h @ V)[:, 0] + b[0]


def fit_predict(kind, A, y, A_eval, seed, epochs=None, device="cuda", dtype=torch.float32):
    d, rng = A.shape[1], np.random.default_rng(seed)
    mu, sd = y.mean(), y.std()
    to = lambda a: torch.tensor(np.asarray(a), device=device, dtype=dtype)  # noqa: E731
    p = [to(a).requires_grad_() for a in init(kind, d, rng)]
    X, t, Xe = to(A), to((y - mu) / sd), to(A_eval)
    m, v = [torch.zeros_like(a) for a in p], [torch.zeros_like(a) for a in p]
    step, losses = 0, []
    for _ in range(epochs or HP["epochs"]):
        perm, tot = torch.as_tensor(rng.permutation(len(A)), device=device), torch.zeros((), device=device)
        for i in range(0, len(perm), HP["batch"]):
            j = perm[i:i + HP["batch"]]
            c = ((forward(kind, p, X[j]) - t[j]) ** 2).mean()
            gr = torch.autograd.grad(c, p)
            step += 1
            lr = HP["lr"] * np.sqrt(1 - 0.99 ** step) / (1 - 0.9 ** step)
            with torch.no_grad():
                for a, mi, vi, gi in zip(p, m, v, gr):
                    mi.mul_(0.9).add_(gi, alpha=0.1)
                    vi.mul_(0.99).addcmul_(gi, gi, value=0.01)
                    a.sub_(lr * mi / (vi.sqrt() + 1e-8))
            tot += c.detach() * len(j)
        losses.append(tot / len(perm))
    with torch.no_grad():
        out = torch.cat([forward(kind, p, Xe[i:i + 2048]) for i in range(0, len(Xe), 2048)])
    return (out.double().cpu().numpy() * sd + mu, torch.stack(losses).tolist(), sum(a.numel() for a in p))
