"""Quantum artificial neural networks (QANN) and their classical twin, all trained by the same loop.

  qnn      QUANTUM network. Trainable input scaling -> 3 data re-uploading layers (RY encoding +
           StronglyEntanglingLayers) -> <Z> of EVERY qubit -> linear output.
  hybrid   HYBRID network. Dense(d -> d) -> tanh -> the same quantum layer -> linear output.
  twin     CLASSICAL control for `hybrid`. Same network, but the quantum layer is replaced by a tanh layer whose
           width is chosen so the total parameter count is about the same. If hybrid does not beat twin, the
           quantum layer is not what helps.

Differences from Study 3's vqr: all qubits are read out (vqr: one), the inputs are rescaled by trainable
weights, and the circuit starts near the identity (small angles) instead of at random angles, which avoids the
small gradients of random deep circuits. Hyperparameters are fixed in advance, not tuned.
"""
from __future__ import annotations

import autograd.numpy as pnp
import numpy as np
from autograd import value_and_grad

from fast_circuit import expvals

KINDS = ["qnn", "hybrid", "twin"]
HP = dict(layers=3, lr=0.02, epochs=60, batch=64, init_sd=0.1)


def init(kind, d, rng):
    """Trainable arrays. U[-a, a] with a = sqrt(6 / (in + out)) (Glorot) for the classical dense layers."""
    def dense(i, o):
        a = np.sqrt(6 / (i + o))
        return [rng.uniform(-a, a, (i, o)), np.zeros(o)]
    quantum = [rng.normal(0, HP["init_sd"], (HP["layers"], d, 3))]
    if kind == "qnn":
        p = [np.ones(d)] + quantum + dense(d, 1)
    elif kind == "hybrid":
        p = dense(d, d) + quantum + dense(d, 1)
    else:
        h = int(round(10 * d / (d + 2)))          # (d+1)h + (h+1) = 9d + (d+1), the hybrid's count
        p = dense(d, d) + dense(d, h) + dense(h, 1)
    return p


def forward(kind, p, x):
    """x: angles in [0, pi], rows x d. Returns the prediction on the standardised target scale."""
    if kind == "qnn":
        s, W, V, b = p
        h = expvals(x * s, W)
    else:
        M, c = p[0], p[1]
        z = pnp.tanh(pnp.dot(x - np.pi / 2, M) + c)        # centred inputs, hidden activations in (-1, 1)
        if kind == "hybrid":
            W, V, b = p[2:]
            h = expvals(np.pi / 2 * (z + 1), W)      # activations -> angles in (0, pi)
        else:
            M2, c2, V, b = p[2:]
            h = pnp.tanh(pnp.dot(z, M2) + c2)
    return pnp.dot(h, V)[:, 0] + b[0]


def fit_predict(kind, A, y, A_eval, seed, epochs=None):
    """Train with Adam on mean squared error; returns (predictions, loss per epoch, number of parameters)."""
    d, rng = A.shape[1], np.random.default_rng(seed)
    mu, sd = y.mean(), y.std()
    t = (y - mu) / sd
    p = init(kind, d, rng)
    cost = value_and_grad(lambda q, xb, tb: pnp.mean((forward(kind, q, xb) - tb) ** 2))
    m, v, step, losses = [0.0] * len(p), [0.0] * len(p), 0, []             # Adam (beta 0.9, 0.99, eps 1e-8)
    for _ in range(epochs or HP["epochs"]):
        perm, tot = rng.permutation(len(A)), 0.0
        for i in range(0, len(perm), HP["batch"]):
            j = perm[i:i + HP["batch"]]
            c, gr = cost(p, A[j], t[j])
            step += 1
            m = [0.9 * mi + 0.1 * gi for mi, gi in zip(m, gr)]
            v = [0.99 * vi + 0.01 * gi ** 2 for vi, gi in zip(v, gr)]
            lr = HP["lr"] * np.sqrt(1 - 0.99 ** step) / (1 - 0.9 ** step)
            p = [pi - lr * mi / (np.sqrt(vi) + 1e-8) for pi, mi, vi in zip(p, m, v)]
            tot += float(c) * len(j)
        losses.append(tot / len(perm))
    out = [forward(kind, p, A_eval[i:i + 512]) for i in range(0, len(A_eval), 512)]
    return np.concatenate(out) * sd + mu, losses, int(sum(np.size(a) for a in p))
