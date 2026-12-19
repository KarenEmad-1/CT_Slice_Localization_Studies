"""Exact numpy simulation of the QANN circuit with adjoint gradients (same maths as PennyLane, faster).

z = expvals(x, W) gives <Z_i> for every row and qubit. Each layer is RY(x_q) then Rot(W[l, q]) on every qubit,
fused into one 2 x 2 matrix per row, followed by the CNOT ring 0->1, 1->2, ..., d-1->0 (an index permutation).
test_fast_circuit.py checks values and gradients against PennyLane.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from autograd.extend import defvjp, primitive


@lru_cache
def tables(d):
    """CNOT-ring permutation, its inverse, and the Z sign of each basis state for each qubit (wire 0 = top bit)."""
    idx = np.arange(2 ** d)
    src = idx.copy()
    for q in range(d):
        c, t = d - 1 - q, d - 1 - (q + 1) % d
        src = src[idx ^ (((idx >> c) & 1) << t)]
    signs = 1.0 - 2.0 * ((idx[:, None] >> (d - 1 - np.arange(d))) & 1)
    return src, np.argsort(src), signs


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def rot(phi, th, om):
    """Rot = RZ(om) RY(th) RZ(phi) and its derivatives with respect to (phi, th, om)."""
    L = np.diag([np.exp(-.5j * om), np.exp(.5j * om)])
    R = np.diag([np.exp(-.5j * phi), np.exp(.5j * phi)])
    Zh = np.diag([-.5j, .5j])
    U = L @ ry(th) @ R
    return U, [U @ Zh, L @ (ry(th + np.pi) / 2) @ R, Zh @ U]


def apply(U, psi, q, d):
    """Batched 2 x 2 gates U (rows x 2 x 2) on qubit q of psi (rows x 2^d)."""
    p = psi.reshape(len(psi), 2 ** q, 2, -1)
    a, b = p[:, :, 0], p[:, :, 1]
    u = U[:, :, :, None, None]
    return np.stack([u[:, 0, 0] * a + u[:, 0, 1] * b, u[:, 1, 0] * a + u[:, 1, 1] * b], 2).reshape(psi.shape)


def gates(x, W):
    enc = ry(x)                                                       # rows x d x 2 x 2
    rots = [[rot(*w) for w in layer] for layer in W]
    return enc, rots, [[r[0] @ enc[:, q] for q, r in enumerate(layer)] for layer in rots]


def forward(x, W):
    d = x.shape[1]
    src, _, signs = tables(d)
    g = gates(x, W)
    psi = np.zeros((len(x), 2 ** d), complex)
    psi[:, 0] = 1
    for layer in g[2]:
        for q in range(d):
            psi = apply(layer[q], psi, q, d)
        psi = psi[:, src]
    return (np.abs(psi) ** 2) @ signs, psi, g


_last = {}


@primitive
def expvals(x, W):
    z, psi, g = forward(x, W)
    _last.update(ans=z, psi=psi, g=g)          # reused by the backward pass of this same call
    return z


def backward(x, W, c, ans=None):
    """Gradients of sum(c * <Z>) with respect to x and W by the adjoint method."""
    d = x.shape[1]
    _, inv, signs = tables(d)
    if ans is not None and _last.get("ans") is ans:
        psi, (enc, rots, U) = _last["psi"], _last["g"]
    else:
        _, psi, (enc, rots, U) = forward(x, W)
    lam = (c @ signs.T) * psi
    gx, gW = np.zeros(x.shape), np.zeros(W.shape)
    denc = ry(x + np.pi) / 2
    for l in reversed(range(len(W))):
        psi, lam = psi[:, inv], lam[:, inv]
        for q in reversed(range(d)):
            Ud = U[l][q].conj().swapaxes(1, 2)
            psi = apply(Ud, psi, q, d)                                 # state before the gate
            a = lam.reshape(len(x), 2 ** q, 2, -1).swapaxes(1, 2).reshape(len(x), 2, -1)
            b = psi.reshape(len(x), 2 ** q, 2, -1).swapaxes(1, 2).reshape(len(x), 2, -1)
            G = a.conj() @ b.swapaxes(1, 2)                            # <lam_i | psi_j> over the other qubits
            R, dR = rots[l][q]
            gx[:, q] += 2 * np.real(((R @ denc[:, q]) * G).sum((1, 2)))
            for k in range(3):
                gW[l, q, k] = 2 * np.real(((dR[k] @ enc[:, q]) * G).sum())
            lam = apply(Ud, lam, q, d)
    return gx, gW


_memo = {}


def _grads(ans, x, W, c):
    """Both vjps need the same backward pass: run it once per call."""
    key = (id(ans), id(c))
    if _memo.get("key") != key:
        _memo.update(key=key, hold=(ans, c), val=backward(x, W, c, ans))
    return _memo["val"]


defvjp(expvals, lambda ans, x, W: lambda c: _grads(ans, x, W, c)[0],
       lambda ans, x, W: lambda c: _grads(ans, x, W, c)[1])
