"""PyTorch port of fast_circuit.py: same circuit and adjoint gradients, on the CPU or an NVIDIA GPU.

expvals(x, W) and backward(x, W, c) take and return tensors on the device of x. Precision follows x:
float32 -> complex64, float64 -> complex128. test_torch_circuit.py checks it against PennyLane.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

import fast_circuit


@lru_cache
def tables(d, device, dtype):
    src, inv, signs = fast_circuit.tables(d)
    return (torch.as_tensor(src, device=device), torch.as_tensor(inv, device=device),
            torch.as_tensor(signs, device=device, dtype=dtype))


def ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def gates(x, W):
    """Encoding matrices, Rot matrices, their 3 derivatives, and the fused gates, all built in one go."""
    ct = torch.complex64 if x.dtype == torch.float32 else torch.complex128
    enc, denc = ry(x).to(ct), (ry(x + np.pi) / 2).to(ct)                 # rows x d x 2 x 2
    half = torch.tensor([-.5j, .5j], device=x.device, dtype=ct)
    L, R = torch.exp(half * W[..., 2:3]), torch.exp(half * W[..., 0:1])  # diagonals of RZ(om), RZ(phi)
    sandwich = lambda m: L[..., :, None] * m.to(ct) * R[..., None, :]  # noqa: E731
    rots = sandwich(ry(W[..., 1]))                                       # layers x d x 2 x 2
    drots = torch.stack([rots * half, sandwich(ry(W[..., 1] + np.pi) / 2), half[:, None] * rots], 2)
    return enc, denc, rots, drots, torch.einsum("lqij,bqjk->lbqik", rots, enc)


def apply(U, psi, q):
    """Batched 2 x 2 gates U (rows x 2 x 2) on qubit q of psi (rows x 2^d)."""
    p = psi.reshape(len(psi), 2 ** q, 2, -1)
    a, b = p[:, :, 0], p[:, :, 1]
    u = U[:, :, :, None, None]
    return torch.stack([u[:, 0, 0] * a + u[:, 0, 1] * b, u[:, 1, 0] * a + u[:, 1, 1] * b], 2).reshape(psi.shape)


def run(x, g):
    d = x.shape[1]
    src, _, signs = tables(d, x.device, x.dtype)
    psi = torch.zeros((len(x), 2 ** d), dtype=g[0].dtype, device=x.device)
    psi[:, 0] = 1
    for U in g[4]:
        for q in range(d):
            psi = apply(U[:, q], psi, q)
        psi = psi[:, src]
    return (psi.real ** 2 + psi.imag ** 2) @ signs, psi


def adjoint(x, psi, g, c):
    """Gradients of sum(c * <Z>) with respect to x and W, starting from the final state psi."""
    d = x.shape[1]
    _, inv, signs = tables(d, x.device, x.dtype)
    enc, denc, rots, drots, U = g
    lam = (c @ signs.T) * psi
    Gs = torch.empty((len(U), d, len(x), 2, 2), dtype=psi.dtype, device=x.device)
    for l in reversed(range(len(U))):
        psi, lam = psi[:, inv], lam[:, inv]
        for q in reversed(range(d)):
            Ud = U[l][:, q].mH
            psi = apply(Ud, psi, q)
            a = lam.reshape(len(x), 2 ** q, 2, -1).transpose(1, 2).reshape(len(x), 2, -1)
            b = psi.reshape(len(x), 2 ** q, 2, -1).transpose(1, 2).reshape(len(x), 2, -1)
            Gs[l, q] = a.conj() @ b.transpose(1, 2)
            lam = apply(Ud, lam, q)
    gx = 2 * torch.einsum("lqij,bqjk,lqbik->bq", rots, denc, Gs).real
    gW = 2 * torch.einsum("lqpij,bqjk,lqbik->lqp", drots, enc, Gs).real
    return gx, gW


class _Expvals(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W):
        g = gates(x, W)
        z, psi = run(x, g)
        ctx.save_for_backward(x, psi, *g)
        return z

    @staticmethod
    def backward(ctx, c):
        x, psi, *g = ctx.saved_tensors
        return adjoint(x, psi, g, c)


expvals = _Expvals.apply
