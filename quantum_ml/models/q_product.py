"""q_product: quantum kernel with a product (non-entangling) embedding.

Circuit: each input x_j is encoded on its own qubit by a Y-rotation RY(gamma * x_j) (PennyLane AngleEmbedding).
There are no entangling gates, so the state is a product of single-qubit states and the kernel factorises:
    k(x, x') = prod_j cos^2(gamma * (x_j - x'_j) / 2)
This closed form is what the 'check' stage tests the simulation against. It also means q_product is a
classically easy kernel: it is the baseline quantum kernel, not a candidate for quantum advantage.
"""
from __future__ import annotations

import sys

import pennylane as qml

from . import gp
from .quantum_states import fidelity_gram, states

NAME = "q_product"


def embed(x, wires):
    qml.AngleEmbedding(x, wires=wires, rotation="Y")


def features(A, gamma):
    return states(embed, A, gamma)


def gram(FA, FB, gamma=None):
    return fidelity_gram(FA, FB)


def run(data):
    # this module itself is the kernel (it provides features() and gram()); gp.run does the rest
    return gp.run(sys.modules[__name__], data, data.S["gamma_q"])
