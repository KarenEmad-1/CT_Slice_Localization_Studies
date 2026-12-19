"""q_iqp: quantum kernel with an entangling IQP embedding.

Circuit (PennyLane IQPEmbedding, n_repeats=2): Hadamards, then Z-rotations by gamma * x_j on each qubit and
ZZ-rotations by (gamma * x_i) * (gamma * x_j) on every pair of qubits, the whole block repeated twice. The ZZ
terms entangle the qubits and mix the inputs in pairs. Kernels of this type are believed to be hard to compute
classically for large circuits, which is why it is the quantum kernel of interest here.
"""
from __future__ import annotations

import sys

import pennylane as qml

from . import gp
from .quantum_states import fidelity_gram, states

NAME = "q_iqp"


def embed(x, wires):
    qml.IQPEmbedding(x, wires=wires, n_repeats=2)


def features(A, gamma):
    return states(embed, A, gamma)


def gram(FA, FB, gamma=None):
    return fidelity_gram(FA, FB)


def run(data):
    # this module itself is the kernel (it provides features() and gram()); gp.run does the rest
    return gp.run(sys.modules[__name__], data, data.S["gamma_q"])
