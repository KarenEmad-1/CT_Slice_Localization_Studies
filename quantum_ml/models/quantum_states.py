"""Statevector simulation and the fidelity kernel, shared by the two quantum kernels.

A quantum kernel compares two inputs by preparing a quantum state for each and measuring their overlap:
    k(x, x') = |<psi(x)|psi(x')>|^2       (the 'fidelity', between 0 and 1; k(x, x) = 1)

Simulation shortcut: we compute each statevector |psi(x)> once (2^d complex numbers) and get the whole Gram
matrix as |S_A^* S_B^T|^2. Real hardware cannot read out a statevector: it would need one circuit per PAIR of
rows (n^2 circuits) and a finite number of measurement shots per circuit, so every kernel value would carry
sampling noise. This study is noise-free simulation only.

Libraries:
  pennylane   builds and simulates the circuits. 'default.qubit' is PennyLane's exact, noise-free statevector
              simulator; qml.state() returns the full statevector. Parameter broadcasting (passing a batch of
              inputs at once) simulates many rows in one call.
  numpy       the Gram matrix from the statevectors
"""
from __future__ import annotations

import numpy as np
import pennylane as qml

CHUNK = 4096
_CACHE = {}                    # one circuit per (embedding function, qubits); keyed on the function itself,
                               # not its name: both embedding modules call their function `embed`


def state_circuit(embed, d):
    """A QNode that returns the statevector after `embed(x, wires)`; x can be a batch (rows x d)."""
    key = (embed, d)
    if key not in _CACHE:
        dev = qml.device("default.qubit", wires=d)

        @qml.qnode(dev, interface="numpy")
        def circ(x):
            embed(x, range(d))
            return qml.state()
        _CACHE[key] = circ
    return _CACHE[key]


def states(embed, A, gamma):
    """Statevectors |psi(gamma * x)> for every row of A. gamma is the kernel bandwidth: it scales the angles,
    so small gamma -> states close together -> kernel values near 1 (smooth), large gamma -> near 0 (rough)."""
    d = A.shape[1]
    circ = state_circuit(embed, d)
    return np.vstack([np.asarray(circ(gamma * A[i:i + CHUNK])).reshape(-1, 2 ** d)
                      for i in range(0, len(A), CHUNK)])


def fidelity_gram(SA, SB):
    """k(x, x') = |<psi(x)|psi(x')>|^2 for all pairs of rows."""
    return np.abs(SA.conj() @ SB.T) ** 2
