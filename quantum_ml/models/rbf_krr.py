"""rbf_krr: the matched classical kernel. Same GP / kernel ridge code, same subsample, same inputs and the same
tuning as the quantum kernels; only the kernel differs:
    k(x, x') = exp(-gamma * ||x - x'||^2)       (Gaussian / RBF kernel; k(x, x) = 1)
"""
from __future__ import annotations

import sys

import numpy as np

from . import gp

NAME = "rbf_krr"


def features(A, gamma=None):
    return A                                          # nothing to precompute: the kernel uses the inputs directly


def gram(FA, FB, gamma):
    d2 = (FA ** 2).sum(1)[:, None] + (FB ** 2).sum(1)[None, :] - 2 * FA @ FB.T   # squared distances
    return np.exp(-gamma * np.maximum(d2, 0.0))


def run(data):
    # this module itself is the kernel (it provides features() and gram()); gp.run does the rest
    return gp.run(sys.modules[__name__], data, data.S["gamma_rbf"])
