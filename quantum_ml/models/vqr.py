"""vqr: variational quantum regressor (a trainable quantum circuit used like a small neural network).

Circuit, repeated for `layers` = 3 layers ('data re-uploading': the inputs are encoded again in every layer):
    AngleEmbedding RY(x_j) on each qubit  ->  StronglyEntanglingLayers (3 trainable rotation angles per qubit,
                                              then a ring of CNOT gates that entangles the qubits)
Readout: the expectation <Z> of qubit 0 (a number in [-1, 1]), then prediction = scale * <Z> + bias, with
trainable scale and bias. The target is scaled to [-1, 1] on the training rows, and scaled back afterwards.
Training: Adam, learning rate 0.05, 30 epochs, mini-batches of 64, mean squared error. These hyperparameters are
FIXED (not tuned), unlike the kernel models.

Libraries:
  pennylane          circuits, the 'default.qubit' simulator, AdamOptimizer, and qml.grad (diagnostics)
  pennylane.numpy    PennyLane's wrapper around numpy (autograd): arrays marked requires_grad=True are trained.
                     diff_method='backprop' differentiates through the simulator, and parameter broadcasting
                     runs a whole mini-batch through the circuit in one call.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from settings import SEED

from .common import Timer, result

NAME = "vqr"
CHUNK = 4096


def circuit(d, layers):
    """The VQR circuit as a QNode: circ(x, W) -> <Z_0>, with x (rows x d) and W (layers x d x 3)."""
    dev = qml.device("default.qubit", wires=d)                  # exact simulator with d qubits

    # QNode = a quantum circuit that can be called like a Python function; 'backprop' lets autograd
    # differentiate the simulated output with respect to W
    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circ(x, W):
        for l in range(layers):
            qml.AngleEmbedding(x, wires=range(d), rotation="Y")         # load the inputs (again) as RY angles
            qml.StronglyEntanglingLayers(W[l:l + 1], wires=range(d))     # trainable rotations + CNOT ring
        return qml.expval(qml.PauliZ(0))                                 # average Z measurement on qubit 0
    return circ


def n_params(d, layers):
    """Trainable parameters: 3 rotation angles per qubit per layer, plus scale and bias."""
    return layers * d * 3 + 2


def run(data):
    S, A, y = data.S, data.A, data.y                           # training subsample: angles and slice positions
    d, L = A.shape[1], S["vqr_layers"]                          # d qubits (= inputs), L layers
    circ = circuit(d, L)
    # <Z> lies in [-1, 1], so the target is rescaled to the same range for training
    ymin, ymax = y.min(), y.max()
    t = 2 * (y - ymin) / (ymax - ymin) - 1                       # target scaled to [-1, 1]
    rng = np.random.default_rng(SEED)                           # seeded: same start and batches every run
    # trainable parameters (requires_grad=True): circuit angles W, output scale sc and bias b
    W = pnp.array(rng.uniform(0, 2 * np.pi, (L, d, 3)), requires_grad=True)    # random initial angles
    sc, b = pnp.array(1.0, requires_grad=True), pnp.array(0.0, requires_grad=True)
    opt = qml.AdamOptimizer(S["vqr_lr"])
    losses = []                                                 # one value per epoch, saved as the loss curve
    with Timer() as tf:
        for _epoch in range(S["vqr_epochs"]):
            perm, ep = rng.permutation(len(A)), []              # new random order of the rows each epoch
            for i in range(0, len(perm), S["vqr_batch"]):
                j = perm[i:i + S["vqr_batch"]]                  # row indices of this mini-batch
                # inputs and targets are data, not parameters: requires_grad=False
                xb, tb = pnp.array(A[j], requires_grad=False), pnp.array(t[j], requires_grad=False)

                def cost(W_, sc_, b_):
                    # mean squared error of (scale * <Z> + bias) on the batch; the whole batch goes through the
                    # circuit in one call (parameter broadcasting)
                    return pnp.mean((sc_ * circ(xb, W_) + b_ - tb) ** 2)
                # one Adam step on all three parameters; also returns the cost before the step
                (W, sc, b), c = opt.step_and_cost(cost, W, sc, b)
                ep.append(float(c) * len(j))                    # weight by batch size (last batch is smaller)
            losses.append(sum(ep) / len(perm))                    # mean training MSE of the epoch (scaled target)
    with Timer() as tp:
        Wn = np.asarray(W)                                      # plain numpy: no gradients needed to predict
        out = [float(sc) * np.asarray(circ(data.A_eval[i:i + CHUNK], Wn)) + float(b)
               for i in range(0, len(data.A_eval), CHUNK)]      # evaluation rows in blocks of CHUNK
        pred = (np.concatenate(out) + 1) / 2 * (ymax - ymin) + ymin   # back to slice-position units
    return result(data.y_eval, pred, tf.s, tp.s,
                  {"layers": L, "lr": S["vqr_lr"], "epochs": S["vqr_epochs"], "batch": S["vqr_batch"],
                   "tuned": False},
                  n_params=n_params(d, L), loss_curve=losses)
