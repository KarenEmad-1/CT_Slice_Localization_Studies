"""mlp: classical neural network matched to the VQR's size.

One hidden layer with h units, where h is chosen so that the parameter count (d + 1) * h + h + 1 is about the
VQR's (3 * 3 * d + 2). Like the VQR it is not tuned, and it sees the same inputs and the same subsample.

Libraries:
  sklearn.neural_network.MLPRegressor     the network (Adam, ReLU, default settings)
  sklearn.compose.TransformedTargetRegressor + StandardScaler
                                          standardise the target for training and undo it for prediction
"""
from __future__ import annotations

from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from settings import SEED

from .common import Timer, result
from .vqr import n_params as vqr_n_params

NAME = "mlp"


def hidden_units(d, layers):
    return max(1, int(round((vqr_n_params(d, layers) - 1) / (d + 2))))


def run(data):
    d = data.A.shape[1]
    h = hidden_units(d, data.S["vqr_layers"])
    with Timer() as tf:
        m = TransformedTargetRegressor(MLPRegressor(hidden_layer_sizes=(h,), max_iter=data.S["mlp_max_iter"],
                                                    random_state=SEED),
                                       transformer=StandardScaler()).fit(data.A, data.y)
    with Timer() as tp:
        pred = m.predict(data.A_eval)
    return result(data.y_eval, pred, tf.s, tp.s, {"hidden": h, "tuned": False}, n_params=h * (d + 1) + h + 1)
