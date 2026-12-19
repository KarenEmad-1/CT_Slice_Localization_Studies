"""What every model receives, and how its result is reported.

Libraries:
  dataclasses   a small, typed container for the arrays a model needs
  time          wall-clock fit and predict times (reported next to the errors)
  ct_study      Study 1's regression_metrics (RMSE, MAE, R2), so the metrics are computed the same way
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from data import cs


@dataclass
class FitData:
    """One training/evaluation problem (one fold, input type and number of qubits).

    A_all, y_all, g_all   angles, targets and patient ids of ALL fitting rows (used only by hgb_full)
    sub                   row indices of the training subsample (20 slices per patient)
    A_eval, y_eval        ALL rows of the held-out patients (validation fold or test set)
    S                     settings (settings.py); cfg: Study 1 config (for HGB)
    """
    A_all: np.ndarray
    y_all: np.ndarray
    g_all: np.ndarray
    sub: np.ndarray
    A_eval: np.ndarray
    y_eval: np.ndarray
    S: dict
    cfg: object

    # the training subsample, shared by every model except hgb_full
    @property
    def A(self):
        return self.A_all[self.sub]

    @property
    def y(self):
        return self.y_all[self.sub]

    @property
    def g(self):
        return self.g_all[self.sub]


class Timer:
    """`with Timer() as t: ...` then t.s = elapsed seconds."""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0


def result(y_true, y_pred, fit_time, pred_time, best_params, **extra):
    """The standard result row: Study 1 metrics + times + chosen hyperparameters + model-specific extras."""
    import json
    return {**cs.regression_metrics(y_true, y_pred), "fit_time": fit_time, "pred_time": pred_time,
            "best_params": json.dumps(best_params), **extra}
