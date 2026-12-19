"""Gaussian-process / kernel ridge regression, shared by the three kernel models (q_product, q_iqp, rbf_krr).

The three models differ ONLY in their kernel. Each kernel module provides
    features(A, gamma)   what is computed once per row (statevectors, or the inputs themselves for RBF)
    gram(FA, FB, gamma)  the kernel matrix between two sets of rows
and this file does the rest: tuning, fitting and prediction with uncertainty.

GP set-up: prior variance s2 = var(y_train), noise variance alpha * s2, mean function = mean(y_train).
The GP posterior mean is then exactly the kernel ridge prediction with ridge penalty alpha. The predictive
standard deviation includes the noise term, so the 95% interval is an interval for a new observed y.

Libraries:
  numpy          matrix algebra
  scipy.linalg   Cholesky factorisation (cho_factor / cho_solve) and triangular solves: the stable way to
                 solve (K + alpha I) w = y and to get the posterior variance
  ct_study       grouped_folds for the inner patient-grouped CV, regression_metrics for the inner RMSE
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from data import cs
from settings import SEED

from .common import Timer, result

Z95 = 1.959964                     # two-sided 95% normal quantile
CHUNK = 4096                       # evaluation rows per block (keeps the test Gram matrix small in memory)


def predict_mean(Ktr, ytr, Kte, alpha):
    """Posterior mean = kernel ridge prediction (used inside the tuning loop)."""
    mu = ytr.mean()                                             # GP mean function: the training average
    # Cholesky factor of (K + alpha I): a fast, numerically stable way to solve with this matrix
    c = cho_factor(Ktr + alpha * np.eye(len(Ktr)), lower=True)
    # weights w = (K + alpha I)^-1 (y - mu); prediction = mu + k(x_new, x_train) @ w
    return mu + Kte @ cho_solve(c, ytr - mu)


def tune(kernel, A, y, g, gammas, alphas, n_inner):
    """Inner patient-grouped CV on the training subsample. Picks the (gamma, alpha) with the lowest mean RMSE.
    The Gram matrix is computed once per gamma and sliced for every inner fold and alpha."""
    # inner folds split the subsample by PATIENT, like the outer folds, so tuning never sees a validation
    # patient's slices during fitting
    inner = cs.grouped_folds(g, n_inner, SEED)
    scores = []                                                 # (mean inner RMSE, gamma, alpha) per grid point
    for gm in gammas:
        F = kernel.features(A, gm)                              # e.g. statevectors, computed once per gamma
        K = kernel.gram(F, F, gm)                               # kernel between all pairs of subsample rows
        for al in alphas:
            # for each inner fold: fit on its training rows (K[tr, tr]) and predict its validation rows
            # (K[va, tr]); np.ix_ picks the sub-matrix with those rows and columns
            r = [cs.regression_metrics(y[va], predict_mean(K[np.ix_(tr, tr)], y[tr], K[np.ix_(va, tr)], al))["rmse"]
                 for tr, va in inner]
            scores.append((float(np.mean(r)), gm, al))
    best = min(scores)                                          # lowest mean RMSE wins
    return best[1], best[2], best[0]                            # gamma, alpha, its inner-CV RMSE


def run(kernel, data, gammas):
    """Tune, fit on the subsample, predict every evaluation row with a 95% predictive interval.
    fit_time includes the tuning; pred_time includes computing the evaluation rows' kernel values."""
    A, y = data.A, data.y                                       # the training subsample (same for all models)
    with Timer() as tf:
        # 1. choose gamma and alpha by inner CV
        gm, al, inner_rmse = tune(kernel, A, y, data.g, gammas, data.S["alphas"], data.S["inner_folds"])
        # 2. refit on the whole subsample with the chosen values
        Ftr = kernel.features(A, gm)
        Ktr = kernel.gram(Ftr, Ftr, gm)
        mu, s2 = y.mean(), y.var()                              # GP prior: mean and variance of the training y
        c = cho_factor(Ktr + al * np.eye(len(Ktr)), lower=True)
        w = cho_solve(c, y - mu)                                # weights of the posterior mean
    with Timer() as tp:
        # 3. predict the evaluation rows in blocks of CHUNK rows (the full matrix would be ~10,000 x 1,540)
        means, sds = [], []
        for i in range(0, len(data.A_eval), CHUNK):
            # kernel between this block of evaluation rows and all training rows
            Kte = kernel.gram(kernel.features(data.A_eval[i:i + CHUNK], gm), Ftr, gm)
            means.append(mu + Kte @ w)                          # posterior mean (= kernel ridge prediction)
            V = solve_triangular(c[0], Kte.T, lower=True)
            # posterior variance of f: s2 * (k(x,x) - k*^T (K + alpha I)^-1 k*), with k(x,x) = 1 for all three
            # kernels; plus the noise variance alpha * s2
            sds.append(np.sqrt(s2 * np.maximum(1.0 - (V ** 2).sum(0), 0.0) + al * s2))
    mean, sd = np.concatenate(means), np.concatenate(sds)
    lo, hi = mean - Z95 * sd, mean + Z95 * sd                   # 95% predictive interval for each row
    ye = data.y_eval
    # coverage = share of evaluation rows whose true value lies inside its interval (ideal: 0.95)
    return result(ye, mean, tf.s, tp.s, {"gamma": gm, "alpha": al, "inner_cv_rmse": round(inner_rmse, 4)},
                  coverage95=float(np.mean((ye >= lo) & (ye <= hi))), width95=float(np.mean(hi - lo)))
