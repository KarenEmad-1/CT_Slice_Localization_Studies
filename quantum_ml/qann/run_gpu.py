"""Larger circuits on the GPU (PCA inputs, cross-validation only; the test patients are never scored).

  python quantum_ml/qann/run_gpu.py --qubits 10 --compare   # fold 0, seed 42: same fits on CPU and GPU, one at a time
  python quantum_ml/qann/run_gpu.py --qubits 10             # 5 folds x 3 seeds of qnn, hybrid, twin, plus rbf_krr
--epochs 2 gives a quick check that writes nothing. Output: qann/results/gpu_compare_d10.csv, gpu_cv_d10.csv.
"""
from __future__ import annotations

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]


def job(kind, backend, seed, fold, A, y, Av, yv, epochs):
    from data import cs
    if backend == "gpu":
        from qann_torch import fit_predict
        import torch
        torch.zeros(1, device="cuda")                        # start the GPU before the clock
    else:
        from qann_models import fit_predict
    t0 = time.perf_counter()
    pred, losses, n = fit_predict(kind, A, y, Av, seed, epochs)
    return {"model": kind, "backend": backend, "seed": seed, "fold": fold, "qubits": A.shape[1], "n_params": n,
            **cs.regression_metrics(yv, pred), "final_train_mse": losses[-1], "time_s": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=10)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3, help="fits sharing the GPU at the same time")
    a = ap.parse_args()
    from data import AngleMap, build_inputs, cs, load_split, subsample
    from models import rbf_krr
    from models.common import FitData
    from settings import SEED, full_settings
    S, d = full_settings(), a.qubits
    dev, _test, cfg = load_split()
    del _test
    X, y, g = cs.to_arrays(dev)
    jobs, rows = [], []
    for f, (tr, va) in enumerate(cs.grouped_folds(g, 5, SEED)):
        if a.compare and f:
            break
        sub = subsample(g[tr], S["n_per_patient"])
        Ftr, (Fva,), _ = build_inputs(X[tr], y[tr], [X[va]], "pca", d)
        amap = AngleMap(S["angle_percentiles"]).fit(Ftr)
        Atr, Av = amap.transform(Ftr), amap.transform(Fva)
        args = (f, Atr[sub], y[tr][sub], Av, y[va], a.epochs)
        if a.compare:
            jobs += [(k, b, SEED, *args) for k in ("qnn", "hybrid") for b in ("gpu", "cpu")]
        else:
            jobs += [(k, "cpu" if k == "twin" else "gpu", s, *args)
                     for s in (42, 43, 44) for k in ("qnn", "hybrid", "twin")]
            r = rbf_krr.run(FitData(Atr, y[tr], g[tr], sub, Av, y[va], S, cfg))
            rows.append({"model": "rbf_krr", "backend": "cpu", "seed": SEED, "fold": f, "qubits": d,
                         **{k: r[k] for k in ("rmse", "mae", "r2")}, "time_s": r["fit_time"] + r["pred_time"]})
    out = HERE / "results" / f"gpu_{'compare' if a.compare else 'cv'}_d{d}.csv"
    t0 = time.perf_counter()

    def add(r):
        rows.append(r)
        cs.log(f"{r['model']} {r['backend']} fold {r['fold']} seed {r['seed']}: rmse={r['rmse']:.4f} "
               f"mse={r['final_train_mse']:.5f} t={r['time_s']:.1f}s")
        if not a.epochs:
            pd.DataFrame(rows).to_csv(out, index=False)
    if a.compare:
        for j in jobs:                                       # one at a time, so the times are clean
            add(job(*j))
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            for fu in as_completed([ex.submit(job, *j) for j in jobs]):
                add(fu.result())
        df = pd.DataFrame(rows)
        pf = df.groupby(["model", "fold"]).rmse.mean().unstack(0)
        print(pf.round(2).to_string())
        print(pf.agg(["mean", "std"]).round(2).to_string())
        print(df.groupby("model").time_s.mean().round(1).to_string())
    cs.log(f"wall time {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
