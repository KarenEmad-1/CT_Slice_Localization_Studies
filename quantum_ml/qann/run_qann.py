"""Cross-validate the QANN models with Study 3's exact protocol (same folds, inputs, angles and subsample).

Development patients only: the 20 test patients are never scored here. Three initialisation seeds per fit.
  python quantum_ml/qann/run_qann.py [--fast] [--workers N]
Writes cv_results.csv, cv_summary.csv, loss_curves.csv and run_config.json to qann/results/ (or results_fast/).
"""
from __future__ import annotations

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"                          # one thread per worker process

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from qann_models import HP, KINDS, fit_predict  # noqa: E402


def job(kind, seed, tag, A, y, Av, yv, epochs):
    from data import cs
    t0 = time.perf_counter()
    pred, losses, n = fit_predict(kind, A, y, Av, seed, epochs)
    return ({**tag, "model": kind, "seed": seed, "n_train": len(A), "n_eval": len(Av), "n_params": n,
             **cs.regression_metrics(yv, pred), "time_s": time.perf_counter() - t0}, losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from data import AngleMap, build_inputs, cs, load_split, subsample
    from settings import SEED, full_settings
    S = full_settings()
    seeds, folds, qubits, epochs = [42, 43, 44], S["folds"], S["qubits"], HP["epochs"]
    if a.fast:
        seeds, folds, qubits, epochs = [42], [0], [4, 8], 2
    out = HERE / ("results_fast" if a.fast else "results")
    out.mkdir(exist_ok=True)
    dev, _test, _ = load_split()
    del _test
    X, y, g = cs.to_arrays(dev)
    split = cs.grouped_folds(g, 5, SEED)
    jobs = []
    for f in folds:
        tr, va = split[f]
        sub = subsample(g[tr], S["n_per_patient"])
        for kind in S["inputs"]:
            Ftr, (Fva,), _ = build_inputs(X[tr], y[tr], [X[va]], kind, max(S["qubits"]))
            amap = AngleMap(S["angle_percentiles"]).fit(Ftr)
            A, Av = amap.transform(Ftr)[sub], amap.transform(Fva)
            for d in qubits:
                tag = {"fold": f, "input": kind, "qubits": d}
                jobs += [(m, s, tag, A[:, :d], y[tr][sub], Av[:, :d], y[va], epochs)
                         for m in KINDS for s in seeds]
    jobs.sort(key=lambda j: (j[0] == "twin", -j[2]["qubits"]))      # slowest first
    cs.log(f"{len(jobs)} fits")
    rows, curves, t0 = [], [], time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(job, *j) for j in jobs]):
            r, losses = fu.result()
            rows.append(r)
            key = {k: r[k] for k in ("fold", "input", "qubits", "model", "seed")}
            curves += [{**key, "epoch": e + 1, "train_mse": v} for e, v in enumerate(losses)]
            cs.log(f"{len(rows)}/{len(jobs)} {key} rmse={r['rmse']:.3f} t={r['time_s']:.0f}s")
            pd.DataFrame(rows).to_csv(out / "cv_results.csv", index=False)
    keys = ["input", "qubits", "model", "fold", "seed"]
    df = pd.DataFrame(rows).sort_values(keys)
    df.to_csv(out / "cv_results.csv", index=False)
    pd.DataFrame(curves).sort_values(keys + ["epoch"]).to_csv(out / "loss_curves.csv", index=False)
    # average the seeds inside each fold first, so the SD is the fold-to-fold spread as in Study 3
    pf = df.groupby(keys[:4])[["rmse", "mae", "r2", "n_params", "time_s"]].mean().reset_index()
    sm = pf.groupby(keys[:3]).agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), mae_mean=("mae", "mean"),
                                  r2_mean=("r2", "mean"), n_params=("n_params", "mean"),
                                  time_s=("time_s", "mean")).reset_index()
    sm["seed_sd"] = df.groupby(keys[:4])["rmse"].std().groupby(level=[0, 1, 2]).mean().values
    sm.to_csv(out / "cv_summary.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {**HP, "epochs": epochs, "seeds": seeds, "folds": folds, "qubits": qubits, "tuned": False,
         "test_set_used": False, "wall_time_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(sm.round(3).to_string())


if __name__ == "__main__":
    main()
