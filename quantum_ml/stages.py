"""The protocol of Study 3, one function per stage. The model code lives in models/; this file only decides
which rows each model is fitted on and evaluated on.

  check        split identical to Study 1 + closed-form unit test of the q_product kernel (stops on failure)
  cv           five patient-grouped folds x 2 input types x 3 qubit counts x 7 models (development patients only)
  final        each model's CV-best (input, qubits), refitted on the 77 development patients, scored ONCE on the
               20 test patients
  diagnostics  kernel concentration and VQR gradient variance (development patients only)

Libraries:
  json, pandas   writing the result files (CSV / JSON)
  numpy          arrays, random numbers
  pennylane      qml.grad for the gradient-variance diagnostic
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from data import ROOT, AngleMap, build_inputs, cs, load_split, subsample
from models import REGISTRY, q_product, quantum_states, vqr
from models.common import FitData
from settings import MODELS, QUANTUM_KERNELS, SEED


def run_models(data, tag, loss_rows):
    """Run all seven models on one problem; collect one result row per model (+ the VQR loss curve)."""
    rows = []
    for name in MODELS:
        res = REGISTRY[name].run(data)                  # every model: same `data`, same interface
        curve = res.pop("loss_curve", None)             # only the vqr returns a loss curve; saved separately
        if curve is not None:
            loss_rows += [{**tag, "epoch": e + 1, "train_mse_scaled": v} for e, v in enumerate(curve)]
        n_train = len(data.A_all) if name == "hgb_full" else len(data.sub)
        rows.append({**tag, "model": name, "n_train": n_train, "n_eval": len(data.A_eval), **res})
        cs.log(f"  {tag} {name}: rmse={res['rmse']:.3f} fit={res['fit_time']:.1f}s")
    return rows


# --------------------------------------------------------------------------- #
def stage_check(S, out):
    # 1. split check: the patient ids must be exactly those saved by Study 1 (only ids are compared here;
    #    no model is fitted or scored on the test patients)
    dev, test, _ = load_split()
    ref = json.loads((ROOT / "results" / "environment_and_split.json").read_text())
    dev_ids, test_ids = sorted(map(int, dev[cs.GROUP].unique())), sorted(map(int, test[cs.GROUP].unique()))
    split_ok = dev_ids == ref["dev_patients"] and test_ids == ref["test_patients"]
    (out / "split_check.json").write_text(json.dumps({
        "matches_results_environment_and_split_json": split_ok, "n_dev_patients": len(dev_ids),
        "n_test_patients": len(test_ids), "n_dev_rows": len(dev), "n_test_rows": len(test),
        "dev_patients": dev_ids, "test_patients": test_ids}, indent=2))
    # 2. unit test: simulated q_product Gram vs the closed form prod_j cos^2(gamma (x_j - x'_j) / 2).
    #    If the simulation, the embedding or the Gram formula were wrong, these would differ.
    rng = np.random.default_rng(SEED)
    rows = []
    for d in S["unit_test_qubits"]:
        A, B = rng.uniform(0, np.pi, (50, d)), rng.uniform(0, np.pi, (40, d))      # random angle inputs
        for gm in (0.05, 0.7, 2.0):                                                # small, medium, large bandwidth
            K = q_product.gram(q_product.features(A, gm), q_product.features(B, gm))   # simulated
            # closed form; A[:, None, :] - B[None, :, :] gives every pair's differences (50 x 40 x d)
            Kc = np.prod(np.cos(gm * (A[:, None, :] - B[None, :, :]) / 2) ** 2, axis=2)
            err = float(np.abs(K - Kc).max())
            rows.append({"qubits": d, "gamma": gm, "max_abs_error": err, "passed": err < S["unit_test_tol"]})
    pd.DataFrame(rows).to_csv(out / "unit_test_q_product.csv", index=False)
    cs.log(f"split check: {'OK' if split_ok else 'FAILED'}; unit test max error "
           f"{max(r['max_abs_error'] for r in rows):.2e}")
    if not split_ok:
        raise SystemExit("STOP: dev/test patients do not match results/environment_and_split.json")
    if not all(r["passed"] for r in rows):
        raise SystemExit("STOP: simulated q_product Gram does not match the closed form")


# --------------------------------------------------------------------------- #
def stage_cv(S, out):
    dev, _test, cfg = load_split()
    del _test                                                    # the test patients are not used here
    cfg.hgb_iter = S["hgb_iter"]
    X, y, g = cs.to_arrays(dev)                                  # features, slice position, patient id
    folds = cs.grouped_folds(g, 5, SEED)                         # the same five folds as Studies 1 and 2
    dmax = max(S["qubits"])                                      # build 8 input columns once; d=4/6 use the first d
    rows, loss_rows, info = [], [], []
    for f in S["folds"]:
        tr, va = folds[f]                                        # row indices: training / validation patients
        sub = subsample(g[tr], S["n_per_patient"])               # one subsample per fold, shared by all models
        for kind in S["inputs"]:                                 # 'pca' and 'cluster'
            # inputs fitted on the training rows only, then applied to the validation rows
            Ftr, (Fva,), meta = build_inputs(X[tr], y[tr], [X[va]], kind, dmax)
            amap = AngleMap(S["angle_percentiles"]).fit(Ftr)     # angle map also fitted on training rows only
            Atr, Ava = amap.transform(Ftr), amap.transform(Fva)
            info.append({"fold": f, "input": kind, "n_train_rows": len(tr), "n_subsample": len(sub),
                         "n_val_rows": len(va), "n_train_patients": len(np.unique(g[tr])),
                         "n_val_patients": len(np.unique(g[va])), **{k: json.dumps(v) for k, v in meta.items()}})
            for d in S["qubits"]:
                # the first d input columns = d qubits; validation uses ALL rows of the validation patients
                data = FitData(Atr[:, :d], y[tr], g[tr], sub, Ava[:, :d], y[va], S, cfg)
                rows += run_models(data, {"fold": f, "input": kind, "qubits": d}, loss_rows)
                pd.DataFrame(rows).to_csv(out / "cv_results.csv", index=False)       # checkpoint
        cs.log(f"fold {f} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "cv_results.csv", index=False)
    pd.DataFrame(loss_rows).to_csv(out / "vqr_loss_curves_cv.csv", index=False)
    pd.DataFrame(info).to_csv(out / "fold_info.csv", index=False)
    summarise(df).to_csv(out / "cv_summary.csv", index=False)


def summarise(df):
    """Mean and SD over folds for each (input, qubits, model)."""
    named = {"n_folds": ("fold", "count")}
    for c in ("rmse", "mae", "r2"):
        named[f"{c}_mean"], named[f"{c}_std"] = (c, "mean"), (c, "std")
    for c in ("fit_time", "pred_time", "n_train", "coverage95", "width95", "n_params"):
        if c in df:
            named[c] = (c, "mean")
    s = df.groupby(["input", "qubits", "model"]).agg(**named).reset_index()
    return s.sort_values(["input", "qubits", "rmse_mean"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
def stage_final(S, out):
    """In --fast mode the last CV fold's validation patients stand in for the test set, so the smoke test never
    reads the test patients."""
    summ_path = out / "cv_summary.csv"
    if not summ_path.exists():
        raise SystemExit("run --stage cv first")
    summ = pd.read_csv(summ_path)
    best = summ.loc[summ.groupby("model")["rmse_mean"].idxmin()].set_index("model")   # CV-best setup per model
    dev, test, cfg = load_split()
    cfg.hgb_iter = S["hgb_iter"]
    Xd, yd, gd = cs.to_arrays(dev)
    if S["fast"]:
        tr, va = cs.grouped_folds(gd, 5, SEED)[S["folds"][-1]]
        Xt, yt = Xd[va], yd[va]
        Xd, yd, gd = Xd[tr], yd[tr], gd[tr]
        eval_set = "fast mode: CV fold validation patients (NOT the test set)"
    else:
        Xt, yt, _ = cs.to_arrays(test)
        eval_set = f"held-out test set: {test[cs.GROUP].nunique()} patients, {len(test)} rows"
    sub = subsample(gd, S["n_per_patient"])
    rows, loss_rows, cache = [], [], {}
    for name in MODELS:
        kind, d = best.loc[name, "input"], int(best.loc[name, "qubits"])
        if kind not in cache:                                    # inputs fitted on the development patients
            Fd, (Ft,), _ = build_inputs(Xd, yd, [Xt], kind, max(S["qubits"]))
            amap = AngleMap(S["angle_percentiles"]).fit(Fd)
            cache[kind] = (amap.transform(Fd), amap.transform(Ft))
        data = FitData(cache[kind][0][:, :d], yd, gd, sub, cache[kind][1][:, :d], yt, S, cfg)
        tag = {"input": kind, "qubits": d}
        res = REGISTRY[name].run(data)
        curve = res.pop("loss_curve", None)
        if curve is not None:
            loss_rows += [{**tag, "epoch": e + 1, "train_mse_scaled": v} for e, v in enumerate(curve)]
        rows.append({"model": name, **tag, "cv_rmse_mean": best.loc[name, "rmse_mean"],
                     "cv_rmse_std": best.loc[name, "rmse_std"],
                     "n_train": len(data.A_all) if name == "hgb_full" else len(sub), "n_eval": len(yt),
                     "eval_set": eval_set, **res})
        cs.log(f"final {name} ({kind}, d={d}): rmse={res['rmse']:.3f}")
    pd.DataFrame(rows).to_csv(out / "final_test.csv", index=False)
    pd.DataFrame(loss_rows).to_csv(out / "vqr_loss_curves_final.csv", index=False)
    cs.log("final test done (do not tune anything after looking at it)")


# --------------------------------------------------------------------------- #
def stage_diagnostics(S, out):
    dev, _test, _cfg = load_split()
    del _test
    X, y, g = cs.to_arrays(dev)
    tr, _va = cs.grouped_folds(g, 5, SEED)[0]                    # fold 0 training patients
    sub = subsample(g[tr], S["n_per_patient"])
    Ftr, _, _ = build_inputs(X[tr], y[tr], [], "pca", max(S["conc_qubits"]))
    A = AngleMap(S["angle_percentiles"]).fit(Ftr).transform(Ftr)[sub]
    pick = np.sort(np.random.default_rng(SEED).choice(len(A), min(S["conc_rows"], len(A)), replace=False))
    A = A[pick]

    # Kernel concentration: if almost all off-diagonal kernel values are equal (e.g. all near 0), the kernel
    # cannot tell rows apart, and on hardware the differences would vanish in shot noise.
    off = ~np.eye(len(A), dtype=bool)
    embeds = {"q_product": REGISTRY["q_product"].embed, "q_iqp": REGISTRY["q_iqp"].embed}
    rows = []
    for kind in QUANTUM_KERNELS:
        for q in S["conc_qubits"]:
            for gm in S["conc_gammas"]:
                Sv = quantum_states.states(embeds[kind], A[:, :q], gm)
                k = quantum_states.fidelity_gram(Sv, Sv)[off]
                rows.append({"kernel": kind, "qubits": q, "gamma": gm, "n_rows": len(A),
                             "offdiag_mean": float(k.mean()), "offdiag_var": float(k.var())})
        cs.log(f"concentration {kind} done")
    pd.DataFrame(rows).to_csv(out / "kernel_concentration.csv", index=False)

    # VQR gradient variance at random initialisation ('barren plateaus'): if the gradients shrink quickly with
    # the number of qubits, training from a random start becomes hard.
    rng = np.random.default_rng(SEED)
    rows = []
    for L in S["grad_layers"]:
        for q in S["grad_qubits"]:
            circ = vqr.circuit(q, L)
            gfirst, gall = [], []
            for _ in range(S["grad_starts"]):
                x = pnp.array(rng.uniform(0, np.pi, q), requires_grad=False)       # random input angles
                W = pnp.array(rng.uniform(0, 2 * np.pi, (L, q, 3)), requires_grad=True)
                gr = np.asarray(qml.grad(lambda W_: circ(x, W_))(W))
                gfirst.append(gr[0, 0, 0])
                gall.append(gr.ravel())
            gall = np.array(gall)
            rows.append({"layers": L, "qubits": q, "n_starts": S["grad_starts"],
                         "var_grad_first_param": float(np.var(gfirst)),
                         "mean_var_grad_all_params": float(gall.var(0).mean())})
        cs.log(f"gradient variance layers={L} done")
    pd.DataFrame(rows).to_csv(out / "vqr_gradient_variance.csv", index=False)
