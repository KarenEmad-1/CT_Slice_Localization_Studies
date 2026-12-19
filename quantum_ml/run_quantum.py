#!/usr/bin/env python3
"""Study 3: quantum machine learning for CT slice localization (noise-free simulation only).

Question: with the same inputs, the same training rows and the same protocol, do quantum models (two quantum
kernels and a variational circuit) predict slice position better than matched classical models?

Protocol (identical to Studies 1 and 2): the patient split and the five patient-grouped CV folds come from
ct_study.py; every preprocessing and tuning step is fitted on training patients only; the 20 test patients are
used once, in --stage final, for the CV-best (input, qubits) setup of each model.

Code layout:
  run_quantum.py      this file: command-line options, runs the stages in order, records the runtime
  settings.py         every fixed choice (grids, seeds, epochs) and the --fast smoke-test settings
  data.py             split, inputs (PCA / cluster averages), angle map, training subsample
  stages.py           check | cv | final | diagnostics
  figures.py          all plots
  models/             one module per model (q_product, q_iqp, vqr, rbf_krr, mlp, hgb) + shared GP and
                      quantum-state code

Usage (from the project root, with the Study 3 virtual environment's python):
  python quantum_ml/run_quantum.py --stage all --fast   # smoke test -> quantum_ml/results_fast/
  python quantum_ml/run_quantum.py --stage all          # check + cv + diagnostics + figures (no test set)
  python quantum_ml/run_quantum.py --stage final        # ONCE, after reading results/cv_summary.csv
  python quantum_ml/run_quantum.py --stage figures

Libraries used here: argparse (command line), json (run_config / runtime files), platform + package versions
(environment.json), numpy (global seed). The modelling libraries are explained in the module that uses them.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # so `import settings`, `import models` work from any folder

import figures  # noqa: E402
import stages  # noqa: E402
from data import cs, rs  # noqa: E402
from models.mlp import hidden_units  # noqa: E402
from models.vqr import n_params  # noqa: E402
from settings import MODELS, REF_ALL_FEATURES_HGB, REF_STUDY2_BEST, SEED, fast_settings, full_settings  # noqa: E402


def save_config(S, out):
    """run_config.json (every setting) and environment.json (Python and package versions)."""
    import matplotlib
    import pandas as pd
    import pennylane as qml
    import pyarrow
    import scipy
    import sklearn
    env = {"python": platform.python_version(), "executable": sys.executable, "numpy": np.__version__,
           "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__,
           "pennylane": qml.__version__, "matplotlib": matplotlib.__version__, "pyarrow": pyarrow.__version__,
           "platform": platform.platform()}
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    cfg = {**S, "seed": SEED, "models": MODELS, "device": "default.qubit (noise-free statevector)",
           "split": "cs.split_dev_test (seed 42)", "outer_folds": "cs.grouped_folds(g, 5, 42)",
           "inner_folds_fn": "cs.grouped_folds(g_subsample, 3, 42)",
           "cluster_inputs": {"K": rs.K_FINAL, "min_size": rs.MIN_SIZE, "ranking": "|Spearman| with target"},
           "gp": "prior variance var(y_train), noise alpha*var(y_train), mean function mean(y_train)",
           "vqr_n_params": {d: n_params(d, S["vqr_layers"]) for d in S["qubits"]},
           "mlp_hidden": {d: hidden_units(d, S["vqr_layers"]) for d in S["qubits"]},
           "reference_lines": {"all_features_hgb_test_rmse": REF_ALL_FEATURES_HGB,
                               "study2_best_test_rmse": REF_STUDY2_BEST}}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["check", "cv", "final", "diagnostics", "figures", "all"])
    ap.add_argument("--fast", action="store_true", help="smoke test, writes to results_fast/")
    ap.add_argument("--out", default=None, help="write results (and figures/) to this folder instead, e.g. to "
                                                "re-run the CV after a code change without overwriting results/")
    a = ap.parse_args()
    S = fast_settings() if a.fast else full_settings()
    if a.out:
        S["out"], S["figs"] = a.out, f"{a.out}/figures"
    out, figs = HERE / S["out"], HERE / S["figs"]
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    save_config(S, out)
    rt_path = out / "runtime.json"                   # seconds per stage, kept across separate runs
    runtime = json.loads(rt_path.read_text()) if rt_path.exists() else {}
    run = {"check": stages.stage_check, "cv": stages.stage_cv, "diagnostics": stages.stage_diagnostics,
           "final": stages.stage_final, "figures": lambda S_, o: figures.make_all(S_, o, figs)}
    order = ["check", "cv", "diagnostics", "figures"] if a.stage == "all" else [a.stage]
    for st in order:
        t0 = time.perf_counter()
        cs.log(f"=== stage {st} ===")
        run[st](S, out)
        runtime[st] = round(time.perf_counter() - t0, 1)
        rt_path.write_text(json.dumps(runtime, indent=2))
    cs.log(f"runtime (s): {runtime}")


if __name__ == "__main__":
    main()
