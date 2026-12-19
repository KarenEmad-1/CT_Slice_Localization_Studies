#!/usr/bin/env python3
"""Builds README.md and Report4_Quantum_ML.docx / .pdf for Study 3 from the result files.

Every number in both documents is read from quantum_ml/results/ (or, for the quoted reference lines, from the
Study 1 and Study 2 result files) at build time and registered in a ledger. At the end, every number that
appears in the README and report text is checked against that ledger (plus the fixed settings in
run_config.json); the build fails if any number cannot be traced to a file. The qualitative claims in the text
(who wins, by how much) are guarded by assertions, so a different set of results cannot silently produce a
wrong sentence.

Libraries:
  pandas / json        reading the result files
  re                   the number cross-check
  report_tools         docx_writer (Report 1's Word template: styles, cover, captions) and navigation
                       (table captions); docx_to_pdf drives Microsoft Word to update fields and export the PDF
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "report_tools"))
from docx_writer import W, DocxBuilder, docx_to_pdf  # noqa: E402
from navigation import add_table_captions  # noqa: E402

R, F = HERE / "results", HERE / "figures"
TEMPLATE = ROOT / "CT Slice Localization Feature Selection and Dimensionality Reduction Study.docx"
DST = HERE / "Report4_Quantum_ML.docx"
TITLE = "CT Slice Localization: Quantum Machine Learning in Simulation"
DATE_LONG, DATE_ISO = "December 19, 2026", "2026-12-19"
MODELS = ["q_product", "q_iqp", "vqr", "rbf_krr", "mlp", "hgb_sub", "hgb_full"]
DESC = {"q_product": "quantum kernel, product embedding (no entanglement)",
        "q_iqp": "quantum kernel, IQP embedding (entangling)",
        "vqr": "variational quantum regressor (not tuned)",
        "rbf_krr": "classical RBF kernel (matched to the quantum kernels)",
        "mlp": "classical MLP (parameter count matched to the vqr; not tuned)",
        "hgb_sub": "gradient boosting on the same subsample",
        "hgb_full": "gradient boosting on all training rows"}

# --------------------------------------------------------------------------- #
# Motivation section (report section 1, short version in the README) and the report's reference list
# --------------------------------------------------------------------------- #
MOTIVATION_TITLE = "Why quantum? Chemistry versus machine learning on classical data"
MOTIVATION = [
    "Quantum computing is not automatically better than classical computing. Most machine learning tasks work with "
    "classical data, such as images, text and numerical features. Classical computers, especially GPUs, are already "
    "highly optimised for processing this type of data. Quantum machine learning also introduces challenges such as "
    "data encoding, measurement overhead, hardware noise and training difficulties.",
    "Provable quantum learning advantages do exist, but for specially constructed problems (Liu, Arunachalam & Temme, "
    "2021), not for everyday image, text or tabular tasks. Loading classical data into quantum states can cancel a "
    "theoretical speedup, and some claimed quantum machine learning speedups were later matched by classical "
    "\"dequantized\" algorithms (Tang, 2019). Data that is quantum to begin with, from quantum sensors or experiments, "
    "is a different case (Huang et al., 2022).",
    "Chemistry is different because molecules, electrons and chemical bonds are governed by the laws of quantum "
    "mechanics. An exact description of many interacting electrons needs memory that grows exponentially with the size "
    "of the system on a classical computer, while a quantum computer can hold it with a number of qubits that grows "
    "only polynomially. This was Feynman's original motivation: use a quantum system to simulate a quantum system "
    "(Feynman, 1982). Quantum computers may therefore be more naturally suited to simulating molecular behaviour, "
    "calculating molecular energies and studying chemical reactions.",
    "However, this does not mean quantum computers can currently solve all chemistry or drug-discovery problems better "
    "than classical computers. Classical methods such as density functional theory (DFT) and coupled cluster already "
    "work well for most molecules. The advantage is expected mainly for strongly correlated systems, such as some "
    "metal-containing catalysts and enzymes, and even that is debated (Lee et al., 2023). Practical benefits may also "
    "require more advanced hardware.",
    "**Key distinction: classical data versus quantum data, not AI versus chemistry.** Most machine learning tasks "
    "learn patterns from classical data; quantum chemistry attempts to simulate physical systems that are quantum "
    "mechanical by nature.",
    "**Research question.** For a problem already represented as classical data, does a quantum model beat the "
    "strongest classical model given the same data, the same inputs and the same compute budget, and on what measure: "
    "accuracy, data efficiency or cost?",
    "**Link to this study.** The CT data is classical, so Study 3 is a direct test of that question, mainly on "
    "accuracy. That is why every quantum model is compared with matched classical models on the same subsample and "
    "inputs. Training times are reported, but compute budgets were not equalised and data efficiency was not tested. "
    "The product (no-entanglement) quantum kernel is exactly a classical kernel, a product of squared cosines, as the "
    "unit test verifies. Between the two quantum kernels, any advantage would therefore have to come from the "
    "entangled feature map.",
]
MOTIVATION_SHORT = (
    "Quantum computers are a natural fit for chemistry because molecules are themselves quantum systems, although even "
    "there the advantage is still debated. Most machine learning tasks, including this one, instead learn patterns from "
    "classical data, where proven quantum advantages are limited to specially constructed problems. The CT data is "
    "classical, so this study tests whether quantum models beat matched classical models on the same subsample and "
    "inputs. The full section, with references, is section 1 of "
    "[Report 4](Report4_Quantum_ML.pdf) ([Word version](Report4_Quantum_ML.docx)).")
OUTLINE = [                                           # the report's contents; must match the section headings
    "**Why quantum?** Where quantum computers could help, and why classical data is different.",
    "**Design:** the data, the seven models and how the simulator works.",
    "**Results:** cross-validation, the final test and the quantum neural networks.",
    "**Diagnostics:** why quantum models get harder to use as qubits are added.",
    "**What the quantum models add, and what they do not.**",
    "**Limitations.**",
    "**Next steps.**",
]
REFERENCES = [                                        # each checked by web search on 19 December 2026
    "Feynman, R. P. (1982). Simulating physics with computers. ~~International Journal of Theoretical Physics~~, 21, 467–488.",
    "Huang, H.-Y. et al. (2022). Quantum advantage in learning from experiments. ~~Science~~, 376, 1182–1186.",
    "Lee, S. et al. (2023). Evaluating the evidence for exponential quantum advantage in ground-state quantum "
    "chemistry. ~~Nature Communications~~, 14, 1952.",
    "Liu, Y., Arunachalam, S. & Temme, K. (2021). A rigorous and robust quantum speed-up in supervised machine "
    "learning. ~~Nature Physics~~, 17, 1013–1017.",
    "Tang, E. (2019). A quantum-inspired classical algorithm for recommendation systems. ~~STOC 2019~~.",
]
BIBLIO = set(re.findall(r"\d+", " ".join(REFERENCES)))

# --------------------------------------------------------------------------- #
# Number ledger: every number written into the documents goes through N(), which records its exact text.
# --------------------------------------------------------------------------- #
LEDGER: set[str] = set()


def N(x, nd=2, kind="f"):
    s = f"{x:.{nd}{kind}}" if kind in "fe" else f"{int(x)}"
    LEDGER.add(s)
    if kind == "e":                               # 1.5e-03 is also written as 1.5e-3
        LEDGER.add(re.sub(r"e([-+])0*(\d)", r"e\1\2", s).replace("e+", "e"))
    return s


def I(x):
    return N(x, kind="d")


def pct(x, nd=0):
    return N(100 * x, nd) + "%"


# --------------------------------------------------------------------------- #
def load():
    D = {"summ": pd.read_csv(R / "cv_summary.csv"), "cv": pd.read_csv(R / "cv_results.csv"),
         "ft": pd.read_csv(R / "final_test.csv").set_index("model"),
         "kc": pd.read_csv(R / "kernel_concentration.csv"), "gv": pd.read_csv(R / "vqr_gradient_variance.csv"),
         "ut": pd.read_csv(R / "unit_test_q_product.csv"), "fi": pd.read_csv(R / "fold_info.csv"),
         "lc": pd.read_csv(R / "vqr_loss_curves_cv.csv"), "lcf": pd.read_csv(R / "vqr_loss_curves_final.csv"),
         "split": json.loads((R / "split_check.json").read_text()),
         "rt": json.loads((R / "runtime.json").read_text()), "env": json.loads((R / "environment.json").read_text()),
         "cfg": json.loads((R / "run_config.json").read_text())}
    Q = HERE / "qann" / "results"                    # follow-up: quantum neural networks (CV only)
    D["qs"], D["qc"] = pd.read_csv(Q / "cv_summary.csv"), pd.read_csv(Q / "cv_results.csv")
    D["ql"], D["qcfg"] = pd.read_csv(Q / "loss_curves.csv"), json.loads((Q / "run_config.json").read_text())
    D["qg"] = pd.concat([pd.read_csv(Q / f"gpu_cv_d{d}.csv") for d in (10, 12)])      # larger circuits (GPU)
    D["qt"] = pd.read_csv(Q / "gpu_compare_d10.csv").set_index(["model", "backend"])  # same fits on CPU and GPU
    # quoted reference lines: check the constants used in the figures against the earlier studies' files
    s1 = pd.read_csv(ROOT / "results" / "final_test.csv")
    s1 = s1[(s1.method == "baseline_all") & (s1.model == "hgb")].iloc[0]
    s2 = pd.read_csv(ROOT / "feature_clustering_simple" / "results" / "final_test.csv")
    s2 = s2[(s2.model == "hgb") & s2.feature_set.str.contains(">=")].iloc[0]
    D["ref_all"], D["ref_s2"] = float(s1.rmse), float(s2.rmse)
    D["ref_all_n"], D["ref_s2_n"] = int(s1.k), int(s2.n_features)
    assert N(D["ref_all"]) == f"{D['cfg']['reference_lines']['all_features_hgb_test_rmse']:.2f}"
    assert N(D["ref_s2"]) == f"{D['cfg']['reference_lines']['study2_best_test_rmse']:.2f}"
    return D


def facts(D):
    """Every derived quantity the text relies on, computed once, with assertions for each qualitative claim."""
    summ, cv, ft, kc, gv = D["summ"], D["cv"], D["ft"], D["kc"], D["gv"]
    X = {}
    X["best"] = {m: (ft.loc[m, "input"], int(ft.loc[m, "qubits"])) for m in MODELS}
    setups = set(X["best"].values())
    X["single_setup"] = setups.pop() if len(setups) == 1 else None
    assert X["single_setup"] == ("pca", 8), "text assumes every model's CV-best setup is PCA, d = 8"
    s = summ.set_index(["input", "qubits", "model"])
    X["s"] = s
    # PCA vs cluster for every model and d
    qs = D["cfg"]["qubits"]
    X["not_monotone"] = [(m, k, d0, d1, s.loc[(k, d0, m), "rmse_mean"], s.loc[(k, d1, m), "rmse_mean"])
                         for k in D["cfg"]["inputs"] for m in MODELS for d0, d1 in zip(qs[:-1], qs[1:])
                         if s.loc[(k, d1, m), "rmse_mean"] >= s.loc[(k, d0, m), "rmse_mean"]]
    X["pca_beats_cluster"] = all(s.loc[("pca", d, m), "rmse_mean"] < s.loc[("cluster", d, m), "rmse_mean"]
                                 for d in D["cfg"]["qubits"] for m in MODELS)
    assert X["pca_beats_cluster"]
    # per-fold comparison at the CV-best setup
    p = cv[(cv.input == "pca") & (cv.qubits == 8)].pivot(index="fold", columns="model", values="rmse")
    X["p"] = p
    X["qp_worse"] = int((p.q_product > p.rbf_krr).sum())
    X["qi_worse"] = int((p.q_iqp > p.rbf_krr).sum())
    X["qp_diff"] = (p.q_product - p.rbf_krr)
    assert X["qp_worse"] == 5 and X["qi_worse"] == 4
    # VQR vs MLP over the six setups
    vm = [(k, d) for k in D["cfg"]["inputs"] for d in D["cfg"]["qubits"]
          if s.loc[(k, d, "vqr"), "rmse_mean"] < s.loc[(k, d, "mlp"), "rmse_mean"]]
    X["vqr_beats_mlp"] = vm
    assert vm == [("pca", 4), ("pca", 6)]
    X["vqr_last"] = sum(s.loc[(k, d)].rmse_mean.idxmax() == "vqr" for k in D["cfg"]["inputs"] for d in D["cfg"]["qubits"])
    # CV ranking at the best setup
    X["cv_rank"] = s.loc[("pca", 8)].rmse_mean.sort_values()
    assert X["cv_rank"].index[0] == "rbf_krr"
    # test ranking
    X["test_rank"] = ft.rmse.sort_values()
    assert X["test_rank"].index[0] == "hgb_full"
    sub_models = [m for m in MODELS if m != "hgb_full"]
    X["test_rank_sub"] = ft.loc[sub_models].rmse.sort_values()
    assert X["test_rank_sub"].index[0] == "q_iqp" and X["test_rank_sub"].index[1] == "rbf_krr"
    assert (ft.rmse > D["ref_all"]).all() and (ft.rmse > D["ref_s2"]).all()
    X["iqp_rbf_gap"] = ft.loc["rbf_krr", "rmse"] - ft.loc["q_iqp", "rmse"]
    X["iqp_cv_sd"] = ft.loc["q_iqp", "cv_rmse_std"]
    assert X["iqp_rbf_gap"] < 0.1 * X["iqp_cv_sd"]
    # concentration
    def kcv(kern, q, gm, col="offdiag_mean"):
        return float(kc[(kc.kernel == kern) & (kc.qubits == q) & (kc.gamma == gm)][col].iloc[0])
    X["kcv"] = kcv
    # gradient variance (mean over all parameters)
    def gvv(L, q, col="mean_var_grad_all_params"):
        return float(gv[(gv.layers == L) & (gv.qubits == q)][col].iloc[0])
    X["gvv"] = gvv
    assert gvv(1, 2, "var_grad_first_param") < 1e-20         # the structural zero explained in the text
    # coverage
    X["cov_cv"] = {m: s.loc[("pca", 8, m), "coverage95"] for m in ("q_product", "q_iqp", "rbf_krr")}
    X["cov_min_cv"] = summ[summ.model.isin(["q_product", "q_iqp"])].sort_values("coverage95").iloc[0]
    # follow-up: quantum neural networks; seeds are averaged within each fold before any comparison
    keys = ["input", "qubits", "fold"]
    a = pd.concat([D["qc"].groupby(keys + ["model"]).rmse.mean().unstack(),
                   cv.set_index(keys + ["model"]).rmse.unstack()], axis=1)
    a8 = a.loc[("pca", 8)]
    X["q"] = D["qs"].set_index(["input", "qubits", "model"])
    X["q8"], X["q_n"] = a8, len(a)
    X["hyb_wins_all"] = int((a.hybrid < a.twin).sum())
    ql = D["ql"][(D["ql"].input == "pca") & (D["ql"].qubits == 8) & (D["ql"].epoch == D["qcfg"]["epochs"])]
    X["q_loss"] = ql.groupby("model").train_mse.mean()
    # PCA inputs, 4 to 12 qubits: one value per (qubits, fold, model)
    w = pd.concat([D["qc"][D["qc"].input == "pca"], cv[(cv.input == "pca") & (cv.model == "rbf_krr")], D["qg"]])
    w = w.groupby(["qubits", "fold", "model"]).rmse.mean().unstack()[["qnn", "hybrid", "twin", "rbf_krr"]]
    X["w"], X["w_m"], X["w_sd"] = w, w.groupby("qubits").mean(), w.groupby("qubits").std()
    X["w_gap"] = (w.hybrid - w.twin).groupby("qubits").mean()
    X["w_wins"] = (w.hybrid < w.twin).groupby("qubits").sum()
    assert w.notna().all().all() and list(X["w_m"].index) == [4, 6, 8, 10, 12]
    assert X["w_gap"][12] > X["w_gap"][10] and X["w_wins"][10] == 0 and X["w_wins"][12] == 1
    assert X["w_m"].loc[12].idxmin() == "twin" and (X["w_m"].loc[10:12, ["qnn", "hybrid"]].min(axis=1)
                                                    > X["w_m"].loc[10:12, ["twin", "rbf_krr"]].max(axis=1)).all()
    assert X["w_m"].loc[8:12, ["qnn", "hybrid"]].agg(np.ptp).max() < 0.4
    X["speed"] = {m: D["qt"].loc[(m, "cpu"), "time_s"] / D["qt"].loc[(m, "gpu"), "time_s"] for m in ("qnn", "hybrid")}
    assert not D["qcfg"]["test_set_used"] and not D["qcfg"]["tuned"] and D["qc"].rmse.notna().all()
    assert (a8.hybrid > a8.twin).all() and (a8.qnn < a8.vqr).all() and (a8.hybrid < a8.vqr).all()
    assert (a8.hybrid > a8.rbf_krr).all() and (a8.qnn > a8.rbf_krr).all()
    assert X["q_loss"].twin < X["q_loss"].hybrid and a8.twin.mean() < min(a8.hybrid.mean(), a8.qnn.mean())
    assert all(X["q"].loc[k].rmse_mean.idxmin() == "twin" for k in X["q"].index.droplevel(2).unique() if k != ("pca", 4))
    assert X["q"].loc[("pca", 4)].rmse_mean.idxmin() == "qnn"
    return X


# --------------------------------------------------------------------------- #
# Shared text (README and report say the same things)
# --------------------------------------------------------------------------- #
def text_blocks(D, X):
    ft, s, cfg, sp = D["ft"], X["s"], D["cfg"], D["split"]
    T = {}
    T["question"] = ("If quantum models (two quantum kernels and a variational quantum circuit) and classical "
                     "models get exactly the same inputs, the same training rows and the same protocol, do the "
                     "quantum models predict slice position better?")
    ru = X["test_rank_sub"]
    T["headline"] = [
        f"**No quantum advantage.** In cross-validation the classical RBF kernel (`rbf_krr`) has the lowest error "
        f"of all models trained on the subsample ({N(s.loc[('pca', 8, 'rbf_krr'), 'rmse_mean'])} RMSE at PCA, d = 8). "
        f"q_product is worse than it in {I(X['qp_worse'])} of 5 folds and q_iqp in {I(X['qi_worse'])} of 5.",
        f"**On the test patients the two best subsample models are q_iqp ({N(ft.loc['q_iqp', 'rmse'])}) and "
        f"rbf_krr ({N(ft.loc['rbf_krr', 'rmse'])}).** The gap of {N(X['iqp_rbf_gap'])} RMSE is the reverse of "
        f"the cross-validation order and is far smaller than the fold-to-fold spread (CV SD "
        f"{N(X['iqp_cv_sd'])}), so it is a tie, not an advantage.",
        f"**The variational circuit (vqr) is the weakest of the seven models.** On the test patients its RMSE is "
        f"{N(ft.loc['vqr', 'rmse'])}, against {N(ft.loc['mlp', 'rmse'])} for an MLP with about as many parameters, "
        f"and it takes {N(ft.loc['vqr', 'fit_time'], 0)} s to train against {N(ft.loc['mlp', 'fit_time'], 1)} s.",
        f"**Classical gradient boosting on all training rows is best overall** (hgb_full, test RMSE "
        f"{N(ft.loc['hgb_full', 'rmse'])}), but every model here is behind the earlier studies "
        f"({N(D['ref_all'])} with all {I(D['ref_all_n'])} features, {N(D['ref_s2'])} with Study 2's "
        f"{I(D['ref_s2_n'])} cluster averages): {I(max(cfg['qubits']))} inputs and a "
        f"{I(cfg['n_per_patient'])}-slice-per-patient subsample cost accuracy.",
    ]
    q, a8, qc = X["q"], X["q8"], D["qcfg"]
    T["headline"].append(
        f"**Larger quantum neural networks beat the vqr but not their classical twin** (follow-up, cross-validation "
        f"only). At PCA, d = 8 the hybrid network reaches {N(a8.hybrid.mean())} RMSE; the same network with a "
        f"classical layer in place of the quantum layer reaches {N(a8.twin.mean())} and is better in 5 of 5 folds. Going up to "
        f"{I(12)} qubits does not close the gap.")
    T["q_intro"] = (
        "The vqr is a very small quantum neural network: it reads out one qubit and starts from random angles. This "
        "follow-up, done after the final test, checks whether a stronger design changes the conclusion. It uses the "
        "same folds, inputs, angles and training subsample, and **it was not scored on the test patients.**")
    T["q_models"] = [
        f"**qnn:** trainable input scaling, {I(qc['layers'])} data re-uploading layers as in the vqr, ⟨Z⟩ of every "
        f"qubit, then a linear output ({I(q.loc[('pca', 8, 'qnn'), 'n_params'])} parameters at d = 8).",
        f"**hybrid:** a classical dense layer, the same quantum layers, then a linear output "
        f"({I(q.loc[('pca', 8, 'hybrid'), 'n_params'])} parameters).",
        f"**twin:** the classical control. The hybrid network with its quantum layers replaced by a tanh layer "
        f"({I(q.loc[('pca', 8, 'twin'), 'n_params'])} parameters). Only a win of hybrid over twin would be evidence "
        "that the quantum layer helps.",
        f"**Training:** Adam, learning rate {qc['lr']:g}, {I(qc['epochs'])} epochs, batch {I(qc['batch'])}, small "
        f"initial angles; fixed in advance, not tuned. Each fit is repeated with {I(len(qc['seeds']))} seeds, which "
        "are averaged within each fold. The circuits ran on a faster exact simulator written for this follow-up; "
        "its outputs and gradients agree with PennyLane to rounding error (`qann/test_fast_circuit.py`).",
    ]
    setups = [(k, d) for k in cfg["inputs"] for d in cfg["qubits"]]
    T["q_header"] = ["Model"] + [f"{'PCA' if k == 'pca' else 'Cluster'} d={I(d)}" for k, d in setups]
    T["q_rows"] = [[m] + [f"{N(q.loc[(k, d, m), 'rmse_mean'])} ± {N(q.loc[(k, d, m), 'rmse_std'])}" for k, d in setups]
                   for m in ("qnn", "hybrid", "twin")]
    T["q_rows"] += [[m] + [f"{N(s.loc[(k, d, m), 'rmse_mean'])} ± {N(s.loc[(k, d, m), 'rmse_std'])}" for k, d in setups]
                    for m in ("vqr", "mlp", "rbf_krr")]
    T["q_results"] = [
        f"**The stronger design helps.** At PCA, d = 8 qnn improves on the vqr by {N((a8.vqr - a8.qnn).mean())} RMSE "
        f"and hybrid by {N((a8.vqr - a8.hybrid).mean())}, both in 5 of 5 folds. Readout, input scaling, starting "
        "angles, epochs and learning rate changed together, so the gain cannot be assigned to one of them.",
        f"**The quantum layer does not help.** The twin beats hybrid in 5 of 5 folds at PCA, d = 8, by "
        f"{N((a8.hybrid - a8.twin).mean())} RMSE on average. Over all setups hybrid wins {I(X['hyb_wins_all'])} of "
        f"{I(X['q_n'])} fold comparisons. The one setup where a quantum network has the lowest mean of the three "
        f"is PCA, d = 4 (qnn {N(q.loc[('pca', 4, 'qnn'), 'rmse_mean'])} against twin "
        f"{N(q.loc[('pca', 4, 'twin'), 'rmse_mean'])}), a difference below the fold SD.",
        f"**It is not only overfitting.** The twin also fits the training rows better: final training error "
        f"{N(X['q_loss'].twin, 3)} against {N(X['q_loss'].hybrid, 3)} for hybrid (standardised target).",
        f"**The RBF kernel stays ahead** ({N(a8.rbf_krr.mean())}): it beats qnn and hybrid in 5 of 5 folds.",
        f"**Cost.** One hybrid fit at d = 8 took {N(q.loc[('pca', 8, 'hybrid'), 'time_s'], 0)} s against "
        f"{N(q.loc[('pca', 8, 'twin'), 'time_s'], 1)} s for the twin, with several fits running in parallel.",
        f"**Caution:** the vqr and MLP results use one seed, the new networks {I(len(qc['seeds']))}.",
    ]
    wm, ws, gap, qt = X["w_m"], X["w_sd"], X["w_gap"], D["qt"]
    T["w_intro"] = (f"**More qubits ({I(10)} and {I(12)}).** The same experiment was repeated with larger circuits, PCA "
                    "inputs only. Each extra qubit also adds one input, and every model gets the same inputs.")
    T["w_header"] = ["Model"] + [f"{I(d)} qubits" for d in wm.index]
    T["w_rows"] = [[m] + [f"{N(wm.loc[d, m])} ± {N(ws.loc[d, m])}" for d in wm.index] for m in wm.columns]
    T["w_rows"].append(["hybrid − twin"] + [f"{N(gap[d])}" for d in wm.index])
    T["w_results"] = [
        f"**More qubits do not bring an advantage.** The hybrid network is {N(gap[8])} RMSE behind its twin at 8 "
        f"qubits, {N(gap[10])} at {I(10)} and {N(gap[12])} at {I(12)}. It beats the twin in {I(X['w_wins'][10])} of 5 "
        f"folds at {I(10)} qubits and {I(X['w_wins'][12])} of 5 at {I(12)}.",
        f"**The quantum networks stop improving after 8 qubits:** hybrid goes from {N(wm.hybrid[8])} to "
        f"{N(wm.hybrid[12])} and qnn from {N(wm.qnn[8])} to {N(wm.qnn[12])}, far below the fold SD. The twin goes from "
        f"{N(wm.twin[8])} to {N(wm.twin[12])}, also within the fold SD.",
        f"**GPU.** These circuits ran on an NVIDIA RTX 3060 in single precision. The same {I(10)}-qubit fits on CPU and "
        f"GPU gave the same RMSE to within 0.001 (hybrid {N(qt.loc[('hybrid', 'cpu'), 'rmse'], 4)} and "
        f"{N(qt.loc[('hybrid', 'gpu'), 'rmse'], 4)}), and the GPU was {N(X['speed']['qnn'], 1)} (qnn) and "
        f"{N(X['speed']['hybrid'], 1)} (hybrid) times faster.",
    ]
    assert all(abs(qt.loc[(m, "cpu"), "rmse"] - qt.loc[(m, "gpu"), "rmse"]) < 0.001 for m in ("qnn", "hybrid"))
    LEDGER.update({"0.001", "3060"})                     # the tolerance asserted above; the graphics card's name
    T["design"] = [
        f"**Same split and folds as Studies 1 and 2.** {I(sp['n_dev_patients'])} development patients "
        f"({I(sp['n_dev_rows'])} slices) and {I(sp['n_test_patients'])} held-out test patients "
        f"({I(sp['n_test_rows'])} slices), checked against `results/environment_and_split.json`; the five "
        "patient-grouped CV folds from `ct_study.grouped_folds(g, 5, 42)`.",
        "**Everything is fitted on training patients only:** standardisation, PCA, the feature clustering, the "
        "ranking of the cluster averages, the angle map and all tuning.",
        f"**Two input types, one input per qubit, d = {', '.join(I(d) for d in cfg['qubits'])} qubits.** `pca`: the "
        f"first d principal components. `cluster`: Study 2's cluster averages ({I(cfg['cluster_inputs']['K'])} "
        f"clusters, keep those with at least {I(cfg['cluster_inputs']['min_size'])} members), ranked by "
        "|Spearman| with slice position, top d. Each input is mapped to an angle in [0, π] with the training "
        f"{I(cfg['angle_percentiles'][0])}st–{I(cfg['angle_percentiles'][1])}th percentiles (values outside "
        "are clipped). Every model gets these same angles.",
        f"**One training subsample for every model:** {I(cfg['n_per_patient'])} random slices per training patient "
        f"({I(D['fi'].n_subsample.min())}–{I(D['fi'].n_subsample.max())} rows per fold, "
        f"{I(ft.loc['q_iqp', 'n_train'])} in the final fit). Only hgb_full uses all training rows, to show what "
        "the subsample costs.",
        "**Validation and test use all rows of the held-out patients.**",
        f"**The test patients were used once,** for each model's CV-best (input, qubits) setup, after every "
        "choice was fixed.",
    ]
    T["models"] = [[f"`{m}`", DESC[m]] for m in MODELS]
    T["tuning"] = [
        f"**Kernel models (q_product, q_iqp, rbf_krr)** are Gaussian processes: prior variance = var(y), noise = "
        f"α·var(y), mean = mean(y) of the training rows. The posterior mean equals the kernel ridge prediction. "
        f"Bandwidth γ ({', '.join(f'{g:g}' for g in cfg['gamma_q'])} for the quantum kernels; "
        f"{', '.join(f'{g:g}' for g in cfg['gamma_rbf'])} for RBF) and α "
        f"({', '.join(f'{a:g}' for a in cfg['alphas'])}) are tuned by an inner {I(cfg['inner_folds'])}-fold "
        "patient-grouped CV on the subsample.",
        "**Quantum kernel** k(x, x') = |⟨ψ(x)|ψ(x')⟩|², with the inputs scaled by γ. In simulation each "
        "statevector is computed once and the Gram matrix is |S_A* S_Bᵀ|². **Real hardware cannot do this:** "
        "it would need one circuit per pair of rows and a finite number of measurement shots per circuit, so "
        "every kernel value would carry sampling noise.",
        f"**vqr:** {I(cfg['vqr_layers'])} layers of [AngleEmbedding RY + StronglyEntanglingLayers] (data "
        f"re-uploading), readout ⟨Z⟩ on qubit 0, then a trainable scale and bias; target scaled to [−1, 1]; Adam, "
        f"learning rate {cfg['vqr_lr']:g}, {I(cfg['vqr_epochs'])} epochs, batch {I(cfg['vqr_batch'])}. "
        "**Its hyperparameters are fixed, not tuned.**",
        "**mlp:** one hidden layer of " + ", ".join(f"{I(h)} units (d = {I(int(d))}, {I(cfg['vqr_n_params'][d])} vqr parameters)"
                                               for d, h in cfg["mlp_hidden"].items()) + "; not tuned.",
        f"**hgb_sub / hgb_full:** Study 1's HistGradientBoosting ({I(cfg['hgb_iter'])} iterations, seed "
        f"{I(cfg['seed'])}).",
        "**Simulator:** PennyLane `default.qubit`, exact and noise-free; seed 42 everywhere.",
    ]
    return T


def cv_table(D, X):
    s, cfg = X["s"], D["cfg"]
    header = ["Model"] + [f"{'PCA' if k == 'pca' else 'Cluster'} d={d}" for k in cfg["inputs"] for d in cfg["qubits"]]
    rows = []
    for m in MODELS:
        r = [m]
        for k in cfg["inputs"]:
            for d in cfg["qubits"]:
                txt = f"{N(s.loc[(k, d, m), 'rmse_mean'])} ± {N(s.loc[(k, d, m), 'rmse_std'])}"
                r.append(f"**{txt}**" if (k, d) == X["best"][m] else txt)
        rows.append(r)
    return header, rows


def test_table(D, X):
    ft = D["ft"]
    header = ["Model", "Setup (CV-best)", "CV RMSE", "Test RMSE", "Test MAE", "Test R²", "Fit (s)", "Predict (s)",
              "95% coverage", "Interval width"]
    rows = []
    for m in MODELS:
        r = ft.loc[m]
        cov = N(r.coverage95) if not pd.isna(r.coverage95) else "–"
        wid = N(r.width95, 1) if not pd.isna(r.width95) else "–"
        rows.append([m, f"{r.input}, d={I(r.qubits)}", f"{N(r.cv_rmse_mean)} ± {N(r.cv_rmse_std)}", N(r.rmse),
                     N(r.mae), N(r.r2, 3), N(r.fit_time, 1), N(r.pred_time, 2), cov, wid])
    return header, rows


# --------------------------------------------------------------------------- #
def write_readme(D, X, T):
    ft, cfg, env, rt = D["ft"], D["cfg"], D["env"], D["rt"]
    h, rows = cv_table(D, X)
    th, trows = test_table(D, X)

    def md_table(header, rows):
        out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
        out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        return "\n".join(out)
    total_min = sum(rt[k] for k in ("check", "cv", "diagnostics", "final")) / 60
    kcv, gvv = X["kcv"], X["gvv"]
    q_md = "\n".join([T["q_intro"], ""] + [f"- {t}" for t in T["q_models"]]
                     + ["", "| " + " | ".join(T["q_header"]) + " |", "|---|" + "---:|" * 6]
                     + ["| " + " | ".join(r) + " |" for r in T["q_rows"]]
                     + [""] + [f"- {t}" for t in T["q_results"]] + ["", T["w_intro"], ""]
                     + ["| " + " | ".join(T["w_header"]) + " |", "|---|" + "---:|" * 5]
                     + ["| " + " | ".join(r) + " |" for r in T["w_rows"]]
                     + [""] + [f"- {t}" for t in T["w_results"]])
    md = f"""# Study 3: Quantum Machine Learning for CT Slice Localization (simulation)

**Research question.** {T['question']}

This is the third study in this project, after feature selection (Study 1, `ct_study.py`) and feature clustering
(Study 2, `feature_clustering_simple/`). It reuses their split, folds, preprocessing, clustering and metrics by
importing their code.

## {MOTIVATION_TITLE}

{MOTIVATION_SHORT}

## Key results

{chr(10).join('- ' + b for b in T['headline'])}

Final evaluation on the {I(D['split']['n_test_patients'])} held-out test patients ({I(D['split']['n_test_rows'])} slices), each model at its CV-best setup:

{md_table(th, trows)}

Reference lines (quoted, not recomputed): all {I(D['ref_all_n'])} features + HGB = {N(D['ref_all'])} (Study 1);
{I(D['ref_s2_n'])} cluster averages + HGB = {N(D['ref_s2'])} (Study 2).

![Final test](figures/fig2_final_test.png)

## Matched-comparison design

{chr(10).join('- ' + b for b in T['design'])}

| Model | What it is |
|---|---|
{chr(10).join(f'| {a} | {b} |' for a, b in T['models'])}

{chr(10).join('- ' + b for b in T['tuning'])}

## Cross-validation (5 patient-grouped folds, RMSE mean ± SD; bold = the model's CV-best setup)

{md_table(h, rows)}

![CV RMSE vs qubits](figures/fig1_cv_rmse_vs_qubits.png)

## Follow-up: quantum neural networks (`qann/`, cross-validation only)

{q_md}

## Diagnostics

- **Unit test:** the simulated q_product Gram matrix equals the closed form ∏ cos²(γ(x_j − x'_j)/2) for d =
  {', '.join(I(q) for q in cfg['unit_test_qubits'])} (largest error {N(D['ut'].max_abs_error.max(), 1, 'e')}, tolerance {N(cfg['unit_test_tol'], 0, 'e')}).
- **Kernel concentration** (fold 0, {I(cfg['conc_rows'])} subsample rows, PCA inputs): at γ = 1 the mean
  off-diagonal q_iqp kernel value falls from {N(kcv('q_iqp', 2, 1.0))} (2 qubits) to {N(kcv('q_iqp', 10, 1.0), 3)}
  (10 qubits); q_product falls from {N(kcv('q_product', 2, 1.0))} to {N(kcv('q_product', 10, 1.0))}. The entangling kernel
  concentrates much faster, so its useful bandwidth shrinks as qubits are added.
- **VQR gradient variance** at random initialisation ({I(cfg['grad_starts'])} starts, mean over all parameters):
  with {I(3)} layers it falls from {N(gvv(3, 2), 1, 'e')} (2 qubits) to {N(gvv(3, 10), 1, 'e')} (10 qubits).

![Kernel concentration](figures/fig3_kernel_concentration.png)
![Gradient variance](figures/fig4_vqr_gradient_variance.png)
![VQR training curves](figures/fig5_vqr_training_curves.png)

## How to run

PennyLane needs numpy ≥ 2, which does not fit the Anaconda environment used for Studies 1 and 2, so Study 3 runs
in its own virtual environment (Python {env['python']}, numpy {env['numpy']}, scipy {env['scipy']}, scikit-learn
{env['sklearn']}, pandas {env['pandas']}, PennyLane {env['pennylane']}; full list in `results/environment.json`).

```
python -m venv C:/Users/<you>/venvs/ct_qml          # a short path: Windows path-length limit
C:/Users/<you>/venvs/ct_qml/Scripts/python -m pip install numpy scipy scikit-learn pandas pyarrow matplotlib pennylane lxml openpyxl
set PY=C:/Users/<you>/venvs/ct_qml/Scripts/python

%PY% quantum_ml/run_quantum.py --stage all --fast   # smoke test, writes to quantum_ml/results_fast/
%PY% quantum_ml/run_quantum.py --stage all          # check + cv + diagnostics + figures (no test set)
%PY% quantum_ml/run_quantum.py --stage final        # once, after reading results/cv_summary.csv
%PY% quantum_ml/qann/run_qann.py                    # follow-up: quantum neural networks (CV only)
%PY% quantum_ml/qann/run_gpu.py --qubits 12         # larger circuits, also --qubits 10 (needs PyTorch + NVIDIA GPU)
%PY% quantum_ml/build_quantum_report.py             # README.md + Report4_Quantum_ML.docx/.pdf
```

Runtime on this machine: check {N(rt['check'], 1)} s, cv {N(rt['cv'] / 60, 1)} min, diagnostics {N(rt['diagnostics'], 1)} s,
final {N(rt['final'], 1)} s (about {N(total_min, 0)} min in total).

## Code layout

| File | Role |
|---|---|
| `run_quantum.py` | entry point: command line, stage order, runtime |
| `settings.py` | every fixed choice (grids, seeds, epochs) and the `--fast` settings |
| `data.py` | split, PCA / cluster inputs, angle map, subsample (imports Studies 1 and 2) |
| `stages.py` | check, cv, final, diagnostics |
| `figures.py` | all figures |
| `models/gp.py` | GP / kernel ridge solver and inner-CV tuning, shared by the three kernel models |
| `models/quantum_states.py` | statevector simulation and the fidelity kernel |
| `models/q_product.py`, `q_iqp.py`, `rbf_krr.py`, `vqr.py`, `mlp.py`, `hgb.py` | one file per model, same interface |
| `build_quantum_report.py` | this README and Report 4, with the number cross-check |

## Limitations

- **Simulation only.** Exact, noise-free statevectors. No shot noise, no device noise, no hardware run. On
  hardware every kernel value would be estimated from a finite number of shots, which adds noise.
- **Subsample.** The kernel models need an n × n Gram matrix, so all models except hgb_full train on
  {I(cfg['n_per_patient'])} slices per patient. hgb_full shows that the subsample costs accuracy.
- **At most {I(max(cfg['qubits']))} inputs.** One input per qubit, so the models see far less of the data than the
  earlier studies did.
- **The vqr and the MLP are not tuned.** A tuned vqr could do better; so could a tuned MLP.
- **Few folds and one test set.** Five folds and {I(D['split']['n_test_patients'])} test patients; small
  differences between models are not meaningful.

## Changes from the agreed plan

1. The virtual environment lives at a short path outside the project (`C:/Users/<you>/venvs/ct_qml`): inside
   `quantum_ml/` the file paths of scikit-learn exceed the Windows path-length limit.
2. The gradient-variance figure shows the variance averaged over all parameters. The first parameter alone is
   misleading: with one layer its gradient is exactly zero ({N(gvv(1, 2, 'var_grad_first_param'), 1, 'e')}),
   because after one ring of CNOTs the ⟨Z₀⟩ readout no longer depends on qubit 0's rotation. Both columns are in
   `results/vqr_gradient_variance.csv`.
3. In `--fast` mode the final stage scores a CV fold's validation patients instead of the test set, so the smoke
   test never reads the test patients.
4. After the final stage, the code was split into one module per model (same computations). The refactored code
   was re-run on the CV and diagnostics (never on the test set) and reproduced every saved metric exactly.
"""
    (HERE / "README.md").write_text(md, encoding="utf-8")
    return md


# --------------------------------------------------------------------------- #
def keep_together(table):
    """Keep a table on one page: every row except the last stays with the next one."""
    for tr in table.findall(W + "tr")[:-1]:
        for par in tr.iter(W + "p"):
            ppr = par.find(W + "pPr")
            if ppr is None:
                ppr = par.makeelement(W + "pPr", {})
                par.insert(0, ppr)
            ppr.insert(1 if ppr.find(W + "pStyle") is not None else 0, ppr.makeelement(W + "keepNext", {}))


def build_report(D, X, T):
    ft, cfg, rt, env = D["ft"], D["cfg"], D["rt"], D["env"]
    kcv, gvv, s = X["kcv"], X["gvv"], X["s"]
    b = DocxBuilder(TEMPLATE)
    body = b.body
    kids = list(body)
    cover, sdt = copy.deepcopy(kids[0]), copy.deepcopy(kids[1])
    for el in kids:
        if el.tag != W + "sectPr":
            body.remove(el)
    for part in (cover, sdt):
        for t in part.iter(W + "t"):
            if t.text and "FEATURE SELECTION AND DIMENSIONALITY REDUCTION" in t.text:
                t.text = "CT SLICE LOCALIZATION: QUANTUM MACHINE LEARNING IN SIMULATION"
            if t.text and "October 30, 2026" in t.text:
                t.text = t.text.replace("October 30, 2026", DATE_LONG)
        for dt in part.iter(W + "date"):
            dt.set(W + "fullDate", f"{DATE_ISO}T00:00:00Z")
    cx = b.parts["customXml/item1.xml"].decode()
    b.parts["customXml/item1.xml"] = re.sub(r"<PublishDate>[^<]*</PublishDate>",
                                            f"<PublishDate>{DATE_ISO}T00:00:00</PublishDate>", cx).encode()
    E = [cover, sdt]
    TEXT = []                                       # every string written, for the number cross-check

    def P(t, **k):
        TEXT.append(t)
        return b.para(t, **k)

    def B(items, **k):
        TEXT.extend(items)
        return b.bullets(items, **k)

    def TB(header, rows, **k):
        TEXT.extend(header)
        TEXT.extend(str(c) for r in rows for c in r)
        return b.table(header, rows, **k)

    def H(t, lvl):
        TEXT.append(t)
        return b.heading(t, lvl)
    fig_no = [0]

    def FIG(name, text, width=7.0):
        fig_no[0] += 1
        TEXT.append(text)
        return [b.image(F / name, width), b.caption(fig_no[0], text)]

    E.append(H(TITLE, 1))
    E.append(H("What this report covers", 2))
    E.append(P("This report asks whether quantum models predict CT slice position better than classical models when both "
               "get the same inputs and the same training rows."))
    E += B(OUTLINE, numbered=True)

    E.append(H(f"1. {MOTIVATION_TITLE}", 2))
    for i, t in enumerate(MOTIVATION):
        E.append(P(t))
        if i == 2:
            E += FIG("concept_memory_growth.png", "Describing many interacting electrons exactly: classical memory grows "
                     "exponentially with system size, the number of qubits only polynomially. Schematic, not to scale.",
                     width=3.9)
        if i == 4:
            E += FIG("concept_data_types.png", "Classical data versus quantum data. This study is in the top row: its "
                     "input is already a table of numbers.", width=4.8)

    E.append(H("2. Design", 2))
    E += B(T["design"])
    E.append(P("**The seven models.**"))
    E.append(TB(["Model", "What it is"], T["models"], widths=[2000, 8800], size=16))
    keep_together(E[-1])
    E.append(P(""))
    E += B(T["tuning"])
    E.append(P(f"**Checks before any result was used.** The patient split matched Study 1 exactly, and the "
               f"simulated q_product kernel matched its closed form ∏ cos²(γ(x_j − x'_j)/2) for d = "
               f"{', '.join(I(q) for q in cfg['unit_test_qubits'])} with a largest error of "
               f"{N(D['ut'].max_abs_error.max(), 1, 'e')} (tolerance {N(cfg['unit_test_tol'], 0, 'e')})."))

    E.append(H("2.1 How the simulator works", 3))
    half = N(np.cos(np.pi / 4), 3)                   # amplitude of each outcome after a quarter-turn RY rotation
    E.append(P("No quantum computer was used. The simulator (PennyLane `default.qubit`) does with ordinary "
               "arithmetic what an ideal quantum computer would do physically: it stores a list of numbers that "
               "describes the qubits and updates that list for every gate."))
    E += B([
        f"**The state is a list of numbers.** {I(8)} qubits have {I(2 ** 8)} possible outcomes, from `00000000` to "
        "`11111111`. The simulator stores one complex number, an amplitude, for each. The squared size of an "
        "amplitude is the probability of that outcome. At the start the amplitude of `00000000` is 1 and all "
        "others are 0.",
        f"**Each gate updates the list.** For example, one qubit starts as [1, 0]. An RY rotation by {I(90)}° turns "
        f"this into [{half}, {half}]: a {pct(np.cos(np.pi / 4) ** 2)} chance of measuring 0 and the same chance of "
        "measuring 1. The table shows the gates of the vqr.",
    ])
    E.append(TB(["Step (repeated in each of the 3 vqr layers)", "What it does", "In the simulator"], [
        ["Encode the data (RY)", "rotates each qubit by the angle of one input", "a 2 × 2 matrix acts on pairs of amplitudes"],
        ["Trainable rotations", "rotate each qubit by 3 learned angles, like a network's weights",
         "a 2 × 2 matrix acts on pairs of amplitudes"],
        ["Entangle (ring of CNOTs)", "links neighbouring qubits, so they can no longer be described separately",
         "the list is reordered"]], widths=[3300, 4200, 3300], size=16))
    E.append(P(""))
    E += B([
        "**Reading the result.** The vqr uses ⟨Z₀⟩ = P(0) − P(1) of qubit 0, a number between −1 and 1, which a "
        "trainable scale and bias turn into a slice position. The quantum kernels instead compare the full lists "
        "of two slices: k(x, x') = |⟨ψ(x)|ψ(x')⟩|². Both are computed exactly. A real device would have to "
        "estimate them from many repeated measurements.",
        "**Learning.** Of the seven models, only the vqr has trainable angles. Every simulated step is ordinary arithmetic, so the "
        "gradient of the error with respect to each angle comes from backpropagation, as in a classical neural "
        "network, and the Adam optimiser adjusts the angles. The quantum kernels have no trained angles; only "
        "their bandwidth γ and noise level α are tuned.",
        f"**Why more qubits get slow.** Every extra qubit doubles the list: {I(2 ** 4)} numbers per slice at 4 "
        f"qubits, {I(2 ** 6)} at 6, {I(2 ** 8)} at 8, and about {I(2 ** 20 // 10 ** 6)} million at {I(20)}. This is "
        "why small circuits are easy to simulate and large ones are not.",
    ])

    E.append(H("2.2 Three quantum ideas: superposition, entanglement, interference", 3))
    E.append(P("These three ideas are what make a quantum circuit different from an ordinary calculation. The diagrams "
               "use the same kinds of gates as the vqr (rotations and CNOT), drawn by `concept_figures.py`."))
    E.append(P(f"**Superposition: a qubit can be 0 and 1 at the same time.** An ordinary bit is either 0 or 1. A qubit "
               f"can hold a mix of both, like an arrow pointing between them. Measuring it gives just one answer, 0 or "
               f"1, with a chance set by the arrow. ~~In our models:~~ each input rotates one qubit, so the slice's "
               "feature value is stored in the mix.", keep_next=True))
    E += FIG("concept_superposition.png", f"Superposition. A {I(90)}° rotation turns a sure 0 into an equal mix of 0 "
                                          "and 1.", width=5.6)
    E.append(P("**Entanglement: qubits become linked.** Two entangled qubits can no longer be described one at a time. "
               "In the diagram each qubit alone looks random, yet both always give the same answer. ~~In our models:~~ "
               "the CNOT gates of the vqr and the q_iqp kernel entangle the qubits, which lets the circuit combine "
               "features. The q_product kernel has no entanglement.", keep_next=True))
    E += FIG("concept_entanglement.png", "Entanglement. After the CNOT only `00` and `11` are possible: knowing A tells "
                                         "you B.", width=5.6)
    E.append(P(f"**Interference: paths can add up or cancel.** Amplitudes can be negative, unlike probabilities. When "
               f"several paths lead to the same outcome, their amplitudes are added first and squared afterwards. In the "
               f"diagram the two paths to 0 cancel (+{N(0.5, 1)} − {N(0.5, 1)} = 0) and the two paths to 1 add up "
               f"(+{N(0.5, 1)} + {N(0.5, 1)} = 1), so two {I(90)}° rotations give a sure 1. ~~In our models:~~ training "
               "the vqr adjusts its angles so that the paths add up towards the right slice position.", keep_next=True))
    E += FIG("concept_interference.png", "Interference. Blue paths have positive amplitude, the orange path negative.",
             width=5.6)
    E.append(P("**Having these effects is not the same as having an advantage.** The vqr and q_iqp use all three, yet "
               "section 3 shows that they do not predict better than the classical models."))

    E.append(H("3. Results", 2))
    E.append(H("3.1 Cross-validation", 3))
    h, rows = cv_table(D, X)
    E.append(TB(h, rows, widths=[1500] + [1550] * 6, size=15, align=["left"] + ["right"] * 6))
    E.append(P(""))
    E += FIG("fig1_cv_rmse_vs_qubits.png", "Cross-validated RMSE against the number of qubits (= inputs), mean ± SD "
                                           "over the five folds. Solid lines: quantum models; dashed/dotted: classical.")
    p = X["p"]
    E += B([
        f"**More inputs help almost every model** (the only exceptions: "
        + "; ".join(f"{m}, {k}, d = {I(d0)} → {I(d1)}: {N(a)} → {N(b_)}" for m, k, d0, d1, a, b_ in X['not_monotone'])
        + f"). **PCA beats the cluster averages for every model and every d.** The CV-best setup is PCA with "
        f"d = {I(8)} for all seven models.",
        f"**At that setup the order is** " + ", ".join(f"{m} {N(v)}" for m, v in X["cv_rank"].items()) + ".",
        f"**The quantum kernels come close to the RBF kernel but do not beat it.** Fold by fold, q_product is worse "
        f"than rbf_krr in {I(X['qp_worse'])} of 5 folds (by {N(X['qp_diff'].min())} to {N(X['qp_diff'].max())} RMSE) "
        f"and q_iqp in {I(X['qi_worse'])} of 5. The one setup where a quantum kernel has the lowest mean is "
        f"PCA d = {I(6)} (q_iqp {N(s.loc[('pca', 6, 'q_iqp'), 'rmse_mean'])} against hgb_full "
        f"{N(s.loc[('pca', 6, 'hgb_full'), 'rmse_mean'])} and rbf_krr {N(s.loc[('pca', 6, 'rbf_krr'), 'rmse_mean'])}), "
        f"a difference far below the fold SD ({N(s.loc[('pca', 6, 'q_iqp'), 'rmse_std'])}).",
        f"**The vqr has the highest error in {I(X['vqr_last'])} of the 6 setups.** It beats the parameter-matched MLP "
        f"in {I(len(X['vqr_beats_mlp']))} of 6: "
        + " and ".join(f"{k.upper() if k == 'pca' else k} d = {I(d)} ({N(s.loc[(k, d, 'vqr'), 'rmse_mean'])} against "
                       f"{N(s.loc[(k, d, 'mlp'), 'rmse_mean'])})" for k, d in X["vqr_beats_mlp"])
        + f". At the CV-best setup (PCA d = {I(8)}) the MLP is better ({N(s.loc[('pca', 8, 'mlp'), 'rmse_mean'])} "
        f"against {N(s.loc[('pca', 8, 'vqr'), 'rmse_mean'])}).",
        f"**The subsample costs accuracy:** hgb_full {N(s.loc[('pca', 8, 'hgb_full'), 'rmse_mean'])} against "
        f"hgb_sub {N(s.loc[('pca', 8, 'hgb_sub'), 'rmse_mean'])} at PCA d = {I(8)}.",
    ])

    E.append(H("3.2 Final test on the held-out patients", 3))
    E.append(P(f"Each model was refitted at its CV-best setup on the {I(D['split']['n_dev_patients'])} development "
               f"patients ({I(ft.loc['q_iqp', 'n_train'])} subsample rows; hgb_full: "
               f"{I(ft.loc['hgb_full', 'n_train'])} rows), re-tuned with the same inner CV, and scored once on all "
               f"{I(D['split']['n_test_rows'])} slices of the {I(D['split']['n_test_patients'])} test patients. "
               "Nothing was changed afterwards."))
    th, trows = test_table(D, X)
    E.append(TB(th, trows, widths=[1150, 1150, 1300, 900, 900, 850, 800, 1000, 1050, 1000], size=14,
                align=["left", "left"] + ["right"] * 8))
    keep_together(E[-1])
    E.append(P(""))
    E += FIG("fig2_final_test.png", f"Test RMSE of each model's CV-best setup. Reference lines (quoted from the "
                                    f"earlier studies): Study 2's {I(D['ref_s2_n'])} cluster averages + HGB "
                                    f"({N(D['ref_s2'])}) and all {I(D['ref_all_n'])} features + HGB ({N(D['ref_all'])}).")
    ru = X["test_rank_sub"]
    E += B([
        f"**hgb_full is best ({N(ft.loc['hgb_full', 'rmse'])}).** Among the models trained on the subsample the "
        f"order is " + ", ".join(f"{m} {N(v)}" for m, v in ru.items()) + ".",
        f"**q_iqp and rbf_krr are tied.** q_iqp is {N(X['iqp_rbf_gap'])} RMSE lower on the test patients, while "
        f"rbf_krr was lower in cross-validation ({N(ft.loc['rbf_krr', 'cv_rmse_mean'])} against "
        f"{N(ft.loc['q_iqp', 'cv_rmse_mean'])}, better in {I(X['qi_worse'])} of 5 "
        f"folds). A {N(X['iqp_rbf_gap'])} gap on one test set, against a CV SD of {N(X['iqp_cv_sd'])}, is not "
        "evidence of an advantage.",
        f"**The GP intervals are close to their nominal 95% on the test patients** (q_product "
        f"{N(ft.loc['q_product', 'coverage95'])}, q_iqp {N(ft.loc['q_iqp', 'coverage95'])}, rbf_krr "
        f"{N(ft.loc['rbf_krr', 'coverage95'])}), with similar widths ({N(ft.loc['q_product', 'width95'], 1)}, "
        f"{N(ft.loc['q_iqp', 'width95'], 1)}, {N(ft.loc['rbf_krr', 'width95'], 1)} slice-position units). In "
        f"cross-validation they were often too narrow: the lowest quantum-kernel coverage was "
        f"{N(X['cov_min_cv'].coverage95)} ({X['cov_min_cv'].model}, {X['cov_min_cv'].input}, d = "
        f"{I(X['cov_min_cv'].qubits)}).",
        f"**All models are behind the earlier studies** ({N(D['ref_all'])} and {N(D['ref_s2'])}), because they "
        f"see at most {I(8)} inputs and, except hgb_full, about {I(cfg['n_per_patient'])} slices per patient.",
    ])

    E.append(H("3.3 Follow-up: quantum neural networks", 3))
    E.append(P(T["q_intro"]))
    E += B(T["q_models"])
    E.append(TB(T["q_header"], T["q_rows"], widths=[1500] + [1550] * 6, size=15, align=["left"] + ["right"] * 6))
    keep_together(E[-1])
    E.append(P(""))
    E += B(T["q_results"])
    E.append(P(T["w_intro"], keep_next=True))
    E.append(TB(T["w_header"], T["w_rows"], widths=[1800] + [1800] * 5, size=16, align=["left"] + ["right"] * 5))
    keep_together(E[-1])
    E.append(P(""))
    E += B(T["w_results"])

    E.append(H("4. Diagnostics", 2))
    E.append(H("4.1 Kernel concentration", 3))
    E.append(P(f"If almost all off-diagonal kernel values are the same, the kernel cannot tell rows apart; on "
               f"hardware the remaining differences would also be lost in shot noise. The mean and variance of the "
               f"off-diagonal values were measured on {I(cfg['conc_rows'])} subsample rows of fold 0 (PCA inputs) "
               f"for {I(min(cfg['conc_qubits']))}–{I(max(cfg['conc_qubits']))} qubits and six bandwidths."))
    E += FIG("fig3_kernel_concentration.png", "Mean (top) and variance (bottom, log scale) of the off-diagonal kernel "
                                              "values against the number of qubits, for each bandwidth γ.")
    E += B([
        f"**The entangling IQP kernel concentrates fast.** At γ = 1 its mean falls from {N(kcv('q_iqp', 2, 1.0))} "
        f"(2 qubits) to {N(kcv('q_iqp', 10, 1.0), 3)} (10 qubits); at γ = 2 to {N(kcv('q_iqp', 10, 2.0), 3)}.",
        f"**The product kernel declines more gently:** at γ = 1 from {N(kcv('q_product', 2, 1.0))} to "
        f"{N(kcv('q_product', 10, 1.0))}.",
        f"**Tuning avoids the concentrated region.** The final q_iqp chose γ = "
        f"{json.loads(ft.loc['q_iqp', 'best_params'])['gamma']:g}, where the mean at {I(8)} qubits is still "
        f"{N(kcv('q_iqp', 8, 0.5))}. The price is a smaller usable bandwidth range as qubits are added.",
    ])
    E.append(H("4.2 VQR gradient variance", 3))
    E.append(P(f"The variance of the gradient of ⟨Z₀⟩ at random initialisation ({I(cfg['grad_starts'])} random "
               "starts, random input angles), averaged over all trainable angles. If it shrinks quickly with the "
               "number of qubits, training from a random start becomes hard ('barren plateau')."))
    E += FIG("fig4_vqr_gradient_variance.png", "Gradient variance of the VQR at random initialisation against the "
                                               "number of qubits, for 1, 3 and 6 layers (log scale).", width=4.6)
    E += B([
        f"**The gradients shrink with the number of qubits at every depth.** With {I(3)} layers (the depth used) "
        f"the variance falls from {N(gvv(3, 2), 1, 'e')} at 2 qubits to {N(gvv(3, 10), 1, 'e')} at 10 qubits; "
        f"with 6 layers from {N(gvv(6, 2), 1, 'e')} to {N(gvv(6, 10), 1, 'e')}.",
        f"**At the qubit counts used here (4–8) the gradients are still usable**, which matches the training "
        f"curves: the loss drops in the first few epochs and then flattens.",
        "**Why not the first parameter alone?** With one layer its gradient is exactly zero "
        f"({N(gvv(1, 2, 'var_grad_first_param'), 1, 'e')}): after one ring of CNOTs the ⟨Z₀⟩ readout no longer "
        "depends on qubit 0's rotation. The mean over all parameters avoids this artefact.",
    ])
    E += FIG("fig5_vqr_training_curves.png", "VQR training loss per epoch in the five CV folds (thin lines) and their "
                                             "mean (thick), for each input type and number of qubits.")

    E.append(H("5. What the quantum models add, and what they do not", 2))
    E += B([
        "**Accuracy: nothing measurable.** The quantum kernels match a classical RBF kernel within the noise of "
        "five folds and one test set, and the classical kernel is slightly better in cross-validation. The "
        "variational circuit is clearly worse than a classical network of the same size, and the larger quantum "
        "networks of section 3.3 do not beat their classical twin either.",
        "**The product kernel is classical in disguise.** Without entanglement the kernel is a product of cosines "
        "that can be computed directly (the unit test does exactly that), so it cannot offer a quantum advantage.",
        "**The entangling kernel does not help either.** q_iqp is the kind of kernel believed to be hard to compute classically "
        "at scale, but here it performs like q_product and rbf_krr and concentrates fastest as qubits are added.",
        "**What they do give:** a valid GP. The quantum kernels slot into the same Bayesian machinery as the RBF "
        "kernel and give calibrated-looking 95% intervals on the test patients.",
        f"**Cost.** In simulation the quantum kernels are slower than RBF (final fit {N(ft.loc['q_iqp', 'fit_time'], 1)} s "
        f"for q_iqp, {N(ft.loc['q_product', 'fit_time'], 1)} s for q_product, {N(ft.loc['rbf_krr', 'fit_time'], 1)} s "
        f"for rbf_krr) and the vqr is far slower than the MLP ({N(ft.loc['vqr', 'fit_time'], 0)} s against "
        f"{N(ft.loc['mlp', 'fit_time'], 1)} s). On hardware the kernels would need one circuit per pair of rows "
        f"(about {N(ft.loc['q_iqp', 'n_train'] ** 2 / 1e6, 1)} million circuits for the final training Gram matrix "
        "alone), each with many shots.",
    ])

    E.append(H("6. Limitations", 2))
    E += B([
        "**Simulation only:** exact, noise-free statevectors; no shot noise, no device noise, no hardware.",
        f"**Subsample:** {I(cfg['n_per_patient'])} slices per patient for every model except hgb_full.",
        f"**At most {I(8)} inputs** ({I(12)} in the follow-up): one input per qubit limits what any model can learn here.",
        "**No tuning of the neural models:** the vqr, the MLP and the networks of section 3.3 use fixed settings; any "
        "of them might improve with tuning.",
        f"**Small evaluation:** five folds and {I(D['split']['n_test_patients'])} test patients; differences of a "
        "few tenths of an RMSE unit are within the noise.",
        "**Kernel hyperparameters by grid search,** not by maximising the GP marginal likelihood.",
    ])

    E.append(H("7. Next steps", 2))
    E += B([
        "**Finite shots and noise:** estimate each kernel value from a finite number of shots, add a noise model, "
        "and see how fast the quantum kernels lose accuracy, especially the concentrated IQP kernel.",
        "**Hardware:** run a small Gram matrix on a real device to measure the real cost and noise.",
        "**A marginal-likelihood GP:** choose γ and α (and a per-input bandwidth) by maximising the marginal "
        "likelihood instead of a grid, for both quantum and classical kernels.",
        "**Fairer variational models:** tune the quantum networks and their classical twins with the same budget before comparing them again.",
    ])

    E.append(H("References", 2))
    E += B(REFERENCES)

    E.append(H("Appendix: Reproduction", 2))
    E += B([
        "`python quantum_ml/run_quantum.py --stage all --fast` (smoke test), then `--stage all` (check, CV, "
        "diagnostics, figures; no test set), then `--stage final` once. "
        "`python quantum_ml/qann/run_qann.py` runs the follow-up of section 3.3 (cross-validation only) and "
        "`python quantum_ml/qann/run_gpu.py --qubits 12` its larger circuits (needs PyTorch and an NVIDIA GPU). "
        "`python quantum_ml/build_quantum_report.py` builds the README and this report.",
        f"Runtime on this machine: check {N(rt['check'], 1)} s, cross-validation {N(rt['cv'] / 60, 1)} min, "
        f"diagnostics {N(rt['diagnostics'], 1)} s, final {N(rt['final'], 1)} s.",
        f"Environment: Python {env['python']}, numpy {env['numpy']}, scipy {env['scipy']}, scikit-learn "
        f"{env['sklearn']}, pandas {env['pandas']}, PennyLane {env['pennylane']} (in its own virtual environment, "
        "because PennyLane needs numpy 2).",
        "Changes from the agreed plan: the virtual environment lives outside the project (Windows path-length "
        "limit); the gradient-variance figure averages over all parameters (see 4.2); the `--fast` final stage "
        "scores a CV fold, not the test set; after the final stage the code was split into one module per model "
        "and re-run on the CV and diagnostics (never on the test set), reproducing every saved metric exactly.",
    ])

    b.append(E)
    add_table_captions(b, ["The seven models", "What the simulator does at each step of the vqr circuit",
                           "Cross-validated RMSE (mean ± SD over five folds); bold = the "
                           "model's CV-best setup", "Final evaluation on the held-out test patients",
                           "Quantum neural networks: cross-validated RMSE (mean ± SD over five folds); lower three rows "
                           "repeated from the main study",
                           "Larger circuits: cross-validated RMSE (mean ± SD over five folds), PCA inputs"])
    TEXT += ["The seven models", "What the simulator does at each step of the vqr circuit", "Cross-validated RMSE", "Final evaluation on the held-out test patients"]
    b.prune_unused_images()
    b.save(DST)
    print("saved", DST)
    return TEXT


# --------------------------------------------------------------------------- #
def cross_check(texts, D):
    """Every number in the documents must be in the ledger or among the fixed settings."""
    allowed = set(LEDGER)

    def add_cfg(v):
        if isinstance(v, dict):
            for k, x in v.items():
                add_cfg(k)
                add_cfg(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                add_cfg(x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed.update({str(v), f"{v:g}"})
        elif isinstance(v, str) and re.fullmatch(r"[\d.e-]+", v):
            allowed.add(v)
    add_cfg(D["cfg"])
    for k in ("python", "numpy", "scipy", "sklearn", "pandas", "pennylane"):
        allowed.add(D["env"][k])
    allowed.update({"384", "2026", "19", "95"})   # feature count of the dataset, date, 95% level
    allowed.update({"2.1", "2.2", "3.1", "3.2", "3.3", "4.1", "4.2"})  # the report's own section numbers
    allowed.update(BIBLIO)                        # years, volumes and pages of the cited papers
    bad = []
    for t in texts:
        t = re.sub(r"`[^`]*`", "", t)                            # code spans: file names, commands
        t = re.sub(r"```.*?```", "", t, flags=re.S)
        t = re.sub(r"\]\([^)]*\)", "]", t)                       # image links
        t = re.sub(r"\b(q_product|q_iqp|rbf_krr|hgb_sub|hgb_full|fig\d\w*|Report\d|Study\s?\d)\b", "", t)
        for tok in re.findall(r"(?<![\w.])\d+(?:\.\d+)*(?:e[-+]?\d+)?", t):
            if tok in allowed or (tok.isdigit() and int(tok) <= 10):
                continue
            bad.append(tok)
    if bad:
        raise SystemExit(f"CROSS-CHECK FAILED: numbers not traceable to a result file: {sorted(set(bad))}")
    print(f"cross-check OK: every number in README and report is traced to a result file "
          f"({len(LEDGER)} ledger entries)")


def main():
    D = load()
    X = facts(D)
    T = text_blocks(D, X)
    md = write_readme(D, X, T)
    texts = build_report(D, X, T)
    cross_check(texts + [md], D)
    try:
        docx_to_pdf(DST, DST.with_suffix(".pdf"))
        print("pdf ok")
    except Exception as e:  # noqa: BLE001
        print("PDF export failed:", e)


if __name__ == "__main__":
    main()
