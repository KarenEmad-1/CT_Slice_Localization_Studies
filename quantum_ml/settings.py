"""Every fixed choice of Study 3 in one place, so nothing is hidden inside the model code.

full_settings() is the agreed plan. fast_settings() shrinks it to a smoke test that finishes in about half a
minute and writes to results_fast/ (it checks that the code runs; its numbers mean nothing).
"""
from __future__ import annotations

SEED = 42                      # one seed everywhere: split, folds, subsample, initialisation, MLP, HGB

# The seven models, in the order they are run, tabulated and plotted.
MODELS = ["q_product", "q_iqp", "vqr", "rbf_krr", "mlp", "hgb_sub", "hgb_full"]
QUANTUM_KERNELS = ["q_product", "q_iqp"]
KERNEL_MODELS = QUANTUM_KERNELS + ["rbf_krr"]     # the three GP / kernel ridge models

# Earlier test results, quoted as reference lines only (they are NOT recomputed here):
REF_ALL_FEATURES_HGB = 5.24    # Study 1: all 379 features + HGB (results/final_test.csv)
REF_STUDY2_BEST = 4.63         # Study 2: 17 cluster averages + HGB (feature_clustering_simple/results/final_test.csv)


def full_settings() -> dict:
    return dict(
        fast=False,
        folds=[0, 1, 2, 3, 4],                 # the five outer folds of Studies 1 and 2
        inputs=["pca", "cluster"],             # the two input types
        qubits=[4, 6, 8],                      # one input per qubit
        n_per_patient=20,                      # training subsample: 20 random slices per training patient
        angle_percentiles=[1, 99],             # angle map: training 1st-99th percentile -> [0, pi]
        # kernel models (GP / kernel ridge), tuned by an inner patient-grouped CV on the subsample
        gamma_q=[0.05, 0.1, 0.2, 0.5, 1.0],    # quantum kernels: input bandwidth
        gamma_rbf=[0.01, 0.03, 0.1, 0.3, 1.0], # RBF kernel: exp(-gamma * ||x - x'||^2)
        alphas=[1e-3, 1e-2, 1e-1, 1.0],        # noise = alpha * var(y)
        inner_folds=3,
        # variational quantum regressor: fixed hyperparameters, not tuned
        vqr_layers=3, vqr_lr=0.05, vqr_epochs=30, vqr_batch=64,
        # classical baselines
        mlp_max_iter=2000, hgb_iter=200,
        # diagnostics
        conc_qubits=[2, 4, 6, 8, 10], conc_gammas=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0], conc_rows=600,
        grad_qubits=[2, 4, 6, 8, 10], grad_layers=[1, 3, 6], grad_starts=60,
        unit_test_qubits=[4, 6, 8], unit_test_tol=1e-10,
        out="results", figs="figures",
    )


def fast_settings() -> dict:
    s = full_settings()
    s.update(fast=True, folds=[0, 1], qubits=[4], n_per_patient=5, gamma_q=[0.2, 1.0], gamma_rbf=[0.1, 1.0],
             alphas=[1e-2, 1e-1], vqr_epochs=2, mlp_max_iter=200, hgb_iter=30,
             conc_qubits=[2, 4], conc_gammas=[0.2, 1.0], conc_rows=100,
             grad_qubits=[2, 4], grad_layers=[1, 3], grad_starts=5,
             out="results_fast", figs="results_fast/figures")
    return s
