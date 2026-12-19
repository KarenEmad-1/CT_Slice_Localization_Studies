"""All figures of Study 3, drawn from the result files (nothing is recomputed here).

  fig1_cv_rmse_vs_qubits.png       CV RMSE vs qubits, one panel per input type, all models, error bars = SD
  fig2_final_test.png              final test RMSE of each model's CV-best setup + the earlier reference lines
  fig3_kernel_concentration.png    off-diagonal kernel mean and variance vs qubits, per bandwidth gamma
  fig4_vqr_gradient_variance.png   VQR gradient variance at random initialisation vs qubits, per depth
  fig5_vqr_training_curves.png     VQR training loss per epoch (CV folds)

Libraries:
  matplotlib (Agg backend: writes PNG files, no window)   the plots
  pandas                                                  reading the result CSVs
  ct_study.savefig                                        Study 1's figure saver (tight layout, 150 dpi)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from data import cs  # noqa: E402
from settings import MODELS, QUANTUM_KERNELS, REF_ALL_FEATURES_HGB, REF_STUDY2_BEST  # noqa: E402

# Okabe-Ito colours (colour-blind safe), in a fixed order; every model also has its own marker and line style
# (solid = quantum, dashed/dotted = classical), so the plots do not rely on colour alone.
STYLE = {"q_product": ("#0072B2", "o", "-"), "q_iqp": ("#D55E00", "s", "-"), "vqr": ("#CC79A7", "D", "-"),
         "rbf_krr": ("#009E73", "^", "--"), "mlp": ("#E69F00", "v", "--"), "hgb_sub": ("#56B4E9", "P", "--"),
         "hgb_full": ("#000000", "X", ":")}
INPUT_LABEL = {"pca": "PCA components", "cluster": "Cluster averages (Study 2)"}
QCOL = {4: "#0072B2", 6: "#D55E00", 8: "#009E73"}


def make_all(S, out, figs):
    figs.mkdir(parents=True, exist_ok=True)
    cv_vs_qubits(S, pd.read_csv(out / "cv_summary.csv"), figs)
    if (out / "final_test.csv").exists():
        final_bars(S, pd.read_csv(out / "final_test.csv"), figs)
    if (out / "kernel_concentration.csv").exists():
        concentration(pd.read_csv(out / "kernel_concentration.csv"), figs)
    if (out / "vqr_gradient_variance.csv").exists():
        gradient_variance(pd.read_csv(out / "vqr_gradient_variance.csv"), figs)
    if (out / "vqr_loss_curves_cv.csv").exists():
        training_curves(S, pd.read_csv(out / "vqr_loss_curves_cv.csv"), figs)
    cs.log(f"figures written to {figs}")


def cv_vs_qubits(S, summ, figs):
    fig, axes = plt.subplots(1, len(S["inputs"]), figsize=(11, 4.3), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], S["inputs"]):
        for i, m in enumerate(MODELS):
            s = summ[(summ.input == kind) & (summ.model == m)].sort_values("qubits")
            c, mk, ls = STYLE[m]
            # small horizontal offsets so the error bars of the seven models do not overlap
            ax.errorbar(s.qubits + (i - 3) * 0.06, s.rmse_mean, yerr=s.rmse_std, color=c, marker=mk, ls=ls,
                        lw=1.6, ms=6, capsize=3, label=m)
        ax.set_title(INPUT_LABEL[kind])
        ax.set_xlabel("qubits = number of inputs d")
        ax.set_xticks(S["qubits"])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("CV RMSE (mean ± SD over folds)")
    axes[0][-1].legend(fontsize=8, ncol=2)
    cs.savefig(fig, figs / "fig1_cv_rmse_vs_qubits.png")


def final_bars(S, ft, figs):
    ft = ft.set_index("model").loc[MODELS].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.3))
    bars = ax.bar(range(len(ft)), ft.rmse, color=[STYLE[m][0] for m in ft.model], width=0.65)
    for b_, (_, r) in zip(bars, ft.iterrows()):
        ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 0.15, f"{r.rmse:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(ft)), [f"{r.model}\n{r.input}, d={r.qubits}" for _, r in ft.iterrows()], fontsize=8)
    ax.axhline(REF_STUDY2_BEST, color="#555555", ls="--", lw=1.2,
               label=f"Study 2 best, 17 cluster averages + HGB (test): {REF_STUDY2_BEST}")
    ax.axhline(REF_ALL_FEATURES_HGB, color="#999999", ls=":", lw=1.4,
               label=f"All 379 features + HGB, Study 1 (test): {REF_ALL_FEATURES_HGB}")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, ft.rmse.max() * 1.18)
    ax.set_ylabel("RMSE" + (" (test)" if not S["fast"] else " (fast-mode stand-in)"))
    ax.set_title("Final evaluation: CV-best setup per model")
    ax.grid(axis="y", alpha=0.3)
    cs.savefig(fig, figs / "fig2_final_test.png")


def concentration(kc, figs):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    cmap = plt.get_cmap("Blues")                       # one hue, light -> dark = small -> large gamma
    gms = sorted(kc.gamma.unique())
    for j, kind in enumerate(QUANTUM_KERNELS):
        for i, gm in enumerate(gms):
            s = kc[(kc.kernel == kind) & (kc.gamma == gm)].sort_values("qubits")
            col = cmap(0.35 + 0.65 * i / max(1, len(gms) - 1))
            axes[0, j].plot(s.qubits, s.offdiag_mean, marker="o", color=col, label=f"γ={gm}")
            axes[1, j].semilogy(s.qubits, s.offdiag_var, marker="o", color=col, label=f"γ={gm}")
        axes[0, j].set_title(f"{kind}: mean off-diagonal kernel value")
        axes[1, j].set_title(f"{kind}: variance of off-diagonal values")
        axes[1, j].set_xlabel("qubits")
        for a in axes[:, j]:
            a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    cs.savefig(fig, figs / "fig3_kernel_concentration.png")


def gradient_variance(gv, figs):
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for i, L in enumerate(sorted(gv.layers.unique())):
        s = gv[gv.layers == L].sort_values("qubits")
        # mean over all parameters: with 1 layer the first parameter lies outside the measurement's light cone
        # (its gradient is exactly 0), so a single-parameter probe would be misleading
        ax.semilogy(s.qubits, s.mean_var_grad_all_params, marker="os^"[i % 3],
                    color=["#0072B2", "#D55E00", "#009E73"][i % 3], label=f"{L} layer{'s' if L > 1 else ''}")
    ax.set_xlabel("qubits")
    ax.set_ylabel("Var[∂⟨Z₀⟩/∂θ], mean over all parameters")
    ax.set_title(f"VQR gradient variance ({int(gv.n_starts.iloc[0])} random starts)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    cs.savefig(fig, figs / "fig4_vqr_gradient_variance.png")


def training_curves(S, lc, figs):
    fig, axes = plt.subplots(1, len(S["inputs"]), figsize=(11, 4), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], S["inputs"]):
        for d in S["qubits"]:
            s = lc[(lc.input == kind) & (lc.qubits == d)]
            for _, sf in s.groupby("fold"):                       # thin lines: individual folds
                ax.plot(sf.epoch, sf.train_mse_scaled, color=QCOL.get(d, "grey"), alpha=0.25, lw=0.8)
            m = s.groupby("epoch").train_mse_scaled.mean()       # thick line: mean over folds
            ax.plot(m.index, m.values, color=QCOL.get(d, "grey"), lw=2, label=f"d={d} (fold mean)")
        ax.set_title(INPUT_LABEL[kind])
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("training MSE (target scaled to [-1, 1])")
    axes[0][-1].legend(fontsize=8)
    cs.savefig(fig, figs / "fig5_vqr_training_curves.png")
