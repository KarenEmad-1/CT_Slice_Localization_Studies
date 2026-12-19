"""Explanatory diagrams for Report 4: superposition, entanglement, interference, and two for "Why quantum?".

All probabilities and amplitudes are computed here from the gate matrices, not typed in. The memory-growth curves
are schematic (an exponential and a polynomial), not resource estimates.
  python quantum_ml/concept_figures.py      # writes figures/concept_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle  # noqa: E402

FIGS = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, INK, GREY = "#0072B2", "#D55E00", "#222222", "#8A8A8A"
RY90 = np.array([[1, -1], [1, 1]]) / np.sqrt(2)                       # RY rotation by 90 degrees
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])


def canvas(widths):
    fig, axes = plt.subplots(1, len(widths), figsize=(9, 2.5), gridspec_kw={"width_ratios": widths})
    return fig, axes


def blank(ax, w, h):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")  # noqa: E702


def bars(ax, labels, p, title):
    b = ax.bar(labels, 100 * p, color=BLUE, width=0.6)
    ax.bar_label(b, [f"{100 * v:.0f}%" for v in p], padding=2, fontsize=10, color=INK)
    ax.set_ylim(0, 125); ax.set_yticks([]); ax.set_title(title, fontsize=10, color=INK)  # noqa: E702
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=11)


def arrow(ax, a, b, color=INK, lw=1.8):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0))


def box(ax, x, y, text, w=1.0, h=0.7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=INK, lw=1.3, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=10, color=INK, zorder=4)


def superposition():
    fig, (a, b) = canvas([2.4, 1])
    blank(a, 9, 3.6)
    for cx, psi, name in ((1.6, np.array([1.0, 0.0]), "start: surely 0"),
                          (6.9, RY90 @ [1, 0], "superposition: 0 and 1 together")):
        a.add_patch(Circle((cx, 1.85), 1.05, fc="#F5F8FB", ec=GREY, lw=1.2))
        a.text(cx, 3.0, "0", ha="center", va="bottom", fontsize=11, color=INK)
        a.text(cx, 0.72, "1", ha="center", va="top", fontsize=11, color=INK)
        t = 2 * np.arctan2(psi[1], psi[0])                             # angle from the top of the circle
        arrow(a, (cx, 1.85), (cx + np.sin(t), 1.85 + np.cos(t)), BLUE, 2.6)
        a.text(cx, 0.05, name, ha="center", va="bottom", fontsize=10, color=INK)
    arrow(a, (3.1, 1.85), (5.4, 1.85))
    a.text(4.25, 2.0, "rotate by 90°", ha="center", va="bottom", fontsize=10, color=INK)
    bars(b, ["0", "1"], (RY90 @ [1, 0]) ** 2, "chance when measured")
    return fig


def entanglement():
    fig, (a, b) = canvas([1.7, 1.4])
    blank(a, 7.6, 3.2)
    for y, q in ((2.3, "qubit A"), (0.8, "qubit B")):
        a.plot([1.5, 6.9], [y, y], color=INK, lw=1.3, zorder=1)
        a.text(1.35, y, f"{q}: 0", ha="right", va="center", fontsize=10, color=INK)
    box(a, 2.9, 2.3, "rotate 90°", w=1.7)
    a.plot([5.2, 5.2], [2.3, 0.8 - 0.27], color=ORANGE, lw=2, zorder=2)
    a.add_patch(Circle((5.2, 2.3), 0.13, color=ORANGE, zorder=3))
    a.add_patch(Circle((5.2, 0.8), 0.27, fc="white", ec=ORANGE, lw=2, zorder=3))
    a.plot([4.93, 5.47], [0.8, 0.8], color=ORANGE, lw=2, zorder=4)
    a.plot([5.2, 5.2], [0.53, 1.07], color=ORANGE, lw=2, zorder=4)
    a.text(5.45, 1.55, "CNOT: flip B\nif A is 1", ha="left", va="center", fontsize=10, color=ORANGE)
    psi = CNOT @ np.kron(RY90 @ [1, 0], [1, 0])
    bars(b, ["00", "01", "10", "11"], psi ** 2, "chance when measured (A, B)")
    return fig


def interference():
    fig, (a, b) = canvas([2.4, 1])
    blank(a, 9, 3.9)
    X, Y = (0.9, 4.4, 7.9), {0: 2.9, 1: 0.9}
    dots = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)]
    for mid in (0, 1):
        for end in (0, 1):
            amp = RY90[end, mid] * RY90[mid, 0]                        # amplitude of this two-step path
            col = ORANGE if amp < 0 else BLUE
            arrow(a, (X[1] + .3, Y[mid]), (X[2] - .32, Y[end]), col)
            f = 0.2 if mid != end else 0.5
            x, y = X[1] + .3 + f * (X[2] - X[1] - .62), Y[mid] + f * (Y[end] - Y[mid])
            a.text(x, y, f"{amp:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=10, color=col,
                   bbox=dict(fc="white", ec="none", pad=1.2))
        arrow(a, (X[0] + .3, Y[0]), (X[1] - .32, Y[mid]), GREY)
    for c, v in dots:
        a.add_patch(Circle((X[c], Y[v]), 0.3, fc="white", ec=INK, lw=1.3, zorder=3))
        a.text(X[c], Y[v], str(v), ha="center", va="center", fontsize=11, color=INK, zorder=4)
    final = RY90 @ RY90 @ [1, 0]
    assert np.allclose(final, [0, 1])
    a.text(X[2] + .42, Y[0], "cancel", ha="left", va="center", fontsize=10, color=ORANGE)
    a.text(X[2] + .42, Y[1], "add up", ha="left", va="center", fontsize=10, color=BLUE)
    for i, t in enumerate(("start", "after rotation 1", "after rotation 2")):
        a.text(X[i], 0.05, t, ha="center", va="bottom", fontsize=10, color=INK)
    bars(b, ["0", "1"], final ** 2 + 0.0, "chance when measured")
    return fig


def data_types():
    fig, a = plt.subplots(figsize=(9, 4.1))
    blank(a, 15, 6.8)
    for y, col, name in ((5.0, BLUE, "Classical data"), (1.6, ORANGE, "Quantum system")):
        a.add_patch(FancyBboxPatch((0.15, y - 1.5), 14.7, 2.95, boxstyle="round,pad=0,rounding_size=0.2",
                                   fc=col, alpha=0.06, ec="none"))
        a.text(0.45, y + 1.1, name, ha="left", va="center", fontsize=11, color=col, weight="bold")
        arrow(a, (4.6, y), (5.7, y), col)
        arrow(a, (9.3, y), (10.4, y), col)
    # top: CT slice (schematic) -> table of numbers -> classical computer
    y = 5.0
    a.add_patch(Ellipse((3.1, y), 2.3, 1.6, fc="#D9D9D9", ec=INK, lw=1.3))
    for dx in (-0.5, 0.5):
        a.add_patch(Ellipse((3.1 + dx, y + 0.1), 0.6, 0.95, fc="#4A4A4A", ec="none"))
    a.add_patch(Circle((3.1, y - 0.5), 0.17, fc="white", ec=GREY, lw=1))
    for i in range(5):
        for j in range(3):
            a.add_patch(Rectangle((6.0 + 0.6 * i, y - 0.75 + 0.5 * j), 0.6, 0.5, fc=BLUE, ec="white", lw=1.5,
                                  alpha=(0.2, 0.75, 0.4, 0.55, 0.3)[(i + 2 * j) % 5]))
    box(a, 12.5, y, "classical computer", w=3.6, h=1.1)
    # bottom: molecule -> interacting electrons -> quantum computer
    y = 1.6
    for dx in (-0.8, 0.8):
        a.plot([3.1, 3.1 + dx], [y + 0.25, y - 0.4], color=INK, lw=3, zorder=1)
        a.add_patch(Circle((3.1 + dx, y - 0.4), 0.3, fc="white", ec=INK, lw=1.3, zorder=2))
    a.add_patch(Circle((3.1, y + 0.25), 0.45, fc=ORANGE, ec=INK, lw=1.3, zorder=2))
    e = [(6.3, y + 0.5), (7.5, y + 0.65), (8.7, y + 0.35), (6.8, y - 0.55), (8.2, y - 0.6)]
    for i, u in enumerate(e):
        for v in e[i + 1:]:
            a.plot([u[0], v[0]], [u[1], v[1]], color=ORANGE, lw=0.9, alpha=0.6, zorder=1)
        a.add_patch(Circle(u, 0.2, fc=ORANGE, ec="white", lw=1, zorder=2))
    box(a, 12.5, y, "quantum computer", w=3.6, h=1.1)
    for x, top, bottom in ((3.1, "CT slice", "molecule"), (7.5, "table of numbers", "interacting electrons"),
                           (12.5, "learns patterns", "simulates the system")):
        a.text(x, 3.75, top, ha="center", va="center", fontsize=10, color=INK)
        a.text(x, 0.35, bottom, ha="center", va="center", fontsize=10, color=INK)
    return fig


def memory_growth():
    fig, a = plt.subplots(figsize=(6.6, 3.1))
    x = np.linspace(0, 1, 200)
    a.plot(x, (np.exp(6 * x) - 1) / (np.exp(6) - 1), color=BLUE, lw=2.6)            # exponential
    a.plot(x, 0.16 * x ** 2, color=ORANGE, lw=2.6)                                  # polynomial
    a.text(0.83, 0.62, "classical computer:\nmemory grows exponentially", ha="right", va="center", fontsize=10, color=BLUE)
    a.text(1.02, 0.16, "quantum computer:\nqubits grow polynomially", ha="left", va="center", fontsize=10, color=ORANGE)
    a.set_xlim(0, 1.0); a.set_ylim(0, 1.05); a.set_xticks([]); a.set_yticks([])  # noqa: E702
    a.set_xlabel("size of the system (number of electrons)", fontsize=10, color=INK)
    a.set_ylabel("resources needed", fontsize=10, color=INK)
    a.spines[["top", "right"]].set_visible(False)
    return fig


if __name__ == "__main__":
    for f in (superposition, entanglement, interference, data_types, memory_growth):
        fig = f()
        fig.tight_layout()
        fig.savefig(FIGS / f"concept_{f.__name__}.png", dpi=200)
