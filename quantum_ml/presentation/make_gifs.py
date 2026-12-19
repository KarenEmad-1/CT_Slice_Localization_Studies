"""Animated concept figures for the quantum ML deck, in the style of the reference infographic:
light-teal panels with dark outlines, coloured label tags, Bloch-sphere qubits with arrows."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrowPatch, Rectangle
from PIL import Image

NAVY, PANEL, PANEL2 = "#1F2D3D", "#D3E9EF", "#C9C6E3"
GREEN, ORANGE, TEAL, PURPLE, RED, BLUE = "#6CC04A", "#F6A623", "#3FB8C4", "#8E7CC3", "#E4572E", "#2E86DE"
W, H, DPI = 8.0, 4.5, 110
plt.rcParams["font.family"] = "DejaVu Sans"


def new_fig(bg=PANEL):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.add_patch(FancyBboxPatch((0.15, 0.15), 15.7, 8.7, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=bg, ec=NAVY, lw=3))
    return fig, ax


def tag(ax, x, y, text, color, size=13, w=None):
    w = w or 0.22 * len(text) + 0.9
    ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.36), w, 0.72, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=color, ec=NAVY, lw=2.2, zorder=5))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight="bold", color=NAVY, zorder=6)


def qubit(ax, x, y, r, theta, color=NAVY, labels=True, glow=None):
    """Bloch-sphere qubit; theta = 0 points to |0> (up), pi to |1> (down)."""
    if glow:
        ax.add_patch(Circle((x, y), r * 1.25, fc=glow, ec="none", alpha=0.45, zorder=1))
    ax.add_patch(Circle((x, y), r, fc="white", ec=NAVY, lw=2.2, zorder=2))
    ax.add_patch(Ellipse((x, y), 2 * r, 0.55 * r, fc="none", ec=NAVY, lw=1, ls="--", alpha=.6, zorder=3))
    dx, dy = r * 0.9 * np.sin(theta), r * 0.9 * np.cos(theta)
    ax.add_patch(FancyArrowPatch((x, y), (x + dx, y + dy), arrowstyle="-|>", mutation_scale=18,
                                 lw=3, color=color, zorder=4))
    if labels:
        ax.text(x, y + r + 0.32, "0", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
        ax.text(x, y - r - 0.32, "1", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)


def bars(ax, x0, y0, labels, probs, w=0.7, gap=0.35, hmax=2.2, colors=None, show_pct=True):
    for i, (lab, p) in enumerate(zip(labels, probs)):
        x = x0 + i * (w + gap)
        ax.add_patch(Rectangle((x, y0), w, hmax, fc="white", ec=NAVY, lw=1, alpha=.5))
        ax.add_patch(Rectangle((x, y0), w, max(p, 0) * hmax, fc=(colors or [GREEN] * 9)[i], ec=NAVY, lw=1.2))
        ax.text(x + w / 2, y0 - 0.32, lab, ha="center", va="center", fontsize=11, fontweight="bold", color=NAVY)
        if show_pct:
            ax.text(x + w / 2, y0 + hmax + 0.28, f"{round(p * 100)}%", ha="center", va="center",
                    fontsize=10.5, color=NAVY)


def to_frame(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, path, ms=90, hold_last=0):
    frames = frames + [frames[-1]] * hold_last
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=False, disposal=2)


ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


# ------------------------------------------------------------------ 1. classical vs quantum
def gif_classical_quantum():
    frames = []
    states = [format(i, "03b") for i in range(8)]
    N = 64
    for f in range(N):
        fig, ax = new_fig()
        ax.plot([8, 8], [0.7, 8.3], color=NAVY, lw=2, alpha=.5)
        tag(ax, 4, 8.1, "CLASSICAL BITS", GREEN)
        tag(ax, 12, 8.1, "QUANTUM QUBITS", ORANGE)
        s = states[(f // 8) % 8]
        for i, bit in enumerate(s):                                   # three switches
            x = 2.2 + i * 1.8
            ax.add_patch(FancyBboxPatch((x - 0.45, 3.6), 0.9, 2.6, boxstyle="round,pad=0,rounding_size=0.25",
                                        fc="#9AA6B2", ec=NAVY, lw=2))
            yk = 5.3 if bit == "0" else 4.0
            ax.add_patch(FancyBboxPatch((x - 0.35, yk), 0.7, 0.8, boxstyle="round,pad=0,rounding_size=0.15",
                                        fc="white", ec=NAVY, lw=2))
            ax.text(x, 6.6, "0", ha="center", fontsize=13, fontweight="bold", color=NAVY)
            ax.text(x, 3.0, "1", ha="center", fontsize=13, fontweight="bold", color=NAVY)
        ax.text(4, 2.1, f"state now:  {s}", ha="center", fontsize=15, fontweight="bold", color=NAVY,
                family="DejaVu Sans Mono")
        ax.text(4, 1.15, "ONE state at a time\nbits are independent", ha="center", va="center", fontsize=12, color=NAVY)
        t = f / N * 2 * np.pi                                         # three spinning qubits
        for i in range(3):
            qubit(ax, 9.9 + i * 2.1, 5.6, 0.85, 1.2 + 0.9 * np.sin(t + i * 1.3), color=RED)
        probs = np.abs(np.sin(np.arange(8) * 0.9 + t)) + 0.35
        probs /= probs.max()
        bars(ax, 8.75, 1.75, states, probs, w=0.62, gap=0.22, hmax=1.5,
             colors=[TEAL] * 8, show_pct=False)
        ax.text(12, 1.0, "ALL 8 states held together, until measured", ha="center", fontsize=12, color=NAVY)
        frames.append(to_frame(fig))
    save_gif(frames, "gif_classical_quantum.gif", ms=100)


# ------------------------------------------------------------------ 2. superposition
def gif_superposition():
    frames = []
    seq = []
    for outcome in ("0", "1"):
        seq += [("rot", k / 14) for k in range(15)] + [("hold", 1)] * 8 + [("meas", outcome)] * 12 + [("reset", 0)] * 4
    for kind, v in seq:
        fig, ax = new_fig()
        tag(ax, 8, 8.1, "SUPERPOSITION", ORANGE)
        if kind == "rot":
            th = ease(v) * np.pi / 2
        elif kind == "hold":
            th = np.pi / 2
        elif kind == "meas":
            th = 0 if v == "0" else np.pi
        else:
            th = 0
        qubit(ax, 3.4, 4.4, 2.0, th, color=RED, glow=TEAL if kind in ("rot", "hold") and th > 0.2 else None)
        p1 = np.sin(th / 2) ** 2
        if kind == "meas":
            ax.text(3.4, 1.25, f"MEASURED → {v}", ha="center", fontsize=15, fontweight="bold", color=RED)
        elif kind == "reset":
            ax.text(3.4, 1.25, "start again from 0", ha="center", fontsize=13, color=NAVY)
        else:
            ax.text(3.4, 1.25, "rotation turns a sure 0 into a mix", ha="center", fontsize=12, color=NAVY)
        ax.annotate("", xy=(8.2, 4.6), xytext=(6.4, 4.6), arrowprops=dict(arrowstyle="-|>", lw=3, color=NAVY))
        ax.text(7.3, 5.1, "measure", ha="center", fontsize=12, color=NAVY)
        if kind == "meas":
            pr = [1.0, 0.0] if v == "0" else [0.0, 1.0]
        else:
            pr = [1 - p1, p1]
        bars(ax, 9.6, 2.4, ["0", "1"], pr, w=1.6, gap=1.0, hmax=3.6, colors=[GREEN, ORANGE])
        ax.text(11.9, 1.25, "chance of each answer", ha="center", fontsize=12, color=NAVY)
        frames.append(to_frame(fig))
    save_gif(frames, "gif_superposition.gif", ms=110)


# ------------------------------------------------------------------ 3. entanglement
def gif_entanglement():
    frames = []
    seq = [("rotA", k / 12) for k in range(13)] + [("hold", 0)] * 6 + [("link", k / 10) for k in range(11)] \
        + [("linked", 0)] * 8 + [("meas", "00")] * 12 + [("linked", 0)] * 4 + [("meas", "11")] * 12 + [("reset", 0)] * 4
    for kind, v in seq:
        fig, ax = new_fig()
        tag(ax, 8, 8.1, "ENTANGLEMENT", ORANGE)
        thA = ease(v) * np.pi / 2 if kind == "rotA" else (0 if kind == "reset" else np.pi / 2)
        link = ease(v) if kind == "link" else (1 if kind in ("linked", "meas") else 0)
        if link > 0:                                                    # glowing link between the qubits
            ax.add_patch(FancyBboxPatch((2.0, 3.0), 5.0, 2.8, boxstyle="round,pad=0,rounding_size=1.4",
                                        fc=BLUE, ec="none", alpha=0.35 * link, zorder=1.5))
        thB = 0
        if kind == "meas":
            thA = thB = 0 if v == "00" else np.pi
        qubit(ax, 3.0, 4.4, 1.3, thA, color=RED)
        qubit(ax, 6.0, 4.4, 1.3, thB if kind == "meas" else (thA if link > 0.5 else 0),
              color=RED if link > 0.5 else NAVY)
        ax.text(3.0, 2.25, "A", ha="center", fontsize=15, fontweight="bold", color=NAVY)
        ax.text(6.0, 2.25, "B", ha="center", fontsize=15, fontweight="bold", color=NAVY)
        if kind in ("link",):
            ax.text(4.5, 6.9, "linking gate (CNOT)", ha="center", fontsize=13, fontweight="bold", color=BLUE)
        pA = np.sin(thA / 2) ** 2 if kind in ("rotA", "hold", "reset") else 0.5
        if kind in ("rotA", "hold", "reset"):
            pr = [1 - pA, 0, pA, 0]                               # A mixed, B still 0: outcomes 00 and 10
        elif kind == "link":
            pr = [0.5, 0, 0.5 * (1 - link), 0.5 * link]
        elif kind == "linked":
            pr = [0.5, 0, 0, 0.5]
        else:
            pr = [1, 0, 0, 0] if v == "00" else [0, 0, 0, 1]
        bars(ax, 9.3, 2.6, ["00", "01", "10", "11"], pr, w=0.95, gap=0.45, hmax=3.2,
             colors=[GREEN, ORANGE, ORANGE, GREEN])
        ax.text(11.9, 7.0, "outcomes for (A, B)", ha="center", fontsize=12, color=NAVY)
        if kind == "meas":
            msg = f"measured: A = {v[0]}  →  B = {v[1]}"
        elif kind in ("linked",):
            msg = "only 00 or 11 possible"
        else:
            msg = "each qubit described on its own"
        ax.text(8, 1.0, msg, ha="center", fontsize=14, fontweight="bold" if kind in ("meas", "linked") else "normal",
                color=RED if kind == "meas" else NAVY)
        frames.append(to_frame(fig))
    save_gif(frames, "gif_entanglement.gif", ms=110)


# ------------------------------------------------------------------ 4. interference
def gif_interference():
    frames = []
    x = np.linspace(0, 4 * np.pi, 300)
    N = 48
    for f in range(N):
        fig, ax = new_fig(PANEL2)
        tag(ax, 8, 8.1, "INTERFERENCE", ORANGE)
        ph = f / N * 2 * np.pi
        for (x0, title, shift, col) in [(0.9, "CONSTRUCTIVE: waves add up", 0.0, GREEN),
                                        (8.6, "DESTRUCTIVE: waves cancel", np.pi, RED)]:
            xs = x0 + x / (4 * np.pi) * 6.4
            a = np.sin(x - ph)
            b = np.sin(x - ph + shift)
            ax.text(x0 + 3.2, 7.05, title, ha="center", fontsize=12.5, fontweight="bold", color=NAVY)
            ax.plot(xs, 6.0 + 0.45 * a, color=BLUE, lw=2.4)
            ax.plot(xs, 4.85 + 0.45 * b, color=PURPLE if shift else BLUE, lw=2.4)
            ax.text(x0 + 3.2, 4.05, "↓  add amplitudes  ↓", ha="center", fontsize=11, color=NAVY)
            ax.plot(xs, 2.6 + 0.45 * (a + b), color=col, lw=3.4)
            ax.plot([x0, x0 + 6.4], [2.6, 2.6], color=NAVY, lw=0.8, alpha=.4)
        ax.text(8, 0.85, "amplitudes can be + or −, so they add up or cancel before becoming probabilities",
                ha="center", fontsize=11.5, color=NAVY)
        frames.append(to_frame(fig))
    save_gif(frames, "gif_interference.gif", ms=70)


# ------------------------------------------------------------------ 5. microwave control
def gif_microwave():
    frames = []
    N = 70
    for f in range(N):
        fig, ax = new_fig()
        tag(ax, 4.2, 8.1, "MICROWAVE PULSE: ONE QUBIT", TEAL, size=12)
        tag(ax, 12, 8.1, "PULSE BETWEEN TWO QUBITS", TEAL, size=12)
        ax.plot([8, 8], [0.7, 7.5], color=NAVY, lw=2, alpha=.4)
        t = f / (N * 0.45)                                            # pulse travels during first ~45%
        def pulse(x_from, x_to, y, prog, ax=ax):
            cx = x_from + (x_to - x_from) * prog
            xs = np.linspace(cx - 0.9, cx + 0.9, 120)
            env = np.exp(-((xs - cx) / 0.45) ** 2)
            ax.plot(xs, y + 0.5 * env * np.sin(18 * (xs - cx)), color=ORANGE, lw=2.6)
        done = np.clip((f - N * 0.45) / (N * 0.25), 0, 1)
        if t < 1:
            pulse(1.4, 3.4, 4.4, t)
        qubit(ax, 5.2, 4.4, 1.5, ease(done) * np.pi, color=RED, glow=ORANGE if 0 < done < 1 else None)
        ax.text(4.2, 1.3, "the pulse rotates the arrow:\nthe qubit's state changes", ha="center", va="center",
                fontsize=12, color=NAVY)
        if t < 1:                                                     # pulse drops in between the two qubits
            cy = 7.0 - 2.6 * t
            ys = np.linspace(cy - 0.8, cy + 0.8, 120)
            env = np.exp(-((ys - cy) / 0.4) ** 2)
            ax.plot(12 + 0.45 * env * np.sin(18 * (ys - cy)), ys, color=ORANGE, lw=2.6, zorder=6)
        link = ease(done)
        if link > 0:
            ax.add_patch(FancyBboxPatch((9.4, 3.05), 5.2, 2.7, boxstyle="round,pad=0,rounding_size=1.35",
                                        fc=BLUE, ec="none", alpha=0.35 * link, zorder=1.5))
        qubit(ax, 10.5, 4.4, 1.2, np.pi / 2, color=RED)
        qubit(ax, 13.5, 4.4, 1.2, np.pi / 2 if link > 0.5 else 0, color=RED if link > 0.5 else NAVY)
        ax.text(12, 1.3, "two qubits become entangled" if link > 0.5 else "a shared pulse links two qubits",
                ha="center", fontsize=12.5, fontweight="bold" if link > 0.5 else "normal", color=NAVY)
        frames.append(to_frame(fig))
    save_gif(frames, "gif_microwave.gif", ms=90, hold_last=10)


if __name__ == "__main__":
    import sys
    for fn in (gif_classical_quantum, gif_superposition, gif_entanglement, gif_interference, gif_microwave):
        fn()
        print(fn.__name__, "ok", flush=True)


# ------------------------------------------------------------------ 6. CNOT
def gif_cnot():
    """CNOT as an 'if' between two qubits: cycle through the 4 inputs; B flips only when A is 1."""
    frames = []
    cases = ["00", "01", "10", "11"]
    for case in cases:
        a, bb = case
        out_b = ("1" if bb == "0" else "0") if a == "1" else bb
        for k in range(16):
            fig, ax = new_fig()
            tag(ax, 8, 8.1, "CNOT GATE", ORANGE)
            ax.text(1.3, 5.9, "A", fontsize=18, fontweight="bold", color=NAVY, va="center")
            ax.text(1.3, 3.4, "B", fontsize=18, fontweight="bold", color=NAVY, va="center")
            ax.text(2.4, 7.0, "in", ha="center", fontsize=12, color=NAVY)
            ax.text(13.6, 7.0, "out", ha="center", fontsize=12, color=NAVY)
            for y in (5.9, 3.4):
                ax.plot([3.1, 12.9], [y, y], color=NAVY, lw=3)
            ax.plot([8, 8], [5.9, 3.4 - 0.55], color=NAVY, lw=3)
            ax.add_patch(Circle((8, 5.9), 0.28, fc=NAVY, ec=NAVY, zorder=4))
            ax.add_patch(Circle((8, 3.4), 0.55, fc="white", ec=NAVY, lw=3, zorder=4))
            ax.plot([7.45, 8.55], [3.4, 3.4], color=NAVY, lw=3, zorder=5)
            ax.plot([8, 8], [2.85, 3.95], color=NAVY, lw=3, zorder=5)
            ax.text(8, 6.7, "control", ha="center", fontsize=11, color=NAVY)
            ax.text(8, 2.3, "target: flipped if A = 1", ha="center", fontsize=11, color=NAVY)
            def box(x, y, v, col):
                ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.45), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.15",
                                            fc=col, ec=NAVY, lw=2, zorder=6))
                ax.text(x, y, v, ha="center", va="center", fontsize=18, fontweight="bold", color=NAVY, zorder=7)
            box(2.4, 5.9, a, GREEN if a == "1" else "white")
            box(2.4, 3.4, bb, "white")
            prog = min(k / 7, 1)                       # travelling dots along the wires
            px = 3.1 + prog * (12.9 - 3.1)
            if k < 8:
                ax.add_patch(Circle((px, 5.9), 0.16, fc=TEAL, ec="none", zorder=6))
                ax.add_patch(Circle((px, 3.4), 0.16, fc=TEAL, ec="none", zorder=6))
            if k >= 8:
                flipped = out_b != bb
                box(13.6, 5.9, a, GREEN if a == "1" else "white")
                box(13.6, 3.4, out_b, ORANGE if flipped else "white")
                msg = "A is 1  →  B is flipped" if flipped else "A is 0  →  B is left alone"
                ax.text(8, 1.05, f"{case}  →  {a}{out_b}:   {msg}", ha="center", fontsize=15, fontweight="bold",
                        color=RED if flipped else NAVY)
            frames.append(to_frame(fig))
    save_gif(frames, "gif_cnot.gif", ms=110)
