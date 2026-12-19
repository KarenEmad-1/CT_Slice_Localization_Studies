import make_gifs as m, matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, Circle
W, H = 2.45, 1.45          # real size in inches, so font sizes are real points
FS = 7.5
def fig():
    f = plt.figure(figsize=(W, H), dpi=300); ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W * 10); ax.set_ylim(0, H * 10); ax.axis('off'); return f, ax
N = m.NAVY

# 1 similarity -------------------------------------------------------------
f, ax = fig()
new = (12.5, 7.0)
pts = [(2.5, 10.8, '12', 0.9), (4.0, 4.0, '15', 0.65), (8.5, 11.5, '14', 1.0),
       (17.0, 11.6, '40', 0.3), (21.5, 10.0, '71', 0.12), (20.0, 4.0, '64', 0.15)]
for x, y, lab, w in pts:
    ax.plot([new[0], x], [new[1], y], color=m.ORANGE, lw=0.6 + 3.2 * w, alpha=0.25 + 0.7 * w, solid_capstyle='round', zorder=1)
    ax.add_patch(Circle((x, y), 1.05, fc='white', ec=N, lw=1, zorder=2))
    ax.text(x, y, lab, ha='center', va='center', fontsize=6.5, color=N, zorder=3)
ax.add_patch(Circle(new, 1.35, fc=m.RED, ec=N, lw=1, zorder=4))
ax.text(*new, '?', ha='center', va='center', fontsize=9, fontweight='bold', color='white', zorder=5)
ax.text(new[0], 4.1, 'new slice', ha='center', fontsize=FS, fontweight='bold', color=m.RED)
ax.text(0.3, 13.5, 'training slices, known positions', fontsize=FS - 0.5, color=N)
ax.text(0.3, 0.6, 'thicker line = more alike → counts more', fontsize=FS - 0.5, color=N)
ax.text(12.5, 2.3, 'guess ≈ 13', ha='center', fontsize=FS, fontweight='bold', color=N)
f.savefig('m_similarity.png', transparent=True)

# 2 knobs ------------------------------------------------------------------
f, ax = fig()
ax.text(0.2, 13.4, '8 angles in', fontsize=FS, color=N)
for i in range(4):
    ax.annotate('', xy=(5.0, 5.6 + i * 1.8), xytext=(0.6, 5.6 + i * 1.8), arrowprops=dict(arrowstyle='-|>', color=N, lw=0.9))
ax.add_patch(FancyBboxPatch((5.4, 4.6), 9.6, 7.8, boxstyle='round,pad=0,rounding_size=0.8', fc=m.PANEL, ec=N, lw=1))
ax.text(10.2, 13.4, 'knobs', ha='center', fontsize=FS, color=N)
for (x, y, a) in [(7.4, 10.3, 40), (10.2, 10.3, 130), (13.0, 10.3, 80), (7.4, 6.8, 160), (10.2, 6.8, 20), (13.0, 6.8, 100)]:
    ax.add_patch(Circle((x, y), 1.15, fc='white', ec=N, lw=0.9)); r = np.radians(a)
    ax.plot([x, x + 0.95 * np.cos(r)], [y, y + 0.95 * np.sin(r)], color=m.RED, lw=1.6)
ax.annotate('', xy=(18.6, 8.5), xytext=(15.2, 8.5), arrowprops=dict(arrowstyle='-|>', color=N, lw=1))
ax.text(18.9, 9.6, 'guess', fontsize=FS, color=N, fontweight='bold')
ax.text(18.9, 7.4, '(position)', fontsize=FS - 1, color=N)
ax.annotate('', xy=(10.2, 4.4), xytext=(20.5, 6.6), arrowprops=dict(arrowstyle='-|>', color=m.RED, lw=1,
            connectionstyle='arc3,rad=-0.35', linestyle='--'))
ax.text(12.2, 0.6, 'training: guess vs true position\n→ turn the knobs to reduce the error', fontsize=FS - 1, color=m.RED, ha='center')
f.savefig('m_knobs.png', transparent=True)

# 3 trees ------------------------------------------------------------------
f, ax = fig()
def tree(x, y):
    for d in (-1, 1):
        ax.plot([x, x + d * 1.8], [y, y - 2.6], color=N, lw=0.9)
        for e in (-1, 1):
            ax.plot([x + d * 1.8, x + d * 1.8 + e * 0.9], [y - 2.6, y - 4.6], color=N, lw=0.8)
    for xx, yy in [(x, y), (x - 1.8, y - 2.6), (x + 1.8, y - 2.6)]:
        ax.add_patch(Circle((xx, yy), 0.62, fc=m.GREEN, ec=N, lw=0.8))
labs = ['tree 1:\nrough guess', 'tree 2:\nfixes its errors', 'tree 3:\nfixes the rest']
for i, x in enumerate([3.2, 10.6, 18.0]):
    tree(x, 11.4)
    ax.text(x, 3.6, labs[i], ha='center', va='center', fontsize=FS - 1, color=N)
    if i < 2:
        ax.text(x + 3.7, 9.6, '+', fontsize=11, fontweight='bold', color=N, ha='center', va='center')
ax.text(22.6, 9.6, '+…', fontsize=10, fontweight='bold', color=N, ha='center', va='center')
ax.text(12.2, 0.6, 'final guess = sum of all trees (200)', ha='center', fontsize=FS - 0.5, fontweight='bold', color=N)
f.savefig('m_trees.png', transparent=True)
