"""One look for every figure, and the small drawing helpers that several figures share."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a929b"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False, "figure.constrained_layout.use": True, "savefig.dpi": 220, "lines.linewidth": 1.8})


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    print("figure", name)


def dots(ax, rows, chance=None, unit=100, label="Balanced accuracy (%)"):
    """Point and 95% interval per row: rows are (name, value, (low, high) or None, colour)."""
    for i, (name, v, limits, colour) in enumerate(rows):
        lo, hi = limits or (v, v)
        ax.plot([unit * lo, unit * hi], [i, i], color=colour, lw=2, solid_capstyle="round")
        ax.plot(unit * v, i, "o", ms=8, color=colour, mec="white", mew=1.2)
        ax.text(unit * hi + (1 if limits else 2.2), i, f"{unit * v:.1f}" + ("" if limits else " (no interval possible)"), va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(label)
    if chance is not None:
        ax.axvline(unit * chance, color=SOFT, ls=(0, (4, 3)), lw=1.2)
        ax.set_ylim(len(rows) + 0.1, -0.6)
        ax.text(unit * chance + 1, len(rows) - 0.25, f"chance {unit * chance:.1f}", va="center", fontsize=8, color=SOFT)


def matrix(ax, m, names, title, cmap="Blues", counts=True):
    """Confusion matrix as row percentages: rows are the truth."""
    import numpy as np
    m = np.asarray(m, float)
    share = m / np.maximum(m.sum(1, keepdims=True), 1e-9)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(m)):
        for j in range(len(m)):
            ax.text(j, i, f"{100 * share[i, j]:.0f}" + (f"\n({m[i, j]:.0f})" if counts else ""), ha="center", va="center",
                    fontsize=8, color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(m)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(m)), names)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.grid(False)
    ax.spines[:].set_visible(False)


def flow(ax, boxes, arrows, width=1.0, fontsize=8.5):
    """Boxes {key: (x, y, w, h, text, colour)} joined by arrows [(from, to)] on a 100 x 100 canvas."""
    ax.set(xlim=(0, 100 * width), ylim=(0, 100))
    ax.axis("off")
    for x, y, w, h, text, colour in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=colour, ec="#9aa5b1", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.35)
    for a, b in arrows:
        (x1, y1, w1, h1, *_), (x2, y2, w2, h2, *_) = boxes[a], boxes[b]
        if x2 >= x1 + w1:
            p, q = (x1 + w1, y1 + h1 / 2), (x2, y2 + h2 / 2)
        elif y2 + h2 <= y1:
            p, q = (x1 + w1 / 2, y1), (x2 + w2 / 2, y2 + h2)
        else:
            p, q = (x1 + w1 / 2, y1 + h1), (x2 + w2 / 2, y2)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color="#5b6670", shrinkA=1, shrinkB=1))
