"""Draw one or more confusion matrices, side by side, from cm_*.csv files.

Rows are the true class, columns the called class. Colour is read count on a log scale, one hue
from light to dark, so a single stray read stays visible next to a diagonal of thousands.
With --annotate every non-zero cell carries its count (for small matrices).

Usage: python bench/plot_confusion.py out.png "title A" a.csv ["title B" b.csv ...] [--annotate]
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def read(path):
    rows = list(csv.reader(open(path)))
    cols = rows[0][1:]
    names = [r[0] for r in rows[1:]]
    m = np.array([[int(v) for v in r[1:]] for r in rows[1:]])
    assert names == cols, path
    return names, m


def main(argv):
    annotate = "--annotate" in argv
    argv = [a for a in argv if a != "--annotate"]
    out, pairs = argv[0], list(zip(argv[1::2], argv[2::2]))
    mats = [(t,) + read(p) for t, p in pairs]
    vmax = max(m.max() for _, _, m in mats)
    n = len(mats[0][1])
    side = 6.5 if not annotate else 9.5
    fig, axes = plt.subplots(1, len(mats), figsize=(side * len(mats), side), squeeze=False)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    for ax, (title, names, m) in zip(axes[0], mats):
        shown = np.ma.masked_equal(m, 0)
        im = ax.imshow(shown, cmap=cmap, norm=LogNorm(vmin=0.4, vmax=vmax), interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("called", fontsize=9)
        ax.set_ylabel("true", fontsize=9)
        fs = 8 if n <= 30 else 4.5
        ax.set_xticks(range(n), names, rotation=90, fontsize=fs)
        ax.set_yticks(range(n), names, fontsize=fs)
        ax.set_xticks(np.arange(-0.5, n), minor=True)
        ax.set_yticks(np.arange(-0.5, n), minor=True)
        ax.grid(which="minor", color="#e6e6e6", linewidth=0.4)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_color("#999999")
        if annotate:
            for i, j in zip(*np.nonzero(m)):
                dark = m[i, j] > vmax ** 0.6
                ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else "#222222")
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, pad=0.02)
    cb.set_label("reads (log scale)", fontsize=9)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
