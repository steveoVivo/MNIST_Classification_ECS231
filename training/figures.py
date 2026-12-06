"""Figures for the report. Every image-shaped plot is 28x28, reshaped row-major."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
MUTED = "#c8c8c8"
# Diverging: blue (negative) <- neutral gray -> red (positive)
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#efefef", "#c4272a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _img(ax, v, cmap=DIVERGING, sym=True, title=None):
    lim = np.abs(v).max() if sym else None
    ax.imshow(v.reshape(28, 28), cmap=cmap, vmin=-lim if sym else None, vmax=lim)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=TEXT_2)


def components(comps, path, n=10):
    fig, axes = plt.subplots(1, n, figsize=(1.4 * n, 1.8))
    for i, ax in enumerate(axes):
        _img(ax, comps[i], title=f"PC {i + 1}")
    fig.suptitle("Top shared PCA components (red = more ink, blue = less ink)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def lda_weights(P, path, title):
    fig, axes = plt.subplots(1, P.shape[1], figsize=(1.4 * P.shape[1], 1.8))
    for i, ax in enumerate(axes):
        _img(ax, P[:, i], title=f"Dir {i + 1}")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def scatter_2d(Z_pca, Z_lda, y, path, per_digit=300, seed=0):
    """Small multiples: each panel highlights one digit against all the others in gray."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == d)[0], per_digit, replace=False) for d in range(10)])
    fig, axes = plt.subplots(4, 5, figsize=(11, 9))
    for row0, Z, name in [(0, Z_pca, "PCA (top 2 components)"), (2, Z_lda, "PCA + LDA (top 2 directions)")]:
        Zs, ys = Z[idx, :2], y[idx]
        for d in range(10):
            ax = axes[row0 + d // 5, d % 5]
            ax.scatter(Zs[ys != d, 0], Zs[ys != d, 1], s=3, c=MUTED, linewidths=0)
            ax.scatter(Zs[ys == d, 0], Zs[ys == d, 1], s=6, c=BLUE, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name}: digit {d}" if d == 0 else f"digit {d}", fontsize=9,
                         loc="left", color=TEXT if d == 0 else TEXT_2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def sweeps(sweep, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    panels = [
        ("per_digit_pca", "Pure PCA: patterns per digit (m)", False),
        ("lda", "Pure LDA: nudge size (reg)", True),
        ("pca_lda", "PCA + LDA: patterns per digit (k)", False),
    ]
    for ax, (key, title, logx) in zip(axes, panels):
        xs, accs = zip(*sweep[key])
        ax.plot(xs, np.array(accs) * 100, color=BLUE, lw=2, marker="o", ms=5)
        if logx:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("validation accuracy (%)")
        ax.grid(axis="y", color=GRID)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def confusions(mats, path):
    fig, axes = plt.subplots(1, len(mats), figsize=(4.2 * len(mats), 4))
    for ax, (name, M) in zip(axes, mats.items()):
        R = M / M.sum(axis=1, keepdims=True)
        off = R.copy(); np.fill_diagonal(off, 0)
        ax.imshow(off, cmap=SEQUENTIAL, vmin=0)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{name}\n(mistakes only; darker = more often)", fontsize=10, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def explain_mistakes(model, X, y, path, n=5):
    """Exact pixel contributions for misclassified digits.

    For the closest-average rule, (distance to true digit) - (distance to predicted digit)
    is linear in the pixels:  2 * sum_i (x_i - mean_i) * [P (c_pred - c_true)]_i + constant.
    Each term in the sum is one pixel's contribution. Red pixels pushed the model
    toward the wrong answer; blue pixels pushed it toward the right one.

    NOTE: The model NEEDS to be an LDA-based model
    """
    pred = model.predict(X)
    # first mistake for each of several different true digits
    wrong = [np.where((pred != y) & (y == d))[0][0] for d in range(10)][:: max(1, 10 // n)][:n]
    fig, axes = plt.subplots(2, n, figsize=(1.9 * n, 4.2))
    for j, i in enumerate(wrong):
        t, p = y[i], pred[i]
        w = model.eigenvectors @ (model.centroids[p] - model.centroids[t])
        contrib = 2 * (X[i] - model.mean) * w
        _img(axes[0, j], X[i], cmap="gray", sym=False, title=f"true {t}, predicted {p}")
        _img(axes[1, j], contrib, title=f"why {p}, not {t}")
    fig.suptitle("Misread digits and the pixels responsible (red pushed toward the wrong label)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
