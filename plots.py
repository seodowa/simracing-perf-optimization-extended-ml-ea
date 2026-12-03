"""
Figures for Chapter IV. Every figure is drawn from a CSV that main.py also
saves, so the numbers can be checked or re-plotted in another tool.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

import config as cfg  # noqa: E402

# Colours: two categorical series, a single-hue sequential ramp and a
# two-hue diverging ramp with a neutral grey midpoint.
SERIES = {"coupled": "#2a78d6", "independent": "#eb6834"}
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#86b6ef", "#2a78d6", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("orange_grey_blue", ["#d95926", "#f0efec", "#2a78d6"])


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def k_selection(table, path):
    """Elbow curve and Silhouette coefficient for k = 2..8 (two panels, one axis each)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, column, title in ((axes[0], "inertia", "Elbow: within-cluster sum of squares"),
                              (axes[1], "silhouette", "Mean Silhouette coefficient")):
        ax.plot(table["k"], table[column], color=SERIES["coupled"], linewidth=2,
                marker="o", markersize=5)
        chosen = table[table["chosen"]]
        ax.plot(chosen["k"], chosen[column], "o", markersize=9, markerfacecolor="none",
                markeredgecolor=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("k", fontsize=9)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def importance_heatmap(table, path):
    """Normalized TreeSHAP importance of the selected KPIs in each microsector."""
    values = table.drop(columns=["ms", "ms_name"])
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * values.shape[1], 6.5))
    image = ax.imshow(values.to_numpy(), cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(values.shape[1]), values.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(table)), [f"{m}  {name}" for m, name in zip(table["ms"], table["ms_name"])],
                  fontsize=8)
    ax.set_title("Normalized importance per microsector (Eq. 3.2)", fontsize=10, loc="left")
    fig.colorbar(image, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def convergence(table, path):
    """Median best fitness per generation across seeds, with the IQR as a band."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for variant, part in table.groupby("variant"):
        color = SERIES[variant]
        ax.fill_between(part["generation"], part["q1"], part["q3"], color=color, alpha=0.18,
                        linewidth=0)
        ax.plot(part["generation"], part["median_best_fitness"], color=color, linewidth=2,
                label=variant)
        last = part.iloc[-1]
        ax.annotate(variant, (last["generation"], last["median_best_fitness"]),
                    xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK,
                    va="center")
    ax.set_xlabel("Generation", fontsize=9)
    ax.set_ylabel("Best fitness (own scale)", fontsize=9)
    ax.set_title("Best fitness per generation: median and IQR across seeds", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def target_heatmap(heat, changed, path):
    """
    Median target difference (coupled minus independent) divided by the
    Fast-lap IQR, microsectors by KPIs. Cells whose target changed after the
    Holm adjustment are marked with a dot.
    """
    values = heat.to_numpy(dtype=float)
    finite = np.abs(values[np.isfinite(values)])
    limit = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * values.shape[1], 6.5))
    image = ax.imshow(np.ma.masked_invalid(values), cmap=DIVERGING,
                      norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit), aspect="auto")
    rows, cols = np.nonzero(changed)
    ax.plot(cols, rows, "o", markersize=3, color=INK, linestyle="none")
    ax.set_xticks(range(values.shape[1]), heat.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(values.shape[0]),
                  [f"{m}  {cfg.MICROSECTOR_ORDER[m - 1]}" for m in heat.index], fontsize=8)
    ax.set_title("Coupled minus independent target / Fast-lap IQR\n"
                 "(dot = changed after Holm; blank = Fast-lap IQR is zero)",
                 fontsize=10, loc="left")
    fig.colorbar(image, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
