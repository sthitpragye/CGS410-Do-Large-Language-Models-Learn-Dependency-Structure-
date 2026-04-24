from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from src.analysis.distance_analysis import DistanceAnalysisResult, DistanceCurve
from src.analysis.distance_binning import BinKey, bin_label
from src.config import PLOTS_DIR


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    return plt, np


def save_figure(fig, filename: str, dpi: int = 150):
    from src.visualization.heatmap import save_figure as _save
    return _save(fig, filename, dpi)


# ---------------------------------------------------------------------------
# 1. Mean DAS vs distance — averaged over selected heads
# ---------------------------------------------------------------------------

def plot_das_vs_distance(
    result:         DistanceAnalysisResult,
    layer_head_pairs: Optional[List[Tuple[int, int]]] = None,
    figsize:        Tuple[int, int] = (9, 5),
    title:          str = "DAS vs Dependency Distance",
    show_counts:    bool = True,
):
    
    plt, np = _mpl()

    bins   = result.bins
    labels = [bin_label(b) for b in bins]
    counts = [result.bin_stats[b].n_arcs for b in bins]

    fig, ax = plt.subplots(figsize=figsize)

    if layer_head_pairs is None:
        # Mean over all heads
        all_curves = list(result.curves.values())
        mean_das   = [
            sum(c.das_values[i] for c in all_curves) / len(all_curves)
            for i in range(len(bins))
        ]
        ax.plot(labels, mean_das, marker="o", linewidth=2,
                color="steelblue", label="Mean (all heads)")
        ax.fill_between(
            labels,
            [min(c.das_values[i] for c in all_curves) for i in range(len(bins))],
            [max(c.das_values[i] for c in all_curves) for i in range(len(bins))],
            alpha=0.15, color="steelblue", label="Min–Max range",
        )
    else:
        colors = plt.cm.tab10.colors
        for ci, (l, h) in enumerate(layer_head_pairs):
            curve = result.curve_for(l, h)
            ax.plot(
                labels, curve.das_values,
                marker="o", linewidth=1.8,
                color=colors[ci % len(colors)],
                label=f"L{l} H{h}",
            )

    if show_counts:
        y_bot = ax.get_ylim()[0]
        for i, (lbl, cnt) in enumerate(zip(labels, counts)):
            ax.annotate(
                f"n={cnt}", xy=(i, y_bot),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8, color="gray",
            )

    ax.set_xlabel("Dependency Distance Bin", fontsize=11)
    ax.set_ylabel("DAS", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Per-head DAS curves — grid layout
# ---------------------------------------------------------------------------

def plot_das_vs_distance_grid(
    result:     DistanceAnalysisResult,
    num_layers: int,
    num_heads:  int,
    cols:       int = 4,
    figsize:    Optional[Tuple[int, int]] = None,
    ylim:       Tuple[float, float] = (0.0, 1.0),
):
    
    plt, np = _mpl()

    bins    = result.bins
    labels  = [bin_label(b) for b in bins]
    n_plots = num_layers * num_heads
    rows    = (n_plots + cols - 1) // cols

    if figsize is None:
        figsize = (cols * 3.0, rows * 2.2)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharey=True)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    colors = plt.cm.tab10.colors
    idx    = 0
    for l in range(num_layers):
        for h in range(num_heads):
            ax    = axes[idx]
            curve = result.curve_for(l, h)
            color = colors[l % len(colors)]

            ax.plot(labels, curve.das_values, marker="o",
                    linewidth=1.5, markersize=4, color=color)
            ax.set_title(f"L{l} H{h}", fontsize=8, pad=3)
            ax.set_ylim(ylim)
            ax.tick_params(axis="x", labelsize=6, rotation=30)
            ax.tick_params(axis="y", labelsize=6)
            ax.grid(axis="y", alpha=0.2)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            idx += 1

    for i in range(idx, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("DAS vs Distance — All Heads", fontsize=12, y=1.01)
    # Shared axis labels
    fig.text(0.5, -0.01, "Distance Bin", ha="center", fontsize=10)
    fig.text(-0.01, 0.5, "DAS", va="center", rotation="vertical", fontsize=10)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Arc count bar chart per distance bin
# ---------------------------------------------------------------------------

def plot_distance_bin_counts(
    result:   DistanceAnalysisResult,
    figsize:  Tuple[int, int] = (8, 4),
    color:    str = "steelblue",
    title:    str = "Arc Count per Distance Bin",
):
    
    plt, np = _mpl()

    bins   = result.bins
    labels = [bin_label(b) for b in bins]
    counts = [result.bin_stats[b].n_arcs for b in bins]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(labels, counts, color=color, alpha=0.8, edgecolor="white")

    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(cnt),
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_xlabel("Distance Bin", fontsize=11)
    ax.set_ylabel("Number of Arcs", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Overlay comparison — multiple heads or models
# ---------------------------------------------------------------------------

def plot_distance_comparison(
    curves:  Dict[str, List[float]],
    bins:    List[BinKey],
    figsize: Tuple[int, int] = (9, 5),
    title:   str = "DAS vs Distance — Comparison",
    ylim:    Optional[Tuple[float, float]] = None,
):
    
    plt, np = _mpl()

    labels = [bin_label(b) for b in bins]
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=figsize)

    for ci, (curve_label, das_values) in enumerate(curves.items()):
        ax.plot(
            labels, das_values,
            marker="o", linewidth=2,
            color=colors[ci % len(colors)],
            label=curve_label,
        )

    ax.set_xlabel("Dependency Distance Bin", fontsize=11)
    ax.set_ylabel("DAS", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if ylim:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    return fig