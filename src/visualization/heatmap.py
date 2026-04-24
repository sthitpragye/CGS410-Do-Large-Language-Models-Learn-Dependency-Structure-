"""
src/visualization/heatmap.py

Heatmap visualisations for attention-dependency alignment results.

Plots produced
--------------
1. plot_das_heatmap        — (layers × heads) DAS matrix for the full corpus
2. plot_relation_heatmaps  — one (layers × heads) DAS heatmap per relation
3. plot_specialization_map — (layers × heads) specialisation score for one relation
4. plot_das_comparison     — side-by-side DAS heatmaps for two models / relations

All functions return a matplotlib Figure so callers can save or display them.
Call save_figure() to write a figure to outputs/plots/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from src.config import PLOTS_DIR


# ---------------------------------------------------------------------------
# Lazy matplotlib import helper
# ---------------------------------------------------------------------------

def _mpl():
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend — safe in all envs
    import matplotlib.pyplot as plt
    import seaborn as sns
    return plt, sns


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_figure(fig, filename: str, dpi: int = 150) -> Path:
    """
    Save a matplotlib Figure to outputs/plots/.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    filename : str
        E.g. "bert_das_heatmap.png". Extension determines format.
    dpi : int

    Returns
    -------
    Path
    """
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"[Heatmap] Saved → {path}")
    return path


# ---------------------------------------------------------------------------
# 1. Corpus DAS heatmap
# ---------------------------------------------------------------------------

def plot_das_heatmap(
    das_matrix:  torch.Tensor,
    title:       str = "Corpus DAS — All Relations",
    vmin:        float = 0.0,
    vmax:        float = 1.0,
    annot:       bool = True,
    figsize:     Tuple[int, int] = (10, 6),
    cmap:        str = "YlOrRd",
):
    """
    Plot a (num_layers × num_heads) DAS heatmap.

    Parameters
    ----------
    das_matrix : torch.Tensor
        Shape (num_layers, num_heads).
    title : str
    vmin, vmax : float
        Colour scale range.
    annot : bool
        Annotate each cell with its DAS value.
    figsize : Tuple[int, int]
    cmap : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt, sns = _mpl()

    data = das_matrix.numpy()
    num_layers, num_heads = data.shape

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data,
        ax=ax,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        fmt=".2f" if annot else "",
        cmap=cmap,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "DAS", "shrink": 0.8},
        xticklabels=[str(h) for h in range(num_heads)],
        yticklabels=[str(l) for l in range(num_layers)],
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Head", fontsize=11)
    ax.set_ylabel("Layer", fontsize=11)
    ax.tick_params(axis="both", labelsize=8)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Per-relation DAS heatmaps
# ---------------------------------------------------------------------------

def plot_relation_heatmaps(
    das_by_relation: Dict[str, torch.Tensor],
    relations:       Optional[List[str]] = None,
    cols:            int = 3,
    vmin:            float = 0.0,
    vmax:            float = 1.0,
    annot:           bool = False,
    cmap:            str = "YlOrRd",
    cell_size:       Tuple[float, float] = (2.5, 1.8),
):
    """
    Plot one DAS heatmap per relation in a grid layout.

    Parameters
    ----------
    das_by_relation : Dict[str, torch.Tensor]
        Relation → (num_layers, num_heads) tensor.
    relations : List[str], optional
        Subset of relations to plot. Defaults to all.
    cols : int
        Number of columns in the grid.
    vmin, vmax : float
    annot : bool
    cmap : str
    cell_size : Tuple[float, float]
        (width, height) per cell in inches, used to scale figure size.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt, sns = _mpl()

    if relations is None:
        relations = sorted(das_by_relation.keys())
    relations = [r for r in relations if r in das_by_relation]

    if not relations:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No relations to plot", ha="center", va="center")
        return fig

    n      = len(relations)
    rows   = (n + cols - 1) // cols
    ex_mat = next(iter(das_by_relation.values()))
    nl, nh = ex_mat.shape

    fig_w = cols * (nh * cell_size[0] / max(nh, 1) + 1.0)
    fig_h = rows * (nl * cell_size[1] / max(nl, 1) + 1.2)
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, rel in enumerate(relations):
        ax   = axes[idx]
        data = das_by_relation[rel].numpy()
        sns.heatmap(
            data,
            ax=ax,
            vmin=vmin, vmax=vmax,
            annot=annot,
            fmt=".2f" if annot else "",
            cmap=cmap,
            linewidths=0.3,
            linecolor="white",
            cbar=False,
            xticklabels=(list(range(nh)) if nh <= 12 else False),
            yticklabels=(list(range(nl)) if nl <= 12 else False),
        )
        ax.set_title(rel, fontsize=10, pad=6)
        ax.set_xlabel("Head", fontsize=8)
        ax.set_ylabel("Layer", fontsize=8)
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for idx in range(len(relations), len(axes)):
        axes[idx].set_visible(False)

    # Shared colourbar on the right
    import matplotlib as mpl
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    fig.colorbar(sm, ax=axes[:n], shrink=0.6, label="DAS")

    fig.suptitle("DAS by Dependency Relation", fontsize=13, y=1.01)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Specialisation score heatmap
# ---------------------------------------------------------------------------

def plot_specialization_map(
    specialization_matrix: torch.Tensor,
    relation:              str,
    relations:             List[str],
    figsize:               Tuple[int, int] = (10, 6),
    cmap:                  str = "coolwarm",
):
    """
    Heatmap of specialisation scores for one relation across all heads.

    Specialisation score = DAS(l,h,r) − mean_r DAS(l,h,r).
    Positive = head attends to this relation more than average.
    Negative = head attends less than average.

    Parameters
    ----------
    specialization_matrix : torch.Tensor
        Shape (num_layers, num_heads, num_relations).
        From SpecializationReport.specialization_matrix.
    relation : str
        Which relation's slice to plot.
    relations : List[str]
        Ordered relation labels matching dim-2 of specialization_matrix.
    figsize : Tuple[int, int]
    cmap : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt, sns = _mpl()

    if relation not in relations:
        raise ValueError(f"Relation {relation!r} not in relations list.")

    r_idx = relations.index(relation)
    data  = specialization_matrix[:, :, r_idx].numpy()
    nl, nh = data.shape

    # Symmetric colour scale centred on 0
    abs_max = max(abs(data.min()), abs(data.max())) + 1e-6

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data,
        ax=ax,
        vmin=-abs_max, vmax=abs_max,
        annot=True, fmt=".2f",
        cmap=cmap,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Spec score (DAS − mean DAS)", "shrink": 0.8},
        xticklabels=list(range(nh)),
        yticklabels=list(range(nl)),
    )
    ax.set_title(f"Head Specialisation — {relation}", fontsize=13, pad=12)
    ax.set_xlabel("Head", fontsize=11)
    ax.set_ylabel("Layer", fontsize=11)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Side-by-side DAS comparison
# ---------------------------------------------------------------------------

def plot_das_comparison(
    matrices:  Dict[str, torch.Tensor],
    vmin:      float = 0.0,
    vmax:      float = 1.0,
    cmap:      str = "YlOrRd",
    figsize:   Optional[Tuple[int, int]] = None,
):
    
    plt, sns = _mpl()

    labels = list(matrices.keys())
    n      = len(labels)
    if n == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No matrices provided", ha="center", va="center")
        return fig

    if figsize is None:
        figsize = (5 * n, 5)

    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=True)
    if n == 1:
        axes = [axes]

    for ax, label in zip(axes, labels):
        data = matrices[label].numpy()
        nl, nh = data.shape
        sns.heatmap(
            data,
            ax=ax,
            vmin=vmin, vmax=vmax,
            annot=(nh <= 12 and nl <= 12),
            fmt=".2f",
            cmap=cmap,
            linewidths=0.4,
            linecolor="white",
            cbar=False,
            xticklabels=list(range(nh)),
            yticklabels=list(range(nl)),
        )
        ax.set_title(label, fontsize=12, pad=8)
        ax.set_xlabel("Head", fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel("Layer", fontsize=10)
        ax.tick_params(labelsize=8)

    import matplotlib as mpl
    sm = mpl.cm.ScalarMappable(
        cmap=cmap, norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    )
    sm.set_array([])
    fig.colorbar(sm, ax=axes, shrink=0.7, label="DAS")
    fig.suptitle("DAS Comparison", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig