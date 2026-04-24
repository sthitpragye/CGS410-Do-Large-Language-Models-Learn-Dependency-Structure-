from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.dependency_alignment import AlignedDependency
from src.alignment.tokenizer_alignment import TokenizerAlignment
from src.config import PLOTS_DIR
from src.preprocessing.ud_parser import Sentence


# ---------------------------------------------------------------------------
# Save helper (re-exported from heatmap for convenience)
# ---------------------------------------------------------------------------

def save_figure(fig, filename: str, dpi: int = 150):
    from src.visualization.heatmap import save_figure as _save
    return _save(fig, filename, dpi)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    return plt, mpatches, np


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _weight_to_rgba(weight: float, cmap_name: str = "Blues", alpha_scale: float = 1.0):
    """Map a [0,1] weight to an RGBA colour tuple."""
    import matplotlib.pyplot as plt
    cmap  = plt.get_cmap(cmap_name)
    rgba  = list(cmap(weight))
    rgba[3] = min(1.0, max(0.1, weight * alpha_scale))
    return tuple(rgba)


# ---------------------------------------------------------------------------
# 1. Attention arcs overlaid on dependency tree
# ---------------------------------------------------------------------------

def plot_attention_arcs(
    sentence:   Sentence,
    alignment:  TokenizerAlignment,
    layer:      int,
    head:       int,
    top_k:      int = 5,
    min_weight: float = 0.05,
    figsize:    Tuple[int, int] = (14, 5),
    title:      Optional[str] = None,
):
    
    plt, mpatches, np = _mpl()

    words     = sentence.words
    n_words   = len(words)
    word_attn = alignment.word_attn[layer, head]   # (n_words, n_words)

    # Word positions on x-axis
    x_pos = np.arange(n_words, dtype=float)

    fig, (ax_attn, ax_dep) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    # --- Top panel: attention arcs ---
    ax_attn.set_xlim(-0.5, n_words - 0.5)
    ax_attn.set_ylim(0, 1.2)
    ax_attn.set_xticks(x_pos)
    ax_attn.set_xticklabels(words, fontsize=9, rotation=30, ha="right")
    ax_attn.set_yticks([])
    ax_attn.set_ylabel("Attention", fontsize=9)
    ax_attn.spines["top"].set_visible(False)
    ax_attn.spines["right"].set_visible(False)
    ax_attn.spines["left"].set_visible(False)

    # Collect all (dep_i, head_j, weight) and take top_k
    pairs = []
    for i in range(n_words):
        for j in range(n_words):
            if i == j:
                continue
            w = float(word_attn[i, j].item())
            if w >= min_weight:
                pairs.append((i, j, w))
    pairs.sort(key=lambda x: x[2], reverse=True)
    pairs = pairs[:top_k]

    for dep_i, head_j, w in pairs:
        x1, x2  = x_pos[dep_i], x_pos[head_j]
        xm       = (x1 + x2) / 2
        height   = 0.15 + abs(x2 - x1) * 0.08
        color    = _weight_to_rgba(min(w * 2, 1.0), "Blues")

        # Bezier-style arc via a FancyArrowPatch
        import matplotlib.patches as mp
        arc = mp.FancyArrowPatch(
            posA=(x1, 0.05), posB=(x2, 0.05),
            connectionstyle=f"arc3,rad={-height:.2f}",
            arrowstyle="-|>",
            mutation_scale=10,
            color=color,
            linewidth=max(0.5, w * 3),
            alpha=max(0.2, w),
        )
        ax_attn.add_patch(arc)
        ax_attn.text(xm, height + 0.05, f"{w:.2f}",
                     ha="center", va="bottom", fontsize=7, color="gray")

    ax_attn.axhline(0.05, color="lightgray", linewidth=0.5)

    # --- Bottom panel: gold dependency tree ---
    _draw_dep_tree(ax_dep, words, sentence, x_pos)

    _title = title or (
        f"{sentence.sent_id[:40]}  |  Layer {layer}  Head {head}"
    )
    fig.suptitle(_title, fontsize=11, y=1.01)
    plt.tight_layout()
    return fig


def _draw_dep_tree(ax, words, sentence, x_pos):
    
    import numpy as np
    import matplotlib.patches as mp

    n_words = len(words)
    ax.set_xlim(-0.5, n_words - 0.5)
    ax.set_ylim(-1.2, 0.1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(words, fontsize=9, rotation=30, ha="right")
    ax.set_yticks([])
    ax.set_ylabel("Gold deps", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.axhline(-0.05, color="lightgray", linewidth=0.5)

    for token in sentence.tokens:
        if token.head <= 0:
            continue
        dep_i  = token.idx - 1
        head_j = token.head - 1
        if dep_i >= n_words or head_j >= n_words:
            continue

        x1, x2  = x_pos[dep_i], x_pos[head_j]
        height   = 0.12 + abs(x2 - x1) * 0.07
        xm       = (x1 + x2) / 2

        arc = mp.FancyArrowPatch(
            posA=(x1, -0.05), posB=(x2, -0.05),
            connectionstyle=f"arc3,rad={height:.2f}",
            arrowstyle="-|>",
            mutation_scale=8,
            color="steelblue",
            linewidth=1.0,
            alpha=0.7,
        )
        ax.add_patch(arc)
        ax.text(xm, -(height + 0.05), token.deprel,
                ha="center", va="top", fontsize=7, color="steelblue")


# ---------------------------------------------------------------------------
# 2. Gold dependency tree only
# ---------------------------------------------------------------------------

def plot_dependency_tree(
    sentence: Sentence,
    figsize:  Tuple[int, int] = (14, 3),
    title:    Optional[str] = None,
):
    
    plt, _, np = _mpl()

    words = sentence.words
    x_pos = np.arange(len(words), dtype=float)

    fig, ax = plt.subplots(figsize=figsize)
    _draw_dep_tree(ax, words, sentence, x_pos)

    ax.set_title(title or sentence.sent_id, fontsize=10)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Grid of attention arc plots — one per head for a given layer
# ---------------------------------------------------------------------------

def plot_head_attention_grid(
    sentence:  Sentence,
    alignment: TokenizerAlignment,
    layer:     int,
    top_k:     int = 4,
    cols:      int = 4,
    figsize:   Optional[Tuple[int, int]] = None,
):
    
    plt, mpatches, np = _mpl()

    num_heads = alignment.word_attn.shape[1]
    rows      = (num_heads + cols - 1) // cols
    words     = sentence.words
    n_words   = len(words)
    x_pos     = np.arange(n_words, dtype=float)

    if figsize is None:
        figsize = (cols * 4, rows * 2.5)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for h in range(num_heads):
        ax        = axes[h]
        word_attn = alignment.word_attn[layer, h]

        ax.set_xlim(-0.5, n_words - 0.5)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(words, fontsize=6, rotation=45, ha="right")
        ax.set_yticks([])
        ax.set_title(f"H{h}", fontsize=9, pad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.axhline(0.02, color="lightgray", linewidth=0.5)

        pairs = []
        for i in range(n_words):
            for j in range(n_words):
                if i == j:
                    continue
                w = float(word_attn[i, j].item())
                if w > 0.01:
                    pairs.append((i, j, w))
        pairs.sort(key=lambda x: x[2], reverse=True)

        import matplotlib.patches as mp
        for dep_i, head_j, w in pairs[:top_k]:
            x1, x2 = x_pos[dep_i], x_pos[head_j]
            height  = 0.1 + abs(x2 - x1) * 0.06
            color   = _weight_to_rgba(min(w * 2, 1.0), "Reds")
            arc = mp.FancyArrowPatch(
                posA=(x1, 0.02), posB=(x2, 0.02),
                connectionstyle=f"arc3,rad={-height:.2f}",
                arrowstyle="-|>",
                mutation_scale=7,
                color=color,
                linewidth=max(0.4, w * 2.5),
                alpha=max(0.2, w),
            )
            ax.add_patch(arc)

    for h in range(num_heads, len(axes)):
        axes[h].set_visible(False)

    fig.suptitle(
        f"Attention arcs — Layer {layer}  |  {sentence.sent_id[:50]}",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    return fig