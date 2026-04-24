from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "font.family":       "sans-serif",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

TARGET_RELATIONS = ["nsubj", "obj", "amod", "advmod", "det"]
BIN_ORDER        = ["1-2", "3-5", "6-10", "11-9999"]
BIN_LABELS       = ["1-2", "3-5", "6-10", "11+"]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT        = Path(__file__).parent
RESULTS_DIR = ROOT / "outputs" / "results"
PLOTS_DIR   = ROOT / "outputs" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_das_matrix(experiment: str) -> torch.Tensor:
    path = RESULTS_DIR / f"{experiment}_das.csv"
    df   = pd.read_csv(path)
    nl   = df["layer"].max() + 1
    nh   = df["head"].max() + 1
    mat  = torch.zeros(nl, nh)
    for _, row in df.iterrows():
        mat[int(row["layer"]), int(row["head"])] = float(row["das"])
    return mat


def load_by_relation(experiment: str) -> dict[str, torch.Tensor]:
    path = RESULTS_DIR / f"{experiment}_by_rel.csv"
    df   = pd.read_csv(path)
    nl   = df["layer"].max() + 1
    nh   = df["head"].max() + 1
    out  = {}
    for rel, grp in df.groupby("prefix"):
        mat = torch.zeros(nl, nh)
        for _, row in grp.iterrows():
            mat[int(row["layer"]), int(row["head"])] = float(row["das"])
        out[str(rel)] = mat
    return out


def load_by_distance(experiment: str) -> dict[str, torch.Tensor]:
    path = RESULTS_DIR / f"{experiment}_by_dist.csv"
    df   = pd.read_csv(path)
    nl   = df["layer"].max() + 1
    nh   = df["head"].max() + 1
    out  = {}
    for bin_label, grp in df.groupby("prefix"):
        mat = torch.zeros(nl, nh)
        for _, row in grp.iterrows():
            mat[int(row["layer"]), int(row["head"])] = float(row["das"])
        out[str(bin_label)] = mat
    return out


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save(fig, filename: str):
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved -> {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Corpus DAS heatmap
# ---------------------------------------------------------------------------

def plot_das_heatmap(das_matrix: torch.Tensor, experiment: str):
    data   = das_matrix.numpy()
    nl, nh = data.shape
    vmax   = max(float(data.max()), 0.3)

    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(
        data, ax=ax,
        vmin=0.0, vmax=vmax,
        annot=True, fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.5, linecolor="white",
        annot_kws={"size": 8},
        cbar_kws={"label": "DAS", "shrink": 0.8},
        xticklabels=[f"H{h}" for h in range(nh)],
        yticklabels=[f"L{l}" for l in range(nl)],
    )
    ax.set_title(f"Corpus DAS - All Relations\n{experiment}", fontsize=14, pad=14)
    ax.set_xlabel("Attention Head", fontsize=12)
    ax.set_ylabel("Layer", fontsize=12)
    ax.tick_params(axis="both", labelsize=9)

    # Box top-3 cells
    flat = data.flatten()
    top3 = np.argsort(flat)[-3:][::-1]
    for idx in top3:
        l, h = divmod(idx, nh)
        ax.add_patch(plt.Rectangle((h, l), 1, 1, fill=False,
                                   edgecolor="black", lw=2))

    plt.tight_layout()
    save(fig, f"{experiment}_das_heatmap.png")


# ---------------------------------------------------------------------------
# 2. Per-relation heatmaps - target relations only
# ---------------------------------------------------------------------------

def plot_relation_heatmaps(by_rel: dict[str, torch.Tensor], experiment: str):
    relations = [r for r in TARGET_RELATIONS if r in by_rel]
    if not relations:
        relations = sorted(by_rel.keys())[:9]

    cols   = 3
    rows   = (len(relations) + cols - 1) // cols
    nl, nh = next(iter(by_rel.values())).shape
    vmax   = max(max(v.max().item() for v in by_rel.values()), 0.3)

    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 5.5, rows * 4.5),
                             squeeze=False)

    for idx, rel in enumerate(relations):
        r, c = divmod(idx, cols)
        ax   = axes[r][c]
        data = by_rel[rel].numpy()

        sns.heatmap(
            data, ax=ax,
            vmin=0.0, vmax=vmax,
            annot=True, fmt=".2f",
            cmap="YlOrRd",
            linewidths=0.4, linecolor="white",
            annot_kws={"size": 7},
            cbar=False,
            xticklabels=[f"H{h}" for h in range(nh)],
            yticklabels=[f"L{l}" for l in range(nl)],
        )
        best = np.unravel_index(data.argmax(), data.shape)
        ax.add_patch(plt.Rectangle(
            (best[1], best[0]), 1, 1,
            fill=False, edgecolor="black", lw=2
        ))
        ax.set_title(
            f"{rel}  (best: L{best[0]}H{best[1]} = {data.max():.2f})",
            fontsize=11, pad=6
        )
        ax.set_xlabel("Head", fontsize=8)
        ax.set_ylabel("Layer", fontsize=8)
        ax.tick_params(labelsize=7)

    for idx in range(len(relations), rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].set_visible(False)

    sm = mpl.cm.ScalarMappable(cmap="YlOrRd",
                               norm=mpl.colors.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    fig.colorbar(sm, ax=axes, shrink=0.5, label="DAS", pad=0.02)
    fig.suptitle(f"DAS by Dependency Relation - {experiment}",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    save(fig, f"{experiment}_by_relation_heatmap.png")


# ---------------------------------------------------------------------------
# 3. DAS vs distance - properly ordered bins
# ---------------------------------------------------------------------------

def plot_das_vs_distance(by_dist: dict[str, torch.Tensor], experiment: str):
    ordered_keys   = [b for b in BIN_ORDER if b in by_dist]
    ordered_labels = [BIN_LABELS[BIN_ORDER.index(k)] for k in ordered_keys]

    all_das  = [by_dist[k].numpy() for k in ordered_keys]
    mean_das = [m.mean() for m in all_das]
    min_das  = [m.min()  for m in all_das]
    max_das  = [m.max()  for m in all_das]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ordered_labels, mean_das, marker="o", linewidth=2.5,
            markersize=8, color="steelblue", label="Mean DAS (all heads)", zorder=3)
    ax.fill_between(ordered_labels, min_das, max_das,
                    alpha=0.15, color="steelblue", label="Min-Max range")

    for lbl, val in zip(ordered_labels, mean_das):
        ax.annotate(f"{val:.3f}", (lbl, val),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color="steelblue", fontweight="bold")

    ax.set_xlabel("Dependency Distance Bin", fontsize=12)
    ax.set_ylabel("DAS", fontsize=12)
    ax.set_title(f"DAS vs Dependency Distance\n{experiment}", fontsize=13, pad=12)
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    save(fig, f"{experiment}_das_vs_distance.png")


# ---------------------------------------------------------------------------
# 4. Best heads per target relation - clean bar chart
# ---------------------------------------------------------------------------

def plot_best_heads(by_rel: dict[str, torch.Tensor], experiment: str):
    relations = [r for r in TARGET_RELATIONS if r in by_rel]
    if not relations:
        relations = sorted(by_rel.keys())

    best_das = []
    best_lh  = []
    palette  = sns.color_palette("Blues_d", len(relations))

    for rel in relations:
        mat  = by_rel[rel].numpy()
        idx  = np.unravel_index(mat.argmax(), mat.shape)
        best_das.append(mat[idx])
        best_lh.append(f"L{idx[0]}H{idx[1]}")

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(relations, best_das, color=palette,
                  edgecolor="white", width=0.5, zorder=3)

    for bar, lh, das in zip(bars, best_lh, best_das):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{lh}\n{das:.2f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_xlabel("Dependency Relation", fontsize=12)
    ax.set_ylabel("Best DAS", fontsize=12)
    ax.set_title(f"Best Attention Head per Target Relation\n{experiment}",
                 fontsize=13, pad=12)
    ax.set_ylim(0, min(1.15, max(best_das) * 1.3))
    ax.tick_params(axis="x", labelsize=12)
    ax.grid(axis="y", alpha=0.4, zorder=0)
    plt.tight_layout()
    save(fig, f"{experiment}_best_heads.png")


# ---------------------------------------------------------------------------
# 5. BERT vs GPT-2 comparison heatmap
# ---------------------------------------------------------------------------

def plot_comparison(matrices: dict[str, torch.Tensor]):
    labels = list(matrices.keys())
    n      = len(labels)
    vmax   = max(max(v.max().item() for v in matrices.values()), 0.3)

    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, label in zip(axes, labels):
        data   = matrices[label].numpy()
        nl, nh = data.shape
        sns.heatmap(
            data, ax=ax,
            vmin=0.0, vmax=vmax,
            annot=True, fmt=".2f",
            cmap="YlOrRd",
            linewidths=0.4, linecolor="white",
            annot_kws={"size": 8},
            cbar=False,
            xticklabels=[f"H{h}" for h in range(nh)],
            yticklabels=[f"L{l}" for l in range(nl)],
        )
        best = np.unravel_index(data.argmax(), data.shape)
        ax.add_patch(plt.Rectangle((best[1], best[0]), 1, 1,
                                   fill=False, edgecolor="black", lw=2.5))
        ax.set_title(label, fontsize=13, pad=10)
        ax.set_xlabel("Attention Head", fontsize=11)
        if ax is axes[0]:
            ax.set_ylabel("Layer", fontsize=11)
        ax.tick_params(labelsize=8)

    sm = mpl.cm.ScalarMappable(cmap="YlOrRd",
                               norm=mpl.colors.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    fig.colorbar(sm, ax=axes, shrink=0.6, label="DAS", pad=0.02)
    fig.suptitle("Corpus DAS Comparison: BERT vs GPT-2",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    save(fig, "comparison_das_heatmap.png")


# ---------------------------------------------------------------------------
# 6. Distance comparison - BERT vs GPT-2 overlaid
# ---------------------------------------------------------------------------

def plot_distance_comparison(all_by_dist: dict[str, dict[str, torch.Tensor]]):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = ["steelblue", "darkorange"]

    for (exp, by_dist), color in zip(all_by_dist.items(), colors):
        ordered_keys   = [b for b in BIN_ORDER if b in by_dist]
        ordered_labels = [BIN_LABELS[BIN_ORDER.index(k)] for k in ordered_keys]
        mean_das       = [by_dist[k].numpy().mean() for k in ordered_keys]

        ax.plot(ordered_labels, mean_das, marker="o", linewidth=2.5,
                markersize=8, color=color, label=exp)
        for lbl, val in zip(ordered_labels, mean_das):
            ax.annotate(f"{val:.3f}", (lbl, val),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8, color=color)

    ax.set_xlabel("Dependency Distance Bin", fontsize=12)
    ax.set_ylabel("Mean DAS", fontsize=12)
    ax.set_title("DAS vs Distance: BERT vs GPT-2", fontsize=13, pad=12)
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    save(fig, "comparison_das_vs_distance.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", nargs="+", required=True)
    args = parser.parse_args()

    all_by_dist = {}

    for exp in args.experiment:
        print(f"\n-- {exp} --")

        das     = load_das_matrix(exp)
        by_rel  = load_by_relation(exp)
        by_dist = load_by_distance(exp)
        all_by_dist[exp] = by_dist

        print("1. DAS heatmap")
        plot_das_heatmap(das, exp)

        print("2. Per-relation heatmaps")
        plot_relation_heatmaps(by_rel, exp)

        print("3. DAS vs distance")
        plot_das_vs_distance(by_dist, exp)

        print("4. Best heads per relation")
        plot_best_heads(by_rel, exp)

    if len(args.experiment) == 2:
        print("\n5. Comparison heatmap")
        matrices = {exp: load_das_matrix(exp) for exp in args.experiment}
        plot_comparison(matrices)

        print("6. Distance comparison")
        plot_distance_comparison(all_by_dist)

    print(f"\nAll plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()