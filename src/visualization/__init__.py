from src.visualization.heatmap import (
    plot_das_heatmap,
    plot_relation_heatmaps,
    plot_specialization_map,
    plot_das_comparison,
    save_figure,
)

from src.visualization.attention_graph import (
    plot_attention_arcs,
    plot_dependency_tree,
    plot_head_attention_grid,
)

from src.visualization.distance_plots import (
    plot_das_vs_distance,
    plot_das_vs_distance_grid,
    plot_distance_bin_counts,
    plot_distance_comparison,
)

# ---------------------------------------------------------------------------
# Convenience: generate and save all standard plots for one experiment
# ---------------------------------------------------------------------------

def plot_all(
    summary,                        # AggregationSummary
    distance_result=None,           # DistanceAnalysisResult (optional)
    experiment_name: str = "experiment",
    relations=None,                 # List[str] to include in relation plots
    dpi: int = 150,
) -> dict:
    
    saved = {}

    # 1. Corpus DAS heatmap
    fig = plot_das_heatmap(
        summary.das_matrix,
        title=f"DAS — {experiment_name}",
    )
    saved["das_heatmap"] = save_figure(
        fig, f"{experiment_name}_das_heatmap.png", dpi=dpi
    )
    _close(fig)

    # 2. Per-relation heatmaps
    if summary.das_by_relation:
        fig = plot_relation_heatmaps(
            summary.das_by_relation,
            relations=relations,
        )
        saved["relation_heatmaps"] = save_figure(
            fig, f"{experiment_name}_relation_heatmaps.png", dpi=dpi
        )
        _close(fig)

    # 3. Distance plots (if distance analysis was run)
    if distance_result is not None:
        fig = plot_das_vs_distance(
            distance_result,
            title=f"DAS vs Distance — {experiment_name}",
        )
        saved["distance_curves"] = save_figure(
            fig, f"{experiment_name}_distance_curves.png", dpi=dpi
        )
        _close(fig)

        fig = plot_distance_bin_counts(
            distance_result,
            title=f"Arc Counts — {experiment_name}",
        )
        saved["distance_bin_counts"] = save_figure(
            fig, f"{experiment_name}_distance_bin_counts.png", dpi=dpi
        )
        _close(fig)

    return saved


def _close(fig):
    try:
        import matplotlib.pyplot as plt
        plt.close(fig)
    except Exception:
        pass


__all__ = [
    # heatmap
    "plot_das_heatmap",
    "plot_relation_heatmaps",
    "plot_specialization_map",
    "plot_das_comparison",
    "save_figure",
    # attention_graph
    "plot_attention_arcs",
    "plot_dependency_tree",
    "plot_head_attention_grid",
    # distance_plots
    "plot_das_vs_distance",
    "plot_das_vs_distance_grid",
    "plot_distance_bin_counts",
    "plot_distance_comparison",
    # convenience
    "plot_all",
]