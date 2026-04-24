from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from src.aggregation import AggregationSummary
from src.analysis.distance_binning import (
    BinKey,
    DistanceBinStats,
    bin_label,
    compute_distance_bin_stats,
)
from src.alignment.dependency_alignment import AlignedDependency
from src.config import AnalysisConfig


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class DistanceCurve:
    layer:      int
    head:       int
    bin_keys:   List[BinKey]
    das_values: List[float]
    n_arcs:     List[int]

    @property
    def bin_labels(self) -> List[str]:
        return [bin_label(b) for b in self.bin_keys]

    def peak_bin(self) -> BinKey:
        """Return the distance bin with the highest DAS."""
        idx = self.das_values.index(max(self.das_values))
        return self.bin_keys[idx]

    def is_short_range(self, short_bins: int = 1) -> bool:
        """
        True if the highest DAS is in one of the first `short_bins` bins.
        """
        peak_idx = self.das_values.index(max(self.das_values))
        return peak_idx < short_bins


@dataclass
class DistanceAnalysisResult:
    bin_stats: Dict[BinKey, DistanceBinStats]
    curves:    Dict[Tuple[int, int], DistanceCurve]
    bins:      List[BinKey]

    def curve_for(self, layer: int, head: int) -> DistanceCurve:
        return self.curves[(layer, head)]

    def short_range_heads(self, short_bins: int = 1) -> List[Tuple[int, int]]:
        """Return (layer, head) pairs that peak in the shortest distance bin."""
        return [
            lh for lh, curve in self.curves.items()
            if curve.is_short_range(short_bins=short_bins)
        ]

    def long_range_heads(self, short_bins: int = 1) -> List[Tuple[int, int]]:
        """Return (layer, head) pairs that peak in bins beyond short_bins."""
        return [
            lh for lh, curve in self.curves.items()
            if not curve.is_short_range(short_bins=short_bins)
        ]


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def analyse_distance(
    deps:       List[AlignedDependency],
    num_layers: int,
    num_heads:  int,
    cfg:        AnalysisConfig,
) -> DistanceAnalysisResult:
    bins = [tuple(b) for b in cfg.distance_bins]   # ensure tuple keys

    # Compute per-bin statistics
    bin_stats = compute_distance_bin_stats(deps, bins, num_layers, num_heads)

    # Build per-(layer, head) curves
    curves: Dict[Tuple[int, int], DistanceCurve] = {}

    for l in range(num_layers):
        for h in range(num_heads):
            das_values = []
            n_arcs_per_bin = []

            for b in bins:
                stats = bin_stats[b]
                das_val = float(stats.das_matrix[l, h].item()) if stats.n_arcs > 0 else 0.0
                das_values.append(das_val)
                n_arcs_per_bin.append(stats.n_arcs)

            curves[(l, h)] = DistanceCurve(
                layer      = l,
                head       = h,
                bin_keys   = list(bins),
                das_values = das_values,
                n_arcs     = n_arcs_per_bin,
            )

    return DistanceAnalysisResult(
        bin_stats = bin_stats,
        curves    = curves,
        bins      = list(bins),
    )


def das_vs_distance_matrix(
    result:     DistanceAnalysisResult,
    num_layers: int,
    num_heads:  int,
) -> torch.Tensor:
    num_bins = len(result.bins)
    out = torch.zeros(num_layers, num_heads, num_bins)
    for l in range(num_layers):
        for h in range(num_heads):
            curve = result.curve_for(l, h)
            for b_idx, val in enumerate(curve.das_values):
                out[l, h, b_idx] = val
    return out