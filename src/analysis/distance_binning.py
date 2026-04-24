from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.dependency_alignment import AlignedDependency
from src.config import AnalysisConfig


# ---------------------------------------------------------------------------
# Bin assignment
# ---------------------------------------------------------------------------

BinKey = Tuple[int, int]   # (min_dist, max_dist)


def assign_bin(
    distance:  int,
    bins:      List[BinKey],
) -> Optional[BinKey]:
    for (lo, hi) in bins:
        if lo <= distance <= hi:
            return (lo, hi)
    return None


def bin_dependencies(
    deps: List[AlignedDependency],
    bins: List[BinKey],
) -> Dict[BinKey, List[AlignedDependency]]:
    result: Dict[BinKey, List[AlignedDependency]] = {b: [] for b in bins}
    for dep in deps:
        key = assign_bin(dep.distance, bins)
        if key is not None:
            result[key].append(dep)
    return result


# ---------------------------------------------------------------------------
# Distance statistics
# ---------------------------------------------------------------------------

@dataclass
class DistanceBinStats:
    bin_key:       BinKey
    n_arcs:        int
    mean_distance: float
    das_matrix:    torch.Tensor

    @property
    def label(self) -> str:
        lo, hi = self.bin_key
        if hi >= 9999:
            return f"{lo}+"
        return f"{lo}–{hi}"


def compute_distance_bin_stats(
    deps:       List[AlignedDependency],
    bins:       List[BinKey],
    num_layers: int,
    num_heads:  int,
) -> Dict[BinKey, DistanceBinStats]:
    from src.metrics.dependency_metrics import compute_das_matrix

    binned  = bin_dependencies(deps, bins)
    results: Dict[BinKey, DistanceBinStats] = {}

    for bin_key, bin_deps in binned.items():
        n = len(bin_deps)
        mean_dist = (
            sum(d.distance for d in bin_deps) / n if n > 0 else 0.0
        )
        das_mat = compute_das_matrix(bin_deps, num_layers, num_heads)
        results[bin_key] = DistanceBinStats(
            bin_key       = bin_key,
            n_arcs        = n,
            mean_distance = mean_dist,
            das_matrix    = das_mat,
        )

    return results


def bin_label(bin_key: BinKey) -> str:
    lo, hi = bin_key
    return f"{lo}+" if hi >= 9999 else f"{lo}–{hi}"