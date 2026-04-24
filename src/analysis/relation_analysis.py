from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from src.aggregation import AggregationSummary
from src.metrics.dependency_metrics import best_layer_head


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class RelationSummary:
    relation:   str
    n_arcs:     int
    das_matrix: torch.Tensor
    best_layer: int
    best_head:  int
    best_das:   float
    mean_das:   float

    def __repr__(self) -> str:
        return (
            f"RelationSummary({self.relation!r}, n={self.n_arcs}, "
            f"best=L{self.best_layer}H{self.best_head} DAS={self.best_das:.4f})"
        )


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def analyse_relations(
    summary: AggregationSummary,
    min_arcs: int = 10,
) -> Dict[str, RelationSummary]:
    results: Dict[str, RelationSummary] = {}

    for rel, das_mat in summary.das_by_relation.items():
        n_arcs = summary.n_arcs_by_relation.get(rel, 0)
        if n_arcs < min_arcs:
            continue

        best_l, best_h = best_layer_head(das_mat)
        best_das       = float(das_mat[best_l, best_h].item())
        mean_das       = float(das_mat.mean().item())

        results[rel] = RelationSummary(
            relation   = rel,
            n_arcs     = n_arcs,
            das_matrix = das_mat,
            best_layer = best_l,
            best_head  = best_h,
            best_das   = best_das,
            mean_das   = mean_das,
        )

    # Sort by best DAS descending
    return dict(sorted(results.items(), key=lambda kv: kv[1].best_das, reverse=True))


def rank_relations_by_das(
    summaries: Dict[str, RelationSummary],
) -> List[Tuple[str, float]]:
    return sorted(
        [(rel, s.best_das) for rel, s in summaries.items()],
        key=lambda x: x[1],
        reverse=True,
    )


def print_relation_ranking(summaries: Dict[str, RelationSummary]) -> None:
    print("=" * 55)
    print(f"{'Relation':<12} {'N arcs':>8} {'Best DAS':>10} {'Mean DAS':>10}  Best head")
    print("-" * 55)
    for rel, s in summaries.items():
        print(
            f"{rel:<12} {s.n_arcs:>8}   {s.best_das:>8.4f}   {s.mean_das:>8.4f}  "
            f"L{s.best_layer} H{s.best_head}"
        )
    print("=" * 55)