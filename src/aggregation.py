from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.dependency_alignment import AlignedDependency
from src.alignment_engine import SentenceAlignmentResult
from src.config import AnalysisConfig
from src.metrics.dependency_metrics import compute_das_matrix


# ---------------------------------------------------------------------------
# Summary container
# ---------------------------------------------------------------------------

@dataclass
class AggregationSummary:
    
    das_matrix:             torch.Tensor
    das_by_relation:        Dict[str, torch.Tensor]
    das_by_distance_bin:    Dict[Tuple[int, int], torch.Tensor]
    n_sentences:            int
    n_arcs:                 int
    n_arcs_by_relation:     Dict[str, int]
    n_arcs_by_distance_bin: Dict[Tuple[int, int], int]
    num_layers:             int
    num_heads:              int

    def to_dict(self) -> dict:
        """Serialisable dict (tensors → nested lists)."""
        def t(x):
            return x.tolist() if isinstance(x, torch.Tensor) else x

        return {
            "das_matrix":             t(self.das_matrix),
            "das_by_relation":        {k: t(v) for k, v in self.das_by_relation.items()},
            "das_by_distance_bin":    {str(k): t(v) for k, v in self.das_by_distance_bin.items()},
            "n_sentences":            self.n_sentences,
            "n_arcs":                 self.n_arcs,
            "n_arcs_by_relation":     self.n_arcs_by_relation,
            "n_arcs_by_distance_bin": {str(k): v for k, v in self.n_arcs_by_distance_bin.items()},
            "num_layers":             self.num_layers,
            "num_heads":              self.num_heads,
        }


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

class Aggregator:

    def __init__(
        self,
        num_layers: int,
        num_heads:  int,
        cfg:        AnalysisConfig,
    ):
        self.num_layers = num_layers
        self.num_heads  = num_heads
        self.cfg        = cfg

        self._all_deps:          List[AlignedDependency] = []
        self._n_sentences:       int = 0

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_sentence_results(
        self,
        results: List[SentenceAlignmentResult],
    ) -> None:
        
        for res in results:
            self._all_deps.extend(res.dependencies)
            self._n_sentences += 1

    def add_dependencies(self, deps: List[AlignedDependency]) -> None:
        """Add raw AlignedDependency objects directly."""
        self._all_deps.extend(deps)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def summarize(self) -> AggregationSummary:
        
        deps        = self._all_deps
        num_layers  = self.num_layers
        num_heads   = self.num_heads

        # --- Corpus DAS ---
        das_matrix = compute_das_matrix(deps, num_layers, num_heads)

        # --- By relation ---
        das_by_relation: Dict[str, torch.Tensor] = {}
        n_by_relation:   Dict[str, int]          = {}

        from tqdm import tqdm
        rel_groups = _group_by_relation(deps)
        for rel, rel_deps in tqdm(rel_groups.items(), desc="Aggregating by relation", unit="rel"):
            das_by_relation[rel] = compute_das_matrix(rel_deps, num_layers, num_heads)
            n_by_relation[rel]   = len(rel_deps)

        # --- By distance bin ---
        das_by_bin: Dict[Tuple[int, int], torch.Tensor] = {}
        n_by_bin:   Dict[Tuple[int, int], int]          = {}

        for (lo, hi) in tqdm(self.cfg.distance_bins, desc="Aggregating by distance bin", unit="bin"):
            bin_deps = [d for d in deps if lo <= d.distance <= hi]
            das_by_bin[(lo, hi)] = compute_das_matrix(bin_deps, num_layers, num_heads)
            n_by_bin[(lo, hi)]   = len(bin_deps)

        return AggregationSummary(
            das_matrix             = das_matrix,
            das_by_relation        = das_by_relation,
            das_by_distance_bin    = das_by_bin,
            n_sentences            = self._n_sentences,
            n_arcs                 = len(deps),
            n_arcs_by_relation     = n_by_relation,
            n_arcs_by_distance_bin = n_by_bin,
            num_layers             = num_layers,
            num_heads              = num_heads,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_arcs(self) -> int:
        return len(self._all_deps)

    @property
    def all_dependencies(self) -> List[AlignedDependency]:
        return list(self._all_deps)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _group_by_relation(
    deps: List[AlignedDependency],
) -> Dict[str, List[AlignedDependency]]:
    groups: Dict[str, List[AlignedDependency]] = defaultdict(list)
    for d in deps:
        groups[d.relation].append(d)
    return dict(groups)


def aggregate_from_results(
    results:    List[SentenceAlignmentResult],
    num_layers: int,
    num_heads:  int,
    cfg:        AnalysisConfig,
) -> AggregationSummary:
    
    agg = Aggregator(num_layers=num_layers, num_heads=num_heads, cfg=cfg)
    agg.add_sentence_results(results)
    return agg.summarize()