from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from src.aggregation import AggregationSummary


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class HeadSpecialization:
    layer:           int
    head:            int
    best_relation:   str
    spec_score:      float
    das_by_relation: Dict[str, float]
    mean_das:        float


@dataclass
class SpecializationReport:
    specialization_matrix: torch.Tensor
    relations:             List[str]
    top_heads:             Dict[str, List[HeadSpecialization]]

    def top_k_for_relation(
        self,
        relation: str,
        k: int = 5,
    ) -> List[HeadSpecialization]:
        """Return the k most specialised heads for a relation."""
        heads = self.top_heads.get(relation, [])
        return heads[:k]


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def compute_head_specialization(
    summary:   AggregationSummary,
    threshold: float = 0.05,
    top_k:     int   = 10,
) -> SpecializationReport:
    num_layers = summary.num_layers
    num_heads  = summary.num_heads
    relations  = sorted(summary.das_by_relation.keys())
    num_rels   = len(relations)

    if num_rels == 0:
        return SpecializationReport(
            specialization_matrix = torch.zeros(num_layers, num_heads, 0),
            relations             = [],
            top_heads             = {},
        )

    # Build (num_layers, num_heads, num_relations) tensor of DAS values
    das_tensor = torch.zeros(num_layers, num_heads, num_rels)
    for r_idx, rel in enumerate(relations):
        mat = summary.das_by_relation[rel]   # (num_layers, num_heads)
        das_tensor[:, :, r_idx] = mat

    # Specialization = DAS(l,h,r) − mean_r DAS(l,h,r)
    mean_das = das_tensor.mean(dim=2, keepdim=True)   # (L, H, 1)
    spec_mat = das_tensor - mean_das                   # (L, H, R)

    # Build top_heads per relation
    top_heads: Dict[str, List[HeadSpecialization]] = {rel: [] for rel in relations}

    for l in range(num_layers):
        for h in range(num_heads):
            mean_val = float(das_tensor[l, h].mean().item())
            das_vals = {rel: float(das_tensor[l, h, r].item()) for r, rel in enumerate(relations)}

            for r_idx, rel in enumerate(relations):
                sc = float(spec_mat[l, h, r_idx].item())
                if sc >= threshold:
                    top_heads[rel].append(HeadSpecialization(
                        layer           = l,
                        head            = h,
                        best_relation   = rel,
                        spec_score      = sc,
                        das_by_relation = das_vals,
                        mean_das        = mean_val,
                    ))

    # Sort each relation's list by spec_score descending and trim to top_k
    for rel in relations:
        top_heads[rel].sort(key=lambda x: x.spec_score, reverse=True)
        top_heads[rel] = top_heads[rel][:top_k]

    return SpecializationReport(
        specialization_matrix = spec_mat,
        relations             = relations,
        top_heads             = top_heads,
    )


def print_specialization_report(report: SpecializationReport, top_k: int = 5) -> None:
    print("=" * 60)
    print("Head Specialization Report")
    print("=" * 60)
    for rel in report.relations:
        heads = report.top_k_for_relation(rel, k=top_k)
        if not heads:
            continue
        print(f"\n  {rel.upper()}")
        for h in heads:
            print(
                f"    Layer {h.layer:2d}  Head {h.head:2d}  "
                f"spec={h.spec_score:+.4f}  "
                f"DAS={h.das_by_relation[rel]:.4f}  "
                f"(mean={h.mean_das:.4f})"
            )