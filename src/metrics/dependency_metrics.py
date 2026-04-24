from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.dependency_alignment import AlignedDependency


# ---------------------------------------------------------------------------
# DAS — per arc
# ---------------------------------------------------------------------------

def das_for_arc(
    dep: AlignedDependency,
    word_attn: torch.Tensor,
    layer: int,
    head: int,
) -> float:
    
    n_words   = word_attn.shape[0]
    dep_row   = word_attn[dep.dep_idx]              # (n_words,)
    arc_score = float(dep.attn_weights[layer, head].item())

    # Mean attention from dep to all words except itself
    mask     = torch.ones(n_words, dtype=torch.bool)
    mask[dep.dep_idx] = False
    baseline = dep_row[mask].mean().item()

    return 1.0 if arc_score > baseline else 0.0


def das_for_sentence(
    deps: List[AlignedDependency],
    word_attn: torch.Tensor,
    layer: int,
    head: int,
) -> Optional[float]:
    
    if not deps:
        return None
    scores = [das_for_arc(d, word_attn, layer, head) for d in deps]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# DAS — corpus level
# ---------------------------------------------------------------------------

def compute_das_matrix(
    all_deps: List[AlignedDependency],
    num_layers: int,
    num_heads: int,
) -> torch.Tensor:
    
    das_matrix = torch.zeros(num_layers, num_heads)

    if not all_deps:
        return das_matrix

    # Collect per-(layer, head) scores
    scores: Dict[Tuple[int, int], List[float]] = {
        (l, h): [] for l in range(num_layers) for h in range(num_heads)
    }

    for dep in all_deps:
        n_layers, n_heads = dep.attn_weights.shape
        for l in range(min(n_layers, num_layers)):
            for h in range(min(n_heads, num_heads)):
                arc_weight = float(dep.attn_weights[l, h].item())
                scores[(l, h)].append(arc_weight)

    # Average
    for (l, h), vals in scores.items():
        if vals:
            das_matrix[l, h] = sum(vals) / len(vals)

    return das_matrix


def compute_das_by_relation(
    all_deps: List[AlignedDependency],
    num_layers: int,
    num_heads: int,
) -> Dict[str, torch.Tensor]:
    
    from src.alignment.dependency_alignment import group_by_relation
    groups = group_by_relation(all_deps)
    return {
        rel: compute_das_matrix(deps, num_layers, num_heads)
        for rel, deps in groups.items()
    }


# ---------------------------------------------------------------------------
# Max-DAS helpers used in analysis
# ---------------------------------------------------------------------------

def best_head_per_layer(das_matrix: torch.Tensor) -> torch.Tensor:
    
    return das_matrix.argmax(dim=1)


def best_layer_head(das_matrix: torch.Tensor) -> Tuple[int, int]:
    
    flat_idx = das_matrix.argmax().item()
    n_heads  = das_matrix.shape[1]
    layer    = int(flat_idx) // n_heads
    head     = int(flat_idx) % n_heads
    return layer, head


def random_baseline_das(
    all_deps: List[AlignedDependency],
    num_layers: int,
    num_heads: int,
    n_random: int = 50,
    seed: int = 42,
) -> float:
    
    import random
    rng = random.Random(seed)

    if not all_deps:
        return 0.0

    scores: List[float] = []
    for dep in all_deps:
        n_words = dep.distance + 1  # lower bound; exact n_words not stored here
        for _ in range(n_random):
            # Simulate a random attention row for the dependent
            rand_weights = [rng.random() for _ in range(max(n_words, dep.dep_idx + 2))]
            arc_w = rand_weights[dep.head_idx] if dep.head_idx < len(rand_weights) else 0.0
            others = [w for i, w in enumerate(rand_weights) if i != dep.dep_idx]
            baseline = sum(others) / len(others) if others else 0.0
            scores.append(1.0 if arc_w > baseline else 0.0)

    return sum(scores) / len(scores) if scores else 0.0