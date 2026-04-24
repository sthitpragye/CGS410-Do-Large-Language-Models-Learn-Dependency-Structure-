from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.tokenizer_alignment import TokenizerAlignment


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AlignedDependency:
    sent_id:      str
    head_idx:     int
    dep_idx:      int
    relation:     str
    distance:     int
    attn_weights: torch.Tensor   # (num_layers, num_heads)

    @property
    def direction(self) -> str:
        """'left' if head is to the left of dep, 'right' otherwise."""
        return "left" if self.head_idx < self.dep_idx else "right"

    def weight_at(self, layer: int, head: int) -> float:
        """Return the scalar attention weight at a specific layer and head."""
        return float(self.attn_weights[layer, head].item())


# Alias used in __init__.py
DependencyAttentionRecord = AlignedDependency


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

def extract_dependency_attention(
    alignment: TokenizerAlignment,
) -> List[AlignedDependency]:
    
    sentence  = alignment.sentence
    word_attn = alignment.word_attn    # (layers, heads, n_words, n_words)
    sent_id   = sentence.sent_id

    aligned: List[AlignedDependency] = []

    for head_idx, dep_idx, relation in sentence.dependencies:
        if not alignment.dep_is_alignable(head_idx, dep_idx):
            continue

        distance = abs(head_idx - dep_idx)

        # dep attends to head: word_attn[:, :, dep_idx, head_idx]
        weights = word_attn[:, :, dep_idx, head_idx].clone()

        aligned.append(AlignedDependency(
            sent_id      = sent_id,
            head_idx     = head_idx,
            dep_idx      = dep_idx,
            relation     = relation,
            distance     = distance,
            attn_weights = weights,
        ))

    return aligned


def extract_dependency_attention_batch(
    alignments: List[TokenizerAlignment],
) -> List[AlignedDependency]:
    
    all_deps: List[AlignedDependency] = []
    for alignment in alignments:
        all_deps.extend(extract_dependency_attention(alignment))
    return all_deps


# Alias used in __init__.py
align_batch = extract_dependency_attention_batch


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------

def filter_by_relation(
    deps: List[AlignedDependency],
    relation: str,
) -> List[AlignedDependency]:
    return [d for d in deps if d.relation == relation]


def filter_by_distance(
    deps: List[AlignedDependency],
    min_dist: int,
    max_dist: int,
) -> List[AlignedDependency]:
    return [d for d in deps if min_dist <= d.distance <= max_dist]


def group_by_relation(
    deps: List[AlignedDependency],
) -> Dict[str, List[AlignedDependency]]:
    groups: Dict[str, List[AlignedDependency]] = {}
    for d in deps:
        groups.setdefault(d.relation, []).append(d)
    return groups


# ---------------------------------------------------------------------------
# Summary helper function
# ---------------------------------------------------------------------------

def record_summary(deps: List[AlignedDependency]) -> Dict:
    if not deps:
        return {"total": 0, "relations": {}, "mean_distance": 0.0}

    relations: Dict[str, int] = {}
    for d in deps:
        relations[d.relation] = relations.get(d.relation, 0) + 1

    mean_dist = sum(d.distance for d in deps) / len(deps)

    return {
        "total":         len(deps),
        "relations":     relations,
        "mean_distance": mean_dist,
    }


# ---------------------------------------------------------------------------
# SentenceAlignmentResult
# ---------------------------------------------------------------------------

@dataclass
class SentenceAlignmentResult:
    alignment:    TokenizerAlignment
    dependencies: List[AlignedDependency] = field(default_factory=list)


def align_sentence(
    alignment: TokenizerAlignment,
) -> SentenceAlignmentResult:
    deps = extract_dependency_attention(alignment)
    return SentenceAlignmentResult(alignment=alignment, dependencies=deps)