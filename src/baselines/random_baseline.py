from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.dependency_alignment import AlignedDependency
from src.alignment.tokenizer_alignment import TokenizerAlignment


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BaselineResult:
    
    weights:   torch.Tensor
    n_samples: int


# ---------------------------------------------------------------------------
# Random pair baseline
# ---------------------------------------------------------------------------

class RandomPairBaseline:
    
    def __init__(
        self,
        n_pairs:      int  = 50,
        seed:         int  = 42,
        exclude_self: bool = True,
    ):
        self.n_pairs      = n_pairs
        self.exclude_self = exclude_self
        self._rng         = random.Random(seed)

    def sample_sentence(
        self,
        alignment: TokenizerAlignment,
    ) -> Optional[BaselineResult]:
        
        n_words   = alignment.n_words
        word_attn = alignment.word_attn   # (layers, heads, n_words, n_words)
        num_layers, num_heads, _, _ = word_attn.shape

        if n_words < 2:
            return None

        # Build pool of valid (dep, head) pairs
        pairs: List[Tuple[int, int]] = [
            (i, j)
            for i in range(n_words)
            for j in range(n_words)
            if not (self.exclude_self and i == j)
            and alignment.dep_is_alignable(j, i)   # both words have tokens
        ]

        if not pairs:
            return None

        # Sample with replacement if pool is smaller than requested
        k = min(self.n_pairs, len(pairs))
        sampled = self._rng.choices(pairs, k=self.n_pairs)  # with replacement

        # Collect weights: (layers, heads, n_pairs)
        weights = torch.zeros(num_layers, num_heads, self.n_pairs)
        for idx, (dep_i, head_j) in enumerate(sampled):
            weights[:, :, idx] = word_attn[:, :, dep_i, head_j]

        return BaselineResult(weights=weights, n_samples=self.n_pairs)

    def sample_corpus(
        self,
        alignments: List[TokenizerAlignment],
    ) -> BaselineResult:
        
        all_weights: List[torch.Tensor] = []
        total = 0

        for alignment in alignments:
            res = self.sample_sentence(alignment)
            if res is None:
                continue
            all_weights.append(res.weights)
            total += res.n_samples

        if not all_weights:
            raise ValueError("No valid sentences found for baseline sampling.")

        combined = torch.cat(all_weights, dim=2)  # (layers, heads, total)
        return BaselineResult(weights=combined, n_samples=total)

    def mean_weight(self, result: BaselineResult) -> torch.Tensor:
        
        return result.weights.mean(dim=2)


# ---------------------------------------------------------------------------
# Shuffled dependency baseline
# ---------------------------------------------------------------------------

class ShuffledDepBaseline:
    
    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def compute_shuffled_das(
        self,
        all_deps:   List[AlignedDependency],
        num_layers: int,
        num_heads:  int,
        n_repeats:  int = 5,
    ) -> torch.Tensor:
        
        if len(all_deps) < 2:
            return torch.zeros(num_layers, num_heads)

        shuffled_das = torch.zeros(num_layers, num_heads)

        for _ in range(n_repeats):
            # Shuffle the attention weight tensors across arcs
            indices = list(range(len(all_deps)))
            self._rng.shuffle(indices)

            total = torch.zeros(num_layers, num_heads)
            for orig_i, shuf_i in enumerate(indices):
                # Use real arc structure but shuffled attention weights
                shuffled_weights = all_deps[shuf_i].attn_weights
                nl = min(shuffled_weights.shape[0], num_layers)
                nh = min(shuffled_weights.shape[1], num_heads)
                total[:nl, :nh] += shuffled_weights[:nl, :nh]

            shuffled_das += total / len(all_deps)

        shuffled_das /= n_repeats
        return shuffled_das


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def make_baseline(
    strategy: str = "random_pairs",
    n_pairs:  int = 50,
    seed:     int = 42,
):
    
    if strategy == "random_pairs":
        return RandomPairBaseline(n_pairs=n_pairs, seed=seed)
    elif strategy == "shuffled":
        return ShuffledDepBaseline(seed=seed)
    else:
        raise ValueError(f"Unknown baseline strategy: {strategy!r}")