from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from src.preprocessing.ud_parser import Sentence, Token
from src.alignment.wordpiece_mapping import (
    get_word_to_subword_spans,
    build_word_to_token_mapping,
)


# ---------------------------------------------------------------------------
# Subword → word-level aggregation
# ---------------------------------------------------------------------------

def aggregate_subword_attention(
    attention: torch.Tensor,
    word_to_tokens: Dict[int, List[int]],
    strategy: str = "mean",
    n_words: Optional[int] = None,
) -> torch.Tensor:
    
    if strategy not in ("mean", "first", "max"):
        raise ValueError(
            f"Unknown aggregation strategy {strategy!r}. "
            "Expected one of: 'mean', 'first', 'max'."
        )

    if not word_to_tokens:
        return torch.zeros((0, 0), dtype=attention.dtype)

    if n_words is None:
        n_words = max(word_to_tokens.keys()) + 1

    word_attn = torch.zeros((n_words, n_words), dtype=attention.dtype)

    for i in range(n_words):
        row_tokens = word_to_tokens.get(i)
        if not row_tokens:
            continue
        for j in range(n_words):
            col_tokens = word_to_tokens.get(j)
            if not col_tokens:
                continue

            # Gather the block as a 2-D tensor
            row_idx = torch.tensor(row_tokens, dtype=torch.long)
            col_idx = torch.tensor(col_tokens, dtype=torch.long)
            block = attention[row_idx][:, col_idx]
            # block shape: (n_subwords_i, n_subwords_j)

            if strategy == "mean":
                val = block.float().mean()
            elif strategy == "first":
                val = block[0, 0]
            elif strategy == "max":
                val = block.float().max()
            else:
                val = block.float().mean()

            word_attn[i, j] = val

    return word_attn


def aggregate_batch_attention(
    attention: torch.Tensor,
    word_to_tokens: Dict[int, List[int]],
    strategy: str = "mean",
    n_words: Optional[int] = None,
) -> torch.Tensor:
    """
    Aggregate subword attention for ALL layers and heads at once.

    Parameters
    ----------
    attention : torch.Tensor
        Shape (n_layers, n_heads, seq_len, seq_len).
    word_to_tokens : Dict[int, List[int]]
    strategy : str
    n_words : int, optional

    Returns
    -------
    torch.Tensor  Shape (n_layers, n_heads, n_words, n_words).
    """
    if not word_to_tokens:
        return torch.zeros(
            (attention.shape[0], attention.shape[1], 0, 0),
            dtype=attention.dtype,
        )

    if n_words is None:
        n_words = max(word_to_tokens.keys()) + 1

    n_layers, n_heads = attention.shape[:2]
    out = torch.zeros(
        (n_layers, n_heads, n_words, n_words), dtype=attention.dtype
    )
    for layer in range(n_layers):
        for head in range(n_heads):
            out[layer, head] = aggregate_subword_attention(
                attention[layer, head],
                word_to_tokens,
                strategy=strategy,
                n_words=n_words,
            )
    return out


# ---------------------------------------------------------------------------
# Scalar dependency attention lookup
# ---------------------------------------------------------------------------

def get_dependency_attention(
    word_attention: torch.Tensor,
    head_idx: int,
    dep_idx: int,
) -> float:
    return float(word_attention[dep_idx, head_idx].item())


def dependency_is_alignable(
    head_idx: int,
    dep_idx: int,
    word_to_tokens: Dict[int, List[int]],
) -> bool:
    """
    Return True iff both head and dep have at least one token in the mapping.

    Parameters
    ----------
    head_idx : int
    dep_idx : int
    word_to_tokens : Dict[int, List[int]]

    Returns
    -------
    bool
    """
    return head_idx in word_to_tokens and dep_idx in word_to_tokens


# ---------------------------------------------------------------------------
# Dependency pair extraction
# ---------------------------------------------------------------------------

def build_dependency_pairs(
    sentence: Sentence,
) -> List[Tuple[int, int, str]]:
    pairs = []
    for token in sentence.tokens:
        if token.head <= 0:
            continue
        head_idx_0 = token.head - 1
        dep_idx_0  = token.idx - 1
        pairs.append((head_idx_0, dep_idx_0, token.deprel))
    return pairs


def get_relation_positions(
    sentence: Sentence,
    relation: str,
) -> List[Tuple[int, int]]:
    """
    Collect (head_idx, dep_idx) pairs (0-based) for a specific deprel.
    """
    return [
        (h, d)
        for h, d, rel in build_dependency_pairs(sentence)
        if rel == relation
    ]


# ---------------------------------------------------------------------------
# Scalar attention for a word pair (legacy/alias)
# ---------------------------------------------------------------------------

def attend_to_word_pair(
    word_attention: torch.Tensor,
    head_idx: int,
    dep_idx: int,
) -> float:
    n = word_attention.shape[0]
    if head_idx >= n or dep_idx >= n:
        raise IndexError(
            f"Index out of bounds: head_idx={head_idx}, dep_idx={dep_idx}, "
            f"n_words={n}"
        )
    return float(word_attention[head_idx, dep_idx].item())


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

def linear_distance(head_idx: int, dep_idx: int) -> int:
    return abs(head_idx - dep_idx)


def bin_distance(
    distance: int,
    bins: List[Tuple[int, int]],
) -> Optional[int]:
    
    for i, (lo, hi) in enumerate(bins):
        if lo <= distance <= hi:
            return i
    return None


# ---------------------------------------------------------------------------
# Masking and normalisation
# ---------------------------------------------------------------------------

def mask_special_tokens(
    attention: torch.Tensor,
    word_ids: List[Optional[int]],
) -> torch.Tensor:
    attn = attention.clone()
    special_positions = [i for i, wid in enumerate(word_ids) if wid is None]
    for pos in special_positions:
        attn[pos, :] = 0.0
        attn[:, pos] = 0.0
    return attn


def normalize_rows(
    attention: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    row_sums = attention.sum(dim=-1, keepdim=True).clamp(min=eps)
    return attention / row_sums


# ---------------------------------------------------------------------------
# Batch scalar extraction
# ---------------------------------------------------------------------------

def extract_attention_for_pairs(
    word_attention: torch.Tensor,
    pairs: List[Tuple[int, int, str]],
) -> List[Dict]:
    n_words = word_attention.shape[0]
    results = []
    for head_idx, dep_idx, deprel in pairs:
        if head_idx >= n_words or dep_idx >= n_words:
            print(
                f"[alignment_utils] Skipping pair ({head_idx},{dep_idx}) "
                f"— out of bounds for n_words={n_words}"
            )
            continue
        weight = attend_to_word_pair(word_attention, head_idx, dep_idx)
        results.append({
            "head_idx":         head_idx,
            "dep_idx":          dep_idx,
            "deprel":           deprel,
            "attention_weight": weight,
            "linear_distance":  linear_distance(head_idx, dep_idx),
        })
    return results