from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# Core mapping helpers
# ---------------------------------------------------------------------------

def build_word_to_token_mapping(
    word_ids: List[Optional[int]],
) -> Dict[int, List[int]]:
    mapping: Dict[int, List[int]] = {}
    for pos, wid in enumerate(word_ids):
        if wid is None:
            continue
        mapping.setdefault(wid, []).append(pos)
    return mapping


def build_token_to_word_mapping(
    word_ids: List[Optional[int]],
) -> List[Optional[int]]:
    return list(word_ids)


def get_token_span(
    word_idx: int,
    mapping: Dict[int, List[int]],
) -> Optional[Tuple[int, int]]:
    tokens = mapping.get(word_idx)
    if not tokens:
        return None
    return (tokens[0], tokens[-1] + 1)


def get_first_token(
    word_idx: int,
    mapping: Dict[int, List[int]],
) -> Optional[int]:
    tokens = mapping.get(word_idx)
    if not tokens:
        return None
    return tokens[0]


def validate_mapping(
    mapping: Dict[int, List[int]],
    expected_n_words: int,
) -> List[str]:
    warnings: List[str] = []

    if not mapping:
        warnings.append("mapping is empty — no content tokens found")
        return warnings

    missing = [w for w in range(expected_n_words) if w not in mapping]
    if missing:
        warnings.append(
            f"Words {missing} have no token mapping (likely truncated)"
        )

    max_id = max(mapping.keys())
    if max_id >= expected_n_words:
        warnings.append(
            f"mapping max word index {max_id} >= expected n_words {expected_n_words}"
        )

    return warnings


# ---------------------------------------------------------------------------
# Legacy span-based helpers (used by alignment_utils)
# ---------------------------------------------------------------------------

def get_word_to_subword_spans(
    word_ids: List[Optional[int]],
) -> Dict[int, Tuple[int, int]]:
    spans: Dict[int, Tuple[int, int]] = {}
    for pos, wid in enumerate(word_ids):
        if wid is None:
            continue
        if wid not in spans:
            spans[wid] = (pos, pos + 1)
        else:
            start, _ = spans[wid]
            spans[wid] = (start, pos + 1)
    return spans


def get_subword_to_word_map(
    word_ids: List[Optional[int]],
) -> List[Optional[int]]:
    """Thin wrapper around build_token_to_word_mapping for readability."""
    return build_token_to_word_mapping(word_ids)


def special_token_mask(word_ids: List[Optional[int]]) -> List[bool]:
    """
    Return a boolean mask: True where the token is a special token (None in
    word_ids), False where it corresponds to a real word.
    """
    return [wid is None for wid in word_ids]


# ---------------------------------------------------------------------------
# Attention aggregation over subwords (span-based, used by aggregate_all_heads)
# ---------------------------------------------------------------------------

def _aggregate_single_span(
    attention: torch.Tensor,
    spans: Dict[int, Tuple[int, int]],
    strategy: str,
    n_words: int,
) -> torch.Tensor:
    word_attn = torch.zeros((n_words, n_words), dtype=attention.dtype)
    for i in range(n_words):
        if i not in spans:
            continue
        row_start, row_end = spans[i]
        for j in range(n_words):
            if j not in spans:
                continue
            col_start, col_end = spans[j]
            block = attention[row_start:row_end, col_start:col_end]
            if strategy == "mean":
                val = block.mean()
            elif strategy == "first":
                val = block[0, 0]
            elif strategy == "max":
                val = block.max()
            else:
                val = block.mean()
            word_attn[i, j] = val
    return word_attn


def aggregate_subword_attention(
    attention: torch.Tensor,
    word_ids: List[Optional[int]],
    strategy: str = "mean",
    n_words: Optional[int] = None,
) -> torch.Tensor:
    if strategy not in ("mean", "first", "max"):
        raise ValueError(
            f"Unknown aggregation strategy {strategy!r}. "
            "Expected one of: 'mean', 'first', 'max'."
        )
    spans = get_word_to_subword_spans(word_ids)
    if not spans:
        return torch.zeros((0, 0))
    if n_words is None:
        n_words = max(spans.keys()) + 1
    return _aggregate_single_span(attention, spans, strategy, n_words)


def aggregate_all_heads(
    attention: torch.Tensor,
    word_ids: List[Optional[int]],
    strategy: str = "mean",
    n_words: Optional[int] = None,
) -> torch.Tensor:
    spans = get_word_to_subword_spans(word_ids)
    if not spans:
        return torch.zeros((attention.shape[0], attention.shape[1], 0, 0))
    if n_words is None:
        n_words = max(spans.keys()) + 1

    n_layers, n_heads = attention.shape[:2]
    out = torch.zeros(
        (n_layers, n_heads, n_words, n_words), dtype=attention.dtype
    )
    for layer in range(n_layers):
        for head in range(n_heads):
            out[layer, head] = _aggregate_single_span(
                attention[layer, head], spans, strategy, n_words
            )
    return out


def validate_word_ids(
    word_ids: List[Optional[int]],
    expected_n_words: int,
) -> List[str]:
    mapping = build_word_to_token_mapping(word_ids)
    return validate_mapping(mapping, expected_n_words)