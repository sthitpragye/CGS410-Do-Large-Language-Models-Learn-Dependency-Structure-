from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.alignment_utils import (
    aggregate_batch_attention,
    dependency_is_alignable,
)
from src.alignment.wordpiece_mapping import (
    build_word_to_token_mapping,
    validate_mapping,
)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class TokenizerAlignment:
    sentence:        object                    # Sentence (avoid circular import)
    word_to_tokens:  Dict[int, List[int]]
    word_attn:       torch.Tensor
    n_words:         int
    truncated_words: List[int] = field(default_factory=list)
    strategy:        str = "mean"

    def dep_is_alignable(self, head_idx: int, dep_idx: int) -> bool:
        """Return True if both head and dep have token mappings."""
        return dependency_is_alignable(head_idx, dep_idx, self.word_to_tokens)

    def attention_for_dep(
        self,
        head_idx: int,
        dep_idx: int,
        layer: int,
        head: int,
    ) -> Optional[float]:
        """
        Word-level attention for a dependency arc at a specific layer/head.
        Returns None if either word was truncated.
        """
        if not self.dep_is_alignable(head_idx, dep_idx):
            return None
        return float(self.word_attn[layer, head, dep_idx, head_idx].item())


# ---------------------------------------------------------------------------
# Alignment builders
# ---------------------------------------------------------------------------

def align_sentence(
    result,                 # AttentionResult
    strategy: str = "mean",
    warn: bool = False,
) -> TokenizerAlignment:
    """
    Produce a TokenizerAlignment from an AttentionResult.

    Parameters
    ----------
    result : AttentionResult
        Output of AttentionExtractor.extract_single() or .extract().
    strategy : str
        Subword aggregation strategy: "mean", "first", or "max".
    warn : bool
        If True, print warnings for truncated words.

    Returns
    -------
    TokenizerAlignment
    """
    sentence = result.sentence
    word_ids = result.word_ids          # List[Optional[int]]
    attn     = result.attention         # (layers, heads, seq_len, seq_len)
    n_words  = sentence.length

    word_to_tokens = build_word_to_token_mapping(word_ids)

    warnings = validate_mapping(word_to_tokens, n_words)
    truncated_words: List[int] = []
    for w in warnings:
        if warn:
            print(f"[TokenizerAlignment] {sentence.sent_id}: {w}")
        if "have no token mapping" in w:
            # Extract the list of missing indices from the warning string
            try:
                missing_start = w.index("[") + 1
                missing_end   = w.index("]")
                truncated_words = [
                    int(x.strip())
                    for x in w[missing_start:missing_end].split(",")
                    if x.strip().lstrip("-").isdigit()
                ]
            except (ValueError, IndexError):
                pass

    word_attn = aggregate_batch_attention(attn, word_to_tokens, strategy=strategy)

    return TokenizerAlignment(
        sentence        = sentence,
        word_to_tokens  = word_to_tokens,
        word_attn       = word_attn,
        n_words         = n_words,
        truncated_words = truncated_words,
        strategy        = strategy,
    )


def align_sentences(
    results: list,
    strategy: str = "mean",
    warn: bool = False,
) -> List[TokenizerAlignment]:
    return [align_sentence(r, strategy=strategy, warn=warn) for r in results]


# Alias used in __init__.py
align_batch = align_sentences


def summarise_alignment_warnings(
    alignments: List[TokenizerAlignment],
) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for a in alignments:
        if a.truncated_words:
            out[a.sentence.sent_id] = a.truncated_words
    return out