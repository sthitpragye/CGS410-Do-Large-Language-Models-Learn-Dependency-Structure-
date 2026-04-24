from __future__ import annotations

from typing import Callable, List, Optional

from src.preprocessing.ud_parser import Sentence


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
FilterFn = Callable[[Sentence], bool]


# ---------------------------------------------------------------------------
# Individual filter predicates
# ---------------------------------------------------------------------------

def by_length(min_len: int = 3, max_len: int = 50) -> FilterFn:
    
    def _filter(s: Sentence) -> bool:
        return min_len <= s.length <= max_len
    _filter.__name__ = f"by_length({min_len},{max_len})"
    return _filter


def by_relations(required_relations: List[str]) -> FilterFn:
    
    if not required_relations:
        return lambda s: True

    rel_set = set(required_relations)

    def _filter(s: Sentence) -> bool:
        return any(t.deprel in rel_set for t in s.tokens)
    _filter.__name__ = f"by_relations({required_relations})"
    return _filter


def by_no_unknown_heads() -> FilterFn:
    
    def _filter(s: Sentence) -> bool:
        return all(t.head >= 0 for t in s.tokens)
    _filter.__name__ = "by_no_unknown_heads"
    return _filter


def by_no_punct_only() -> FilterFn:
    
    def _filter(s: Sentence) -> bool:
        return not all(t.upos == "PUNCT" for t in s.tokens)
    _filter.__name__ = "by_no_punct_only"
    return _filter


def by_text_not_empty() -> FilterFn:
    
    def _filter(s: Sentence) -> bool:
        return bool(s.text.strip())
    _filter.__name__ = "by_text_not_empty"
    return _filter


# ---------------------------------------------------------------------------
# Composite filter
# ---------------------------------------------------------------------------

class SentenceFilter:
    
    def __init__(
        self,
        filters:       Optional[List[FilterFn]] = None,
        max_sentences: Optional[int]            = None,
    ):
        self.filters:       List[FilterFn]   = filters or []
        self.max_sentences: Optional[int]    = max_sentences

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, data_cfg) -> "SentenceFilter":
        
        filters: List[FilterFn] = [
            by_no_unknown_heads(),
            by_length(data_cfg.min_sentence_length, data_cfg.max_sentence_length),
            by_relations(data_cfg.filter_relations),
        ]
        return cls(
            filters=filters,
            max_sentences=data_cfg.max_sentences,
        )

    # ------------------------------------------------------------------
    # Core method
    # ------------------------------------------------------------------

    def apply(self, sentences: List[Sentence]) -> List[Sentence]:
        
        before = len(sentences)
        result = [s for s in sentences if self._passes(s)]
        after  = len(result)

        if self.max_sentences is not None:
            result = result[: self.max_sentences]

        print(
            f"[SentenceFilter] {before} → {after} sentences "
            f"({before - after} removed)"
            + (
                f", capped at {self.max_sentences}"
                if self.max_sentences and len(result) < after
                else ""
            )
        )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _passes(self, s: Sentence) -> bool:
        return all(f(s) for f in self.filters)

    def describe(self) -> str:
        
        names = [getattr(f, "__name__", repr(f)) for f in self.filters]
        cap   = f", max={self.max_sentences}" if self.max_sentences else ""
        return f"SentenceFilter([{', '.join(names)}]{cap})"

    def __repr__(self) -> str:
        return self.describe()