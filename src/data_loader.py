from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

from src.config import DataConfig
from src.preprocessing.sentence_filter import SentenceFilter
from src.preprocessing.ud_parser import Sentence, parse_conllu


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_sentences(
    treebank_path:     str | Path,
    min_len:           int            = 3,
    max_len:           int            = 50,
    filter_relations:  Optional[List[str]] = None,
    max_sentences:     Optional[int]  = None,
    sample_seed:       int            = 42,
) -> List[Sentence]:
    
    raw = parse_conllu(treebank_path)
    print(f"[DataLoader] Loaded {len(raw)} raw sentences from {treebank_path}")

    # Build a temporary DataConfig so SentenceFilter.from_config works
    _cfg = DataConfig(
        treebank_path     = str(treebank_path),
        max_sentence_length = max_len,
        min_sentence_length = min_len,
        filter_relations  = filter_relations or [],
        max_sentences     = max_sentences,
        sample_seed       = sample_seed,
    )
    sf = SentenceFilter.from_config(_cfg)
    filtered = sf.apply(raw)

    # If a cap was requested and we need to subsample (not just truncate),
    # shuffle with the seed first so results are reproducible.
    if max_sentences is not None and len(filtered) > max_sentences:
        rng = random.Random(sample_seed)
        filtered = rng.sample(filtered, max_sentences)
        print(f"[DataLoader] Randomly sampled {max_sentences} sentences (seed={sample_seed})")

    print(f"[DataLoader] Final sentence count: {len(filtered)}")
    return filtered


def load_sentences_from_config(cfg) -> List[Sentence]:
    
    # Support both ExperimentConfig and bare DataConfig
    data_cfg: DataConfig = getattr(cfg, "data", cfg)

    return load_sentences(
        treebank_path    = data_cfg.treebank_path,
        min_len          = data_cfg.min_sentence_length,
        max_len          = data_cfg.max_sentence_length,
        filter_relations = data_cfg.filter_relations,
        max_sentences    = data_cfg.max_sentences,
        sample_seed      = data_cfg.sample_seed,
    )


# ---------------------------------------------------------------------------
# Batch utilities (used by later pipeline stages)
# ---------------------------------------------------------------------------

def batch_sentences(
    sentences:  List[Sentence],
    batch_size: int,
) -> List[List[Sentence]]:
    
    return [
        sentences[i : i + batch_size]
        for i in range(0, len(sentences), batch_size)
    ]


def get_relation_statistics(sentences: List[Sentence]) -> dict:
    
    counts: dict = {}
    for s in sentences:
        for t in s.tokens:
            counts[t.deprel] = counts.get(t.deprel, 0) + 1

    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))