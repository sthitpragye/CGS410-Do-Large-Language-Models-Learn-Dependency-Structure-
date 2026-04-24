from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Project root (two levels up from this file: src/ -> project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Top-level directory constants
# ---------------------------------------------------------------------------
DATA_DIR        = PROJECT_ROOT / "data"
OUTPUTS_DIR     = PROJECT_ROOT / "outputs"
CACHE_DIR       = OUTPUTS_DIR  / "cache"
PLOTS_DIR       = OUTPUTS_DIR  / "plots"
RESULTS_DIR     = OUTPUTS_DIR  / "results"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIG_DIR      = EXPERIMENTS_DIR / "config"

# Ensure output directories exist at import time
for _dir in [CACHE_DIR, PLOTS_DIR, RESULTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Data config
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:

    # Path to the .conllu treebank file (can be overridden per experiment)
    treebank_path: str = str(DATA_DIR / "en_ewt-ud-train.conllu")

    # Maximum sentence length (in tokens) to include
    max_sentence_length: int = 50

    # Minimum sentence length
    min_sentence_length: int = 3

    # If non-empty, only sentences containing at least one of these
    # dependency relation types are kept
    filter_relations: List[str] = field(default_factory=list)

    # Maximum number of sentences to load (None = load all)
    max_sentences: Optional[int] = None

    # Random seed used when subsampling sentences
    sample_seed: int = 42


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:

    # HuggingFace model identifier
    model_name: str = "bert-base-uncased"

    # One of: "bert", "gpt2"
    model_type: str = "bert"

    # Run on CPU even if CUDA is available
    force_cpu: bool = False

    # Batch size for attention extraction
    batch_size: int = 16

    # Whether to use cached attention tensors when available
    use_cache: bool = True


# ---------------------------------------------------------------------------
# Alignment config
# ---------------------------------------------------------------------------
@dataclass
class AlignmentConfig:

    # Strategy for aggregating attention across subword tokens for one word.
    # Options: "first" | "mean" | "max"
    subword_aggregation: str = "mean"

    # Whether to include the [CLS] and [SEP] special tokens in the
    # attention matrix before aggregation
    include_special_tokens: bool = False


# ---------------------------------------------------------------------------
# Analysis config
# ---------------------------------------------------------------------------
@dataclass
class AnalysisConfig:

    # Distance bins (inclusive on both ends) for distance-based analysis.
    # e.g. [(1,2), (3,5), (6,10), (11, 9999)]
    distance_bins: List[tuple] = field(
        default_factory=lambda: [(1, 2), (3, 5), (6, 10), (11, 9_999)]
    )

    # Dependency relation types to analyse individually.
    # If empty, all relations found in the data are used.
    target_relations: List[str] = field(
        default_factory=lambda: ["nsubj", "obj", "amod", "advmod", "det"]
    )

    # Number of random pairs to sample per sentence for the baseline
    n_random_baseline_pairs: int = 50

    # Significance level for statistical tests
    alpha: float = 0.05


# ---------------------------------------------------------------------------
# Experiment config (top-level container)
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:

    experiment_name: str = "default"
    data:      DataConfig      = field(default_factory=DataConfig)
    model:     ModelConfig     = field(default_factory=ModelConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    analysis:  AnalysisConfig  = field(default_factory=AnalysisConfig)

    # ---------------------------------------------------------------------------
    # Loaders
    # ---------------------------------------------------------------------------
    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls._from_dict(raw)

    @classmethod
    def from_json_files(cls, *paths: str | Path) -> "ExperimentConfig":
        
        merged: dict = {}
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            _deep_merge(merged, raw)
        return cls._from_dict(merged)

    @classmethod
    def _from_dict(cls, d: dict) -> "ExperimentConfig":
        return cls(
            experiment_name = d.get("experiment_name", "default"),
            data      = DataConfig(**d.get("data", {})),
            model     = ModelConfig(**d.get("model", {})),
            alignment = AlignmentConfig(**d.get("alignment", {})),
            analysis  = AnalysisConfig(**d.get("analysis", {})),
        )

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _deep_merge(base: dict, override: dict) -> dict:
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def get_cache_path(model_name: str, sentence_id: str) -> Path:
    safe_model = model_name.replace("/", "_")
    return CACHE_DIR / f"{safe_model}_{sentence_id}.pt"


def get_result_path(experiment_name: str, suffix: str = "json") -> Path:
    return RESULTS_DIR / f"{experiment_name}.{suffix}"