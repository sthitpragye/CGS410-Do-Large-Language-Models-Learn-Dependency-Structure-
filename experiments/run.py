"""Usage
-----
    python experiments/run.py --config bert
    python experiments/run.py --config gpt2 --max-sentences 500
    python experiments/run.py --config bert --split dev --name bert_dev
    python experiments/run.py --base-config base --model-config bert --name my_run
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# Ensure project root is on the path when run directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import CONFIG_DIR, ExperimentConfig
from src.data_loader import load_sentences_from_config
from src.pipeline.pipeline_runner import PipelineRunner


# ----------------
# Argument parsing
# ----------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single attention-dependency alignment experiment."
    )

    # Config selection
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Shorthand: load experiments/config/{config}.json merged with base.json. "
             "E.g. --config bert  loads base.json + bert.json.",
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default="base",
        help="Base config filename stem (default: base).",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="Model-specific config filename stem to merge on top of base.",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Absolute path to a single JSON config file (overrides --config).",
    )

    # Overrides
    parser.add_argument("--name",          type=str,  default=None,  help="Experiment name override.")
    parser.add_argument("--max-sentences", type=int,  default=None,  help="Limit number of sentences.")
    parser.add_argument("--seed",          type=int,  default=None,  help="Random seed override.")
    parser.add_argument("--no-cache",      action="store_true",       help="Disable attention tensor cache.")
    parser.add_argument("--no-write",      action="store_true",       help="Skip writing result files.")
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "dev", "test"],
        help="Which treebank split to use (default: train).",
    )

    return parser.parse_args()


# -----
# Setup
# -----

def load_config(args: argparse.Namespace) -> ExperimentConfig:
    if args.config_path:
        cfg = ExperimentConfig.from_json(args.config_path)
    elif args.config:
        cfg = ExperimentConfig.from_json_files(
            CONFIG_DIR / "base.json",
            CONFIG_DIR / f"{args.config}.json",
        )
    else:
        paths = [CONFIG_DIR / f"{args.base_config}.json"]
        if args.model_config:
            paths.append(CONFIG_DIR / f"{args.model_config}.json")
        cfg = ExperimentConfig.from_json_files(*paths)

    # Apply CLI overrides
    if args.name:
        cfg.experiment_name = args.name
    if args.max_sentences is not None:
        cfg.data.max_sentences = args.max_sentences
    if args.seed is not None:
        cfg.data.sample_seed = args.seed
    if args.no_cache:
        cfg.model.use_cache = False

    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    print(f"[run.py] Seeded RNG with {seed}")


def main() -> None:
    args = parse_args()
    cfg  = load_config(args)

    seed_everything(cfg.data.sample_seed)

    # Select treebank path by split, overriding whatever is in the config
    from src.config import DATA_DIR
    split_files = {
        "train": DATA_DIR / "en_ewt-ud-train.conllu",
        "dev":   DATA_DIR / "en_ewt-ud-dev.conllu",
        "test":  DATA_DIR / "en_ewt-ud-test.conllu",
    }
    cfg.data.treebank_path = str(split_files.get(args.split, cfg.data.treebank_path))

    sentences = load_sentences_from_config(cfg)
    print(f"[run.py] {len(sentences)} sentences after filtering")

    runner = PipelineRunner(cfg=cfg, sentences=sentences)
    result = runner.run(write_results=not args.no_write)

    # Summary to stdout
    from src.metrics.dependency_metrics import best_layer_head
    bl, bh = best_layer_head(result.summary.das_matrix)
    print(
        f"\n[run.py] Best head: Layer {bl}, Head {bh} "
        f"— DAS = {result.summary.das_matrix[bl, bh]:.4f}"
    )
    print(f"[run.py] Total arcs: {result.summary.n_arcs}")
    print(f"[run.py] Elapsed:    {result.elapsed_seconds:.1f}s")
    if result.output_paths:
        print(f"[run.py] Results at: {result.output_paths.get('json', 'N/A')}")


if __name__ == "__main__":
    main()