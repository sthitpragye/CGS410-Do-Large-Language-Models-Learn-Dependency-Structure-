from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Subcommand: run
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> None:
    """Delegate to experiments/run.py main()."""
    # Rebuild argv as if run.py was called directly
    run_argv = []
    if args.config:
        run_argv += ["--config", args.config]
    if args.name:
        run_argv += ["--name", args.name]
    if args.max_sentences:
        run_argv += ["--max-sentences", str(args.max_sentences)]
    if args.seed:
        run_argv += ["--seed", str(args.seed)]
    if args.no_cache:
        run_argv += ["--no-cache"]
    if args.no_write:
        run_argv += ["--no-write"]
    if args.split:
        run_argv += ["--split", args.split]

    sys.argv = ["run.py"] + run_argv

    from experiments.run import main
    main()


# ---------------------------------------------------------------------------
# Subcommand: list-results
# ---------------------------------------------------------------------------

def cmd_list_results(args: argparse.Namespace) -> None:
    from src.config import RESULTS_DIR
    json_files = sorted(RESULTS_DIR.glob("*.json"))
    if not json_files:
        print("No result files found in", RESULTS_DIR)
        return
    print(f"Results in {RESULTS_DIR}:\n")
    for f in json_files:
        size = f.stat().st_size
        print(f"  {f.name:<45}  {size/1024:.1f} KB")


# ---------------------------------------------------------------------------
# Subcommand: show-result
# ---------------------------------------------------------------------------

def cmd_show_result(args: argparse.Namespace) -> None:
    from src.config import RESULTS_DIR
    name = args.name
    if not name.endswith(".json"):
        name += ".json"
    path = RESULTS_DIR / name
    if not path.exists():
        print(f"Result file not found: {path}")
        sys.exit(1)

    with open(path) as f:
        data = json.load(f)

    print(f"\nExperiment result: {path.stem}")
    print(f"  Sentences:  {data.get('n_sentences', '?')}")
    print(f"  Arcs:       {data.get('n_arcs', '?')}")
    print(f"  Layers:     {data.get('num_layers', '?')}")
    print(f"  Heads:      {data.get('num_heads', '?')}")

    das = data.get("das_matrix", [])
    if das:
        import statistics
        flat = [v for row in das for v in row]
        print(f"  DAS range:  {min(flat):.4f} – {max(flat):.4f}")
        print(f"  DAS mean:   {statistics.mean(flat):.4f}")

    print("\n  Relations in corpus:")
    for rel, n in sorted(data.get("n_arcs_by_relation", {}).items()):
        print(f"    {rel:<12} {n:>6} arcs")


# ---------------------------------------------------------------------------
# Subcommand: clear-cache
# ---------------------------------------------------------------------------

def cmd_clear_cache(args: argparse.Namespace) -> None:
    from src.config import CACHE_DIR
    pt_files = list(CACHE_DIR.glob("*.pt"))
    if not pt_files:
        print("Cache is already empty.")
        return
    confirm = input(f"Delete {len(pt_files)} cached tensors in {CACHE_DIR}? [y/N] ")
    if confirm.strip().lower() == "y":
        for f in pt_files:
            f.unlink()
        print(f"Deleted {len(pt_files)} files.")
    else:
        print("Aborted.")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Attention-dependency alignment experiment CLI.",
    )
    subs = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = subs.add_parser("run", help="Run an experiment.")
    p_run.add_argument("--config",        "-c", type=str, default=None)
    p_run.add_argument("--name",                type=str, default=None)
    p_run.add_argument("--max-sentences",       type=int, default=None)
    p_run.add_argument("--seed",                type=int, default=None)
    p_run.add_argument("--split",               type=str, default="train",
                       choices=["train", "dev", "test"])
    p_run.add_argument("--no-cache",       action="store_true")
    p_run.add_argument("--no-write",       action="store_true")
    p_run.set_defaults(func=cmd_run)

    # list-results
    p_list = subs.add_parser("list-results", help="List result files.")
    p_list.set_defaults(func=cmd_list_results)

    # show-result
    p_show = subs.add_parser("show-result", help="Show summary of a result file.")
    p_show.add_argument("name", type=str, help="Experiment name or filename.")
    p_show.set_defaults(func=cmd_show_result)

    # clear-cache
    p_cache = subs.add_parser("clear-cache", help="Delete cached attention tensors.")
    p_cache.set_defaults(func=cmd_clear_cache)

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    args.func(args)