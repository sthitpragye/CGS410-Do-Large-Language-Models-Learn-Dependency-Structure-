from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from src.aggregation import AggregationSummary, aggregate_from_results
from src.alignment.dependency_alignment import AlignedDependency
from src.alignment_engine import AlignmentEngine, SentenceAlignmentResult
from src.analysis.distance_analysis import DistanceAnalysisResult, analyse_distance
from src.analysis.head_specialization import SpecializationReport, compute_head_specialization
from src.analysis.relation_analysis import RelationSummary, analyse_relations
from src.analysis.statistical_tests import TestResult, test_all_heads
from src.baselines.random_baseline import RandomPairBaseline
from src.config import ExperimentConfig
from src.io.result_writer import ResultWriter
from src.models.base_model import BaseTransformerModel, load_model
from src.preprocessing.ud_parser import Sentence


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    
    cfg:                  ExperimentConfig
    summary:              AggregationSummary
    relation_summaries:   Dict[str, RelationSummary]
    specialization:       SpecializationReport
    distance_analysis:    DistanceAnalysisResult
    test_results:         Dict[Tuple[int, int], TestResult]
    elapsed_seconds:      float
    output_paths:         Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class PipelineRunner:

    def __init__(
        self,
        cfg:       ExperimentConfig,
        sentences: List[Sentence],
        model:     Optional[BaseTransformerModel] = None,
    ):
        self.cfg       = cfg
        self.sentences = sentences
        self._model    = model

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, write_results: bool = True) -> PipelineResult:
        
        t0  = time.time()
        cfg = self.cfg

        print(f"\n{'='*60}")
        print(f"  Experiment: {cfg.experiment_name}")
        print(f"  Model:      {cfg.model.model_name}")
        print(f"  Sentences:  {len(self.sentences)}")
        print(f"{'='*60}\n")

        # --- Phase 2: load model ---
        model = self._model or load_model(cfg.model)

        # --- Phase 2+3: alignment ---
        engine         = AlignmentEngine(model=model, cfg=cfg)
        engine_results = engine.run(self.sentences)
        all_deps       = AlignmentEngine.collect_dependencies(engine_results)
        alignments     = [r.alignment for r in engine_results]

        num_layers = model.num_layers
        num_heads  = model.num_heads

        print(f"\n[Pipeline] {len(all_deps)} aligned arcs from {len(self.sentences)} sentences")

        # --- Phase 4: aggregation ---
        summary = aggregate_from_results(
            engine_results, num_layers, num_heads, cfg.analysis
        )

        # --- Phase 4: baseline ---
        # Guard: if there are no valid alignments (e.g. empty sentence list),
        # skip baseline sampling and leave baseline_weights_by_lh empty.
        # test_all_heads handles empty baseline dicts gracefully (returns
        # non-significant results for every head).
        baseline = RandomPairBaseline(
            n_pairs=cfg.analysis.n_random_baseline_pairs,
            seed=cfg.data.sample_seed,
        )
        baseline_weights_by_lh: Dict[Tuple[int, int], List[float]] = {}
        valid_alignments = [a for a in alignments if a.n_words >= 2]
        if valid_alignments:
            baseline_corpus = baseline.sample_corpus(valid_alignments)
            bl_weights = baseline_corpus.weights   # (layers, heads, n_samples)
            for l in range(num_layers):
                for h in range(num_heads):
                    baseline_weights_by_lh[(l, h)] = bl_weights[l, h].tolist()
        else:
            print("[Pipeline] No valid alignments for baseline sampling — skipping.")

        # --- Phase 5: significance tests ---
        test_results = test_all_heads(
            all_deps         = all_deps,
            baseline_weights = baseline_weights_by_lh,
            num_layers       = num_layers,
            num_heads        = num_heads,
            alpha            = cfg.analysis.alpha,
            method           = "wilcoxon",
            correct          = True,
        )
        n_sig = sum(1 for r in test_results.values() if r.significant)
        print(f"[Pipeline] {n_sig}/{num_layers*num_heads} heads significant "
              f"(Bonferroni α={cfg.analysis.alpha})")

        # --- Phase 5: analysis ---
        # min_arcs=1 — include every relation that has at least one aligned arc.
        # Filtering noisy low-count relations is the caller's responsibility
        # (e.g. in a notebook or report), not the pipeline's.
        from tqdm import tqdm
        steps = ["Relations", "Specialization", "Distance"]
        with tqdm(total=3, desc="Running analysis", unit="step") as pbar:
            relation_summaries = analyse_relations(summary, min_arcs=1)
            pbar.set_postfix(step="Relations"); pbar.update(1)
            specialization = compute_head_specialization(summary)
            pbar.set_postfix(step="Specialization"); pbar.update(1)
            distance_analysis = analyse_distance(all_deps, num_layers, num_heads, cfg.analysis)
            pbar.set_postfix(step="Distance"); pbar.update(1)

        elapsed = time.time() - t0

        result = PipelineResult(
            cfg                = cfg,
            summary            = summary,
            relation_summaries = relation_summaries,
            specialization     = specialization,
            distance_analysis  = distance_analysis,
            test_results       = test_results,
            elapsed_seconds    = elapsed,
        )

        # --- Phase 6: write outputs ---
        if write_results:
            writer = ResultWriter(cfg)
            result.output_paths = writer.write_summary(summary)
            writer.write_config()

        print(f"\n[Pipeline] Done in {elapsed:.1f}s")
        return result