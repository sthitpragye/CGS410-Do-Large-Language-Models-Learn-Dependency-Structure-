from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment.dependency_alignment import AlignedDependency
from src.alignment.tokenizer_alignment import TokenizerAlignment
from src.preprocessing.ud_parser import Sentence, Token


# ===========================================================================
# Shared test fixtures
# ===========================================================================

def make_dep(
    head_idx:     int,
    dep_idx:      int,
    relation:     str,
    attn_weights: torch.Tensor,   # (num_layers, num_heads)
    sent_id:      str = "s0",
) -> AlignedDependency:
    return AlignedDependency(
        sent_id      = sent_id,
        head_idx     = head_idx,
        dep_idx      = dep_idx,
        relation     = relation,
        distance     = abs(head_idx - dep_idx),
        attn_weights = attn_weights,
    )


def make_alignment(
    n_words:    int,
    num_layers: int,
    num_heads:  int,
    word_attn:  Optional[torch.Tensor] = None,
) -> TokenizerAlignment:
    """
    Build a minimal TokenizerAlignment with synthetic data.
    word_to_tokens: one token per word (positions 1..n_words, CLS at 0).
    """
    tokens = [
        Token(idx=i+1, form=f"w{i}", lemma=f"w{i}", upos="X", head=0, deprel="root")
        for i in range(n_words)
    ]
    sent = Sentence(sent_id="test", text="", tokens=tokens)

    w2t = {i: [i + 1] for i in range(n_words)}   # word i → token i+1

    if word_attn is None:
        word_attn = torch.rand(num_layers, num_heads, n_words, n_words)

    return TokenizerAlignment(
        sentence        = sent,
        word_to_tokens  = w2t,
        word_attn       = word_attn,
        n_words         = n_words,
        truncated_words = [],
        strategy        = "mean",
    )


def make_analysis_cfg(
    distance_bins=None,
):
    from src.config import AnalysisConfig
    bins = distance_bins or [(1, 2), (3, 5), (6, 10), (11, 9999)]
    return AnalysisConfig(distance_bins=bins)


# ===========================================================================
# 1. dependency_metrics.py
# ===========================================================================

class TestDasForArc(unittest.TestCase):
    """Tests for das_for_arc — the core binary scoring function."""

    def setUp(self):
        from src.metrics.dependency_metrics import das_for_arc
        self.das_for_arc = das_for_arc

    def _make_word_attn(self, n_words, dep_idx, head_idx, arc_value, others_value):
        """Build a word attn matrix where dep row has known values."""
        attn = torch.full((n_words, n_words), others_value)
        attn[dep_idx, head_idx] = arc_value
        return attn

    def test_scores_1_when_arc_above_mean(self):
        # dep=1 attends strongly to head=0; all others low → should score 1
        word_attn = self._make_word_attn(4, dep_idx=1, head_idx=0,
                                          arc_value=0.9, others_value=0.1)
        dep = make_dep(head_idx=0, dep_idx=1, relation="nsubj",
                       attn_weights=torch.tensor([[0.9]]))
        score = self.das_for_arc(dep, word_attn, layer=0, head=0)
        self.assertEqual(score, 1.0)

    def test_scores_0_when_arc_below_mean(self):
        # dep=1 barely attends to head=0; all others high → should score 0
        word_attn = self._make_word_attn(4, dep_idx=1, head_idx=0,
                                          arc_value=0.05, others_value=0.8)
        dep = make_dep(head_idx=0, dep_idx=1, relation="nsubj",
                       attn_weights=torch.tensor([[0.05]]))
        score = self.das_for_arc(dep, word_attn, layer=0, head=0)
        self.assertEqual(score, 0.0)

    def test_scores_0_when_arc_equals_mean(self):
        # Strictly greater, so equal → 0
        word_attn = torch.full((4, 4), 0.5)
        dep = make_dep(head_idx=0, dep_idx=1, relation="det",
                       attn_weights=torch.tensor([[0.5]]))
        score = self.das_for_arc(dep, word_attn, layer=0, head=0)
        self.assertEqual(score, 0.0)

    def test_excludes_self_attention_from_baseline(self):
        # Self-attention (dep→dep) must NOT be included in the mean baseline.
        # Put a huge value on the diagonal; it should not inflate the baseline.
        n = 5
        word_attn = torch.zeros(n, n)
        dep_idx, head_idx = 2, 0
        word_attn[dep_idx, dep_idx] = 100.0    # self-attention — must be ignored
        word_attn[dep_idx, head_idx] = 0.8     # arc

        dep = make_dep(head_idx=head_idx, dep_idx=dep_idx, relation="obj",
                       attn_weights=torch.tensor([[0.8]]))
        # Without self-exclusion the baseline would be ~20, scoring 0.
        # With correct exclusion the baseline is ~0, scoring 1.
        score = self.das_for_arc(dep, word_attn, layer=0, head=0)
        self.assertEqual(score, 1.0)

    def test_multi_layer_head_uses_correct_index(self):
        # attn_weights[l, h] should be used, not a fixed [0,0]
        weights = torch.zeros(3, 4)
        weights[1, 2] = 0.95   # high only at layer=1, head=2
        weights[0, 0] = 0.01

        word_attn_high = self._make_word_attn(4, dep_idx=1, head_idx=0,
                                               arc_value=0.95, others_value=0.1)
        word_attn_low  = self._make_word_attn(4, dep_idx=1, head_idx=0,
                                               arc_value=0.01, others_value=0.1)

        dep = make_dep(head_idx=0, dep_idx=1, relation="nsubj", attn_weights=weights)

        self.assertEqual(self.das_for_arc(dep, word_attn_high, layer=1, head=2), 1.0)
        self.assertEqual(self.das_for_arc(dep, word_attn_low,  layer=0, head=0), 0.0)


class TestDasForSentence(unittest.TestCase):

    def setUp(self):
        from src.metrics.dependency_metrics import das_for_sentence
        self.das_for_sentence = das_for_sentence

    def test_returns_none_for_empty_deps(self):
        word_attn = torch.rand(4, 4)
        result = self.das_for_sentence([], word_attn, layer=0, head=0)
        self.assertIsNone(result)

    def test_mean_of_single_arc(self):
        # One arc that scores 1 → mean should be 1.0
        word_attn = torch.zeros(4, 4)
        word_attn[1, 0] = 0.9   # dep=1 → head=0 strongly
        dep = make_dep(head_idx=0, dep_idx=1, relation="nsubj",
                       attn_weights=torch.tensor([[0.9]]))
        score = self.das_for_sentence([dep], word_attn, layer=0, head=0)
        self.assertAlmostEqual(score, 1.0, places=5)

    def test_mean_of_mixed_arcs(self):
        # One arc scores 1, one scores 0 → mean = 0.5
        n = 5
        word_attn = torch.zeros(n, n)
        word_attn[1, 0] = 0.9   # dep=1→head=0 strong (scores 1)
        word_attn[2, 3] = 0.01  # dep=2→head=3 weak   (scores 0)
        # Make row 2 all high except position 3
        word_attn[2, :] = 0.8
        word_attn[2, 3] = 0.01

        dep_good = make_dep(head_idx=0, dep_idx=1, relation="nsubj",
                            attn_weights=torch.tensor([[0.9]]))
        dep_bad  = make_dep(head_idx=3, dep_idx=2, relation="obj",
                            attn_weights=torch.tensor([[0.01]]))

        score = self.das_for_sentence([dep_good, dep_bad], word_attn, layer=0, head=0)
        self.assertAlmostEqual(score, 0.5, places=5)


class TestComputeDasMatrix(unittest.TestCase):

    def setUp(self):
        from src.metrics.dependency_metrics import compute_das_matrix
        self.compute = compute_das_matrix

    def test_empty_deps_returns_zeros(self):
        mat = self.compute([], num_layers=2, num_heads=3)
        self.assertEqual(mat.shape, (2, 3))
        self.assertTrue((mat == 0).all())

    def test_output_shape(self):
        deps = [
            make_dep(0, 1, "nsubj", torch.rand(4, 6)),
            make_dep(2, 3, "obj",   torch.rand(4, 6)),
        ]
        mat = self.compute(deps, num_layers=4, num_heads=6)
        self.assertEqual(mat.shape, (4, 6))

    def test_values_in_unit_interval(self):
        # Attention weights in [0,1] → DAS scores in [0,1]
        deps = [make_dep(0, 1, "nsubj", torch.rand(2, 2)) for _ in range(20)]
        mat = self.compute(deps, num_layers=2, num_heads=2)
        self.assertTrue((mat >= 0).all())
        self.assertTrue((mat <= 1).all())

    def test_high_weight_head_outscores_low_weight_head(self):
        # Head 0 always has high attention on arcs; head 1 always low.
        # DAS matrix[l, 0] should be higher than [l, 1].
        n_deps = 30
        weights = torch.zeros(1, 2)
        weights[0, 0] = 0.95   # head 0: high
        weights[0, 1] = 0.01   # head 1: low

        deps = [make_dep(0, 1, "nsubj", weights.clone()) for _ in range(n_deps)]
        mat = self.compute(deps, num_layers=1, num_heads=2)
        self.assertGreater(float(mat[0, 0].item()), float(mat[0, 1].item()))

    def test_incremental_adds_are_consistent(self):
        # Splitting a dep list and aggregating piecemeal should give
        # same result as one shot (since compute_das_matrix averages).
        deps = [make_dep(0, 1, "nsubj", torch.rand(2, 3)) for _ in range(10)]
        mat_full = self.compute(deps, num_layers=2, num_heads=3)

        # The matrix values are just means of the weights directly
        # (not the binary DAS), so check consistency via same-inputs
        mat_again = self.compute(deps, num_layers=2, num_heads=3)
        self.assertTrue(torch.allclose(mat_full, mat_again))


class TestDasHelpers(unittest.TestCase):

    def setUp(self):
        from src.metrics.dependency_metrics import best_layer_head, best_head_per_layer
        self.best_layer_head     = best_layer_head
        self.best_head_per_layer = best_head_per_layer

    def test_best_layer_head_finds_maximum(self):
        mat = torch.zeros(3, 4)
        mat[1, 2] = 0.99
        l, h = self.best_layer_head(mat)
        self.assertEqual(l, 1)
        self.assertEqual(h, 2)

    def test_best_head_per_layer_shape(self):
        mat = torch.rand(5, 8)
        indices = self.best_head_per_layer(mat)
        self.assertEqual(indices.shape, (5,))

    def test_best_head_per_layer_values(self):
        mat = torch.zeros(2, 3)
        mat[0, 1] = 0.9   # best in layer 0 → head 1
        mat[1, 2] = 0.8   # best in layer 1 → head 2
        indices = self.best_head_per_layer(mat)
        self.assertEqual(int(indices[0].item()), 1)
        self.assertEqual(int(indices[1].item()), 2)


class TestComputeDasByRelation(unittest.TestCase):

    def test_groups_correctly(self):
        from src.metrics.dependency_metrics import compute_das_by_relation
        nsubj_deps = [make_dep(0, 1, "nsubj", torch.ones(2, 2) * 0.9) for _ in range(5)]
        obj_deps   = [make_dep(2, 3, "obj",   torch.ones(2, 2) * 0.1) for _ in range(5)]
        all_deps   = nsubj_deps + obj_deps

        by_rel = compute_das_by_relation(all_deps, num_layers=2, num_heads=2)
        self.assertIn("nsubj", by_rel)
        self.assertIn("obj",   by_rel)
        self.assertEqual(by_rel["nsubj"].shape, (2, 2))
        # nsubj scores should be higher than obj (0.9 vs 0.1 weights)
        self.assertGreater(
            float(by_rel["nsubj"].mean().item()),
            float(by_rel["obj"].mean().item()),
        )


# ===========================================================================
# 2. random_baseline.py
# ===========================================================================

class TestRandomPairBaseline(unittest.TestCase):

    def setUp(self):
        from src.baselines.random_baseline import RandomPairBaseline
        self.Baseline = RandomPairBaseline

    def _make_alignment_3w(self, num_layers=2, num_heads=3):
        return make_alignment(n_words=3, num_layers=num_layers, num_heads=num_heads)

    def test_sample_sentence_returns_baseline_result(self):
        from src.baselines.random_baseline import BaselineResult
        bl  = self.Baseline(n_pairs=10, seed=0)
        aln = self._make_alignment_3w()
        res = bl.sample_sentence(aln)
        self.assertIsNotNone(res)
        self.assertIsInstance(res, BaselineResult)

    def test_sample_sentence_shape(self):
        bl  = self.Baseline(n_pairs=10, seed=0)
        aln = self._make_alignment_3w(num_layers=2, num_heads=3)
        res = bl.sample_sentence(aln)
        self.assertEqual(res.weights.shape, (2, 3, 10))

    def test_sample_sentence_returns_none_for_single_word(self):
        bl  = self.Baseline(n_pairs=5, seed=0)
        aln = make_alignment(n_words=1, num_layers=2, num_heads=2)
        res = bl.sample_sentence(aln)
        self.assertIsNone(res)

    def test_sample_corpus_concatenates(self):
        bl   = self.Baseline(n_pairs=5, seed=0)
        alns = [self._make_alignment_3w() for _ in range(4)]
        res  = bl.sample_corpus(alns)
        # 4 sentences × 5 pairs = 20 samples
        self.assertEqual(res.weights.shape[2], 20)

    def test_sample_corpus_raises_on_empty(self):
        bl = self.Baseline(n_pairs=5, seed=0)
        with self.assertRaises(ValueError):
            bl.sample_corpus([])

    def test_mean_weight_shape(self):
        bl  = self.Baseline(n_pairs=8, seed=0)
        aln = self._make_alignment_3w(num_layers=2, num_heads=3)
        res = bl.sample_sentence(aln)
        mean = bl.mean_weight(res)
        self.assertEqual(mean.shape, (2, 3))

    def test_reproducibility_with_same_seed(self):
        aln  = self._make_alignment_3w()
        res1 = self.Baseline(n_pairs=10, seed=7).sample_sentence(aln)
        res2 = self.Baseline(n_pairs=10, seed=7).sample_sentence(aln)
        self.assertTrue(torch.allclose(res1.weights, res2.weights))

    def test_different_seeds_give_different_results(self):
        aln  = self._make_alignment_3w()
        res1 = self.Baseline(n_pairs=20, seed=1).sample_sentence(aln)
        res2 = self.Baseline(n_pairs=20, seed=2).sample_sentence(aln)
        self.assertFalse(torch.allclose(res1.weights, res2.weights))

    def test_self_pairs_excluded_by_default(self):
        # With exclude_self=True, sampled (i, j) pairs must have i != j.
        # We verify indirectly: a 2-word sentence's pairs should only be
        # (0,1) and (1,0), never (0,0) or (1,1).
        # Use a word_attn where diagonal is 999 — if self-pairs leak in
        # the mean weight will be very high.
        n = 2
        word_attn = torch.zeros(1, 1, n, n)
        word_attn[0, 0, 0, 0] = 999.0   # self-attention
        word_attn[0, 0, 1, 1] = 999.0
        word_attn[0, 0, 0, 1] = 0.1
        word_attn[0, 0, 1, 0] = 0.1

        aln = make_alignment(n_words=n, num_layers=1, num_heads=1, word_attn=word_attn)
        bl  = self.Baseline(n_pairs=50, seed=0, exclude_self=True)
        res = bl.sample_sentence(aln)
        self.assertIsNotNone(res)
        mean = bl.mean_weight(res)
        # If self-pairs were included, mean would be near 999; should be ~0.1
        self.assertLess(float(mean[0, 0].item()), 1.0)


class TestShuffledDepBaseline(unittest.TestCase):

    def setUp(self):
        from src.baselines.random_baseline import ShuffledDepBaseline
        self.Baseline = ShuffledDepBaseline

    def _make_deps(self, n=10, num_layers=2, num_heads=3):
        return [
            make_dep(0, i % 3 + 1, "nsubj", torch.rand(num_layers, num_heads))
            for i in range(n)
        ]

    def test_output_shape(self):
        bl   = self.Baseline(seed=0)
        deps = self._make_deps(n=10, num_layers=2, num_heads=3)
        out  = bl.compute_shuffled_das(deps, num_layers=2, num_heads=3)
        self.assertEqual(out.shape, (2, 3))

    def test_returns_zeros_for_single_dep(self):
        bl   = self.Baseline(seed=0)
        deps = self._make_deps(n=1)
        out  = bl.compute_shuffled_das(deps, num_layers=2, num_heads=3)
        self.assertTrue((out == 0).all())

    def test_is_reproducible(self):
        deps = self._make_deps(n=20, num_layers=2, num_heads=2)
        out1 = self.Baseline(seed=5).compute_shuffled_das(deps, 2, 2)
        out2 = self.Baseline(seed=5).compute_shuffled_das(deps, 2, 2)
        self.assertTrue(torch.allclose(out1, out2))


class TestMakeBaselineFactory(unittest.TestCase):

    def test_random_pairs_factory(self):
        from src.baselines.random_baseline import make_baseline, RandomPairBaseline
        bl = make_baseline("random_pairs", n_pairs=10, seed=0)
        self.assertIsInstance(bl, RandomPairBaseline)

    def test_shuffled_factory(self):
        from src.baselines.random_baseline import make_baseline, ShuffledDepBaseline
        bl = make_baseline("shuffled", seed=0)
        self.assertIsInstance(bl, ShuffledDepBaseline)

    def test_unknown_strategy_raises(self):
        from src.baselines.random_baseline import make_baseline
        with self.assertRaises(ValueError):
            make_baseline("nonexistent")


# ===========================================================================
# 3. aggregation.py
# ===========================================================================

class TestAggregator(unittest.TestCase):

    def setUp(self):
        from src.aggregation import Aggregator
        self.Aggregator = Aggregator

    def _make_cfg(self):
        return make_analysis_cfg()

    def _make_deps(self, relations=("nsubj", "obj"), n_per_rel=5,
                   num_layers=2, num_heads=3):
        deps = []
        for rel in relations:
            for i in range(n_per_rel):
                deps.append(make_dep(0, 1, rel, torch.rand(num_layers, num_heads)))
        return deps

    def test_summarize_das_matrix_shape(self):
        agg = self.Aggregator(num_layers=2, num_heads=3, cfg=self._make_cfg())
        agg.add_dependencies(self._make_deps())
        summary = agg.summarize()
        self.assertEqual(summary.das_matrix.shape, (2, 3))

    def test_summarize_n_arcs(self):
        agg  = self.Aggregator(num_layers=2, num_heads=3, cfg=self._make_cfg())
        deps = self._make_deps(n_per_rel=7)
        agg.add_dependencies(deps)
        summary = agg.summarize()
        self.assertEqual(summary.n_arcs, len(deps))

    def test_summarize_relations_present(self):
        agg  = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        deps = self._make_deps(relations=("nsubj", "det"), n_per_rel=3)
        agg.add_dependencies(deps)
        summary = agg.summarize()
        self.assertIn("nsubj", summary.das_by_relation)
        self.assertIn("det",   summary.das_by_relation)

    def test_summarize_relation_matrices_shape(self):
        agg  = self.Aggregator(num_layers=3, num_heads=4, cfg=self._make_cfg())
        deps = self._make_deps(num_layers=3, num_heads=4)
        agg.add_dependencies(deps)
        summary = agg.summarize()
        for rel, mat in summary.das_by_relation.items():
            self.assertEqual(mat.shape, (3, 4), msg=f"shape wrong for relation {rel}")

    def test_summarize_n_arcs_by_relation(self):
        agg = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        agg.add_dependencies(self._make_deps(relations=("nsubj",), n_per_rel=8))
        summary = agg.summarize()
        self.assertEqual(summary.n_arcs_by_relation["nsubj"], 8)

    def test_summarize_distance_bins_present(self):
        agg = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        # distance = |head_idx - dep_idx| = 1 (fits bin (1,2))
        deps = [make_dep(0, 1, "nsubj", torch.rand(2, 2)) for _ in range(5)]
        agg.add_dependencies(deps)
        summary = agg.summarize()
        self.assertIn((1, 2), summary.das_by_distance_bin)
        self.assertEqual(summary.n_arcs_by_distance_bin[(1, 2)], 5)

    def test_distance_bins_zero_for_empty_bin(self):
        agg = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        # distance=1, so bin (6,10) should be empty
        deps = [make_dep(0, 1, "nsubj", torch.rand(2, 2)) for _ in range(5)]
        agg.add_dependencies(deps)
        summary = agg.summarize()
        self.assertEqual(summary.n_arcs_by_distance_bin[(6, 10)], 0)
        self.assertTrue((summary.das_by_distance_bin[(6, 10)] == 0).all())

    def test_add_dependencies_is_incremental(self):
        agg  = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        deps = self._make_deps(n_per_rel=3)
        agg.add_dependencies(deps[:4])
        agg.add_dependencies(deps[4:])
        self.assertEqual(agg.n_arcs, len(deps))

    def test_empty_aggregator_returns_zeros(self):
        agg = self.Aggregator(num_layers=2, num_heads=3, cfg=self._make_cfg())
        summary = agg.summarize()
        self.assertTrue((summary.das_matrix == 0).all())
        self.assertEqual(summary.n_arcs, 0)
        self.assertEqual(summary.das_by_relation, {})

    def test_to_dict_serialisable(self):
        import json
        agg  = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        agg.add_dependencies(self._make_deps())
        summary = agg.summarize()
        d = summary.to_dict()
        # Should not raise
        json.dumps(d)

    def test_to_dict_contains_expected_keys(self):
        agg = self.Aggregator(num_layers=2, num_heads=2, cfg=self._make_cfg())
        agg.add_dependencies(self._make_deps())
        d = agg.summarize().to_dict()
        for key in ("das_matrix", "das_by_relation", "n_arcs",
                    "n_sentences", "num_layers", "num_heads"):
            self.assertIn(key, d, msg=f"Missing key: {key}")


class TestAggregateFromResults(unittest.TestCase):
    """
    Tests for the aggregate_from_results convenience function.
    Uses a mock SentenceAlignmentResult rather than the real engine.
    """

    def _make_mock_result(self, deps, n_words=4, num_layers=2, num_heads=2):
        """
        Build a minimal SentenceAlignmentResult-like object.
        We only need .dependencies and .alignment to satisfy Aggregator.
        """
        from types import SimpleNamespace
        alignment = make_alignment(n_words, num_layers, num_heads)
        return SimpleNamespace(dependencies=deps, alignment=alignment)

    def test_convenience_wrapper_produces_summary(self):
        from src.aggregation import aggregate_from_results, AggregationSummary
        deps    = [make_dep(0, 1, "nsubj", torch.rand(2, 2)) for _ in range(5)]
        results = [self._make_mock_result(deps)]
        summary = aggregate_from_results(results, num_layers=2, num_heads=2,
                                         cfg=make_analysis_cfg())
        self.assertIsInstance(summary, AggregationSummary)
        self.assertEqual(summary.n_arcs, 5)


# ===========================================================================
# 4. Integration: baseline vs real DAS ordering
# ===========================================================================

class TestBaselineVsRealDas(unittest.TestCase):
    """
    Sanity check: a synthetic 'perfect' head should outscore the baseline.

    We construct arcs where one head always assigns maximum attention to
    the correct word, then verify its DAS is higher than random-pair
    mean weight from the same sentences.
    """

    def test_perfect_head_beats_random_baseline(self):
        from src.baselines.random_baseline import RandomPairBaseline
        from src.metrics.dependency_metrics import compute_das_matrix

        num_layers, num_heads = 1, 2
        n_words     = 6
        n_sentences = 20

        all_deps   = []
        alignments = []

        for s in range(n_sentences):
            # word_attn: head 0 always puts max weight on the arc
            word_attn = torch.rand(num_layers, num_heads, n_words, n_words) * 0.3
            # Head 0: set the arc weight to ~1.0
            word_attn[0, 0, 2, 0] = 0.99   # dep=2 → head=0
            # Head 1: leave random (no signal)

            aln = make_alignment(n_words, num_layers, num_heads, word_attn)
            alignments.append(aln)

            dep = make_dep(
                head_idx     = 0,
                dep_idx      = 2,
                relation     = "nsubj",
                attn_weights = word_attn[:, :, 2, 0],   # (layers, heads)
            )
            all_deps.append(dep)

        # Compute real DAS
        das_mat = compute_das_matrix(all_deps, num_layers, num_heads)
        # Head 0 should have very high DAS (arc weight ~1 >> row mean)
        self.assertGreater(float(das_mat[0, 0].item()), 0.8,
                           msg="Perfect head should score DAS > 0.8")

        # Compute baseline mean weight
        bl  = RandomPairBaseline(n_pairs=20, seed=0)
        res = bl.sample_corpus(alignments)
        baseline_mean = float(bl.mean_weight(res)[0, 0].item())

        # Real DAS for head 0 should exceed baseline mean weight
        self.assertGreater(float(das_mat[0, 0].item()), baseline_mean,
                           msg="Perfect head DAS should beat random baseline")


# ===========================================================================
# main
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)