from __future__ import annotations

import sys
import math
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment.dependency_alignment import AlignedDependency
from src.aggregation import AggregationSummary
from src.config import AnalysisConfig
from src.preprocessing.ud_parser import Sentence, Token
from src.alignment.tokenizer_alignment import TokenizerAlignment


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def make_dep(
    head_idx: int,
    dep_idx: int,
    relation: str,
    attn_weights: torch.Tensor,
    sent_id: str = "s0",
    distance: int = None,
) -> AlignedDependency:
    return AlignedDependency(
        sent_id=sent_id,
        head_idx=head_idx,
        dep_idx=dep_idx,
        relation=relation,
        distance=distance if distance is not None else abs(head_idx - dep_idx),
        attn_weights=attn_weights,
    )


def make_summary(
    num_layers: int,
    num_heads: int,
    das_by_relation: Dict[str, torch.Tensor],
    n_arcs_by_relation: Dict[str, int] = None,
    distance_bins=None,
) -> AggregationSummary:
    bins = distance_bins or [(1, 2), (3, 5), (6, 10), (11, 9999)]
    total_arcs = sum((n_arcs_by_relation or {}).values()) or 10

    # Build corpus DAS as mean of all relation matrices
    if das_by_relation:
        stacked = torch.stack(list(das_by_relation.values()), dim=0)
        das_matrix = stacked.mean(dim=0)
    else:
        das_matrix = torch.zeros(num_layers, num_heads)

    return AggregationSummary(
        das_matrix=das_matrix,
        das_by_relation=das_by_relation,
        das_by_distance_bin={b: torch.zeros(num_layers, num_heads) for b in bins},
        n_sentences=10,
        n_arcs=total_arcs,
        n_arcs_by_relation=n_arcs_by_relation or {r: 10 for r in das_by_relation},
        n_arcs_by_distance_bin={b: 0 for b in bins},
        num_layers=num_layers,
        num_heads=num_heads,
    )


def make_cfg(bins=None) -> AnalysisConfig:
    return AnalysisConfig(
        distance_bins=bins or [(1, 2), (3, 5), (6, 10), (11, 9999)]
    )


# ===========================================================================
# 1. head_specialization.py
# ===========================================================================

class TestHeadSpecialization(unittest.TestCase):

    def setUp(self):
        from src.analysis.head_specialization import compute_head_specialization
        self.compute = compute_head_specialization

    def _make_summary_with_specialist(self, num_layers=2, num_heads=3):
        """
        Construct a summary where head (0, 1) clearly specialises in 'nsubj':
        it has high DAS for nsubj and low for everything else.
        """
        nsubj_mat = torch.zeros(num_layers, num_heads)
        nsubj_mat[0, 1] = 0.9   # layer 0, head 1 → specialist

        obj_mat = torch.full((num_layers, num_heads), 0.2)
        det_mat = torch.full((num_layers, num_heads), 0.2)

        return make_summary(
            num_layers=num_layers,
            num_heads=num_heads,
            das_by_relation={"nsubj": nsubj_mat, "obj": obj_mat, "det": det_mat},
        )

    def test_returns_specialization_report(self):
        from src.analysis.head_specialization import SpecializationReport
        summary = self._make_summary_with_specialist()
        report  = self.compute(summary)
        self.assertIsInstance(report, SpecializationReport)

    def test_specialization_matrix_shape(self):
        summary = self._make_summary_with_specialist(num_layers=2, num_heads=3)
        report  = self.compute(summary)
        # (layers, heads, num_relations) — 3 relations
        self.assertEqual(report.specialization_matrix.shape, (2, 3, 3))

    def test_relations_list_is_sorted(self):
        summary = self._make_summary_with_specialist()
        report  = self.compute(summary)
        self.assertEqual(report.relations, sorted(report.relations))

    def test_specialist_head_appears_in_top_heads(self):
        summary = self._make_summary_with_specialist()
        report  = self.compute(summary, threshold=0.0)
        nsubj_heads = report.top_k_for_relation("nsubj", k=5)
        layers_heads = [(h.layer, h.head) for h in nsubj_heads]
        self.assertIn((0, 1), layers_heads,
                      msg="Head (L0, H1) should be top nsubj specialist")

    def test_specialist_has_highest_spec_score(self):
        summary = self._make_summary_with_specialist()
        report  = self.compute(summary, threshold=0.0)
        nsubj_heads = report.top_k_for_relation("nsubj", k=1)
        self.assertTrue(len(nsubj_heads) > 0)
        best = nsubj_heads[0]
        self.assertEqual((best.layer, best.head), (0, 1))

    def test_spec_score_is_positive_for_specialist(self):
        summary = self._make_summary_with_specialist()
        report  = self.compute(summary, threshold=0.0)
        nsubj_heads = report.top_k_for_relation("nsubj")
        if nsubj_heads:
            self.assertGreater(nsubj_heads[0].spec_score, 0.0)

    def test_spec_scores_sum_to_zero_per_head(self):
        """
        For any (layer, head), specialization scores must sum to 0
        across all relations (by construction: DAS - mean(DAS)).
        """
        summary = self._make_summary_with_specialist(num_layers=3, num_heads=4)
        report  = self.compute(summary, threshold=-999.0)
        spec    = report.specialization_matrix  # (L, H, R)
        sums    = spec.sum(dim=2)               # (L, H)
        self.assertTrue(
            torch.allclose(sums, torch.zeros_like(sums), atol=1e-5),
            msg="Spec scores must sum to 0 per (layer, head)"
        )

    def test_empty_relations_returns_empty_report(self):
        summary = make_summary(2, 3, das_by_relation={})
        report  = self.compute(summary)
        self.assertEqual(report.relations, [])
        self.assertEqual(report.top_heads, {})

    def test_top_k_is_respected(self):
        summary = self._make_summary_with_specialist(num_layers=4, num_heads=6)
        report  = self.compute(summary, threshold=0.0, top_k=2)
        for rel in report.relations:
            self.assertLessEqual(len(report.top_k_for_relation(rel)), 2)

    def test_threshold_filters_weak_specialists(self):
        summary = self._make_summary_with_specialist()
        report_strict = self.compute(summary, threshold=0.5)
        report_loose  = self.compute(summary, threshold=0.0)
        # Strict threshold should have <= heads than loose
        for rel in report_strict.relations:
            self.assertLessEqual(
                len(report_strict.top_k_for_relation(rel, k=100)),
                len(report_loose.top_k_for_relation(rel, k=100)),
            )

    def test_top_heads_sorted_descending(self):
        summary = self._make_summary_with_specialist(num_layers=3, num_heads=4)
        report  = self.compute(summary, threshold=0.0)
        for rel in report.relations:
            heads = report.top_k_for_relation(rel, k=100)
            scores = [h.spec_score for h in heads]
            self.assertEqual(scores, sorted(scores, reverse=True))


# ===========================================================================
# 2. relation_analysis.py
# ===========================================================================

class TestRelationAnalysis(unittest.TestCase):

    def setUp(self):
        from src.analysis.relation_analysis import analyse_relations, rank_relations_by_das
        self.analyse = analyse_relations
        self.rank    = rank_relations_by_das

    def _make_summary(self):
        nsubj = torch.zeros(3, 4)
        nsubj[1, 2] = 0.85   # best head for nsubj
        obj   = torch.full((3, 4), 0.3)
        det   = torch.full((3, 4), 0.15)
        return make_summary(
            num_layers=3,
            num_heads=4,
            das_by_relation={"nsubj": nsubj, "obj": obj, "det": det},
            n_arcs_by_relation={"nsubj": 50, "obj": 40, "det": 20},
        )

    def test_returns_relation_summaries(self):
        from src.analysis.relation_analysis import RelationSummary
        summary = self._make_summary()
        result  = self.analyse(summary)
        for rel, rs in result.items():
            self.assertIsInstance(rs, RelationSummary)

    def test_all_relations_present(self):
        summary = self._make_summary()
        result  = self.analyse(summary, min_arcs=1)
        self.assertIn("nsubj", result)
        self.assertIn("obj",   result)
        self.assertIn("det",   result)

    def test_min_arcs_filters_sparse_relations(self):
        # det has 5 arcs — should be filtered with min_arcs=10
        summary = make_summary(
            num_layers=2, num_heads=3,
            das_by_relation={"nsubj": torch.rand(2, 3), "det": torch.rand(2, 3)},
            n_arcs_by_relation={"nsubj": 50, "det": 5},
        )
        result = self.analyse(summary, min_arcs=10)
        self.assertIn("nsubj", result)
        self.assertNotIn("det", result)

    def test_best_layer_head_is_correct(self):
        summary = self._make_summary()
        result  = self.analyse(summary)
        rs      = result["nsubj"]
        self.assertEqual(rs.best_layer, 1)
        self.assertEqual(rs.best_head,  2)
        self.assertAlmostEqual(rs.best_das, 0.85, places=4)

    def test_sorted_by_best_das_descending(self):
        summary = self._make_summary()
        result  = self.analyse(summary)
        das_values = [rs.best_das for rs in result.values()]
        self.assertEqual(das_values, sorted(das_values, reverse=True))

    def test_mean_das_less_than_or_equal_best_das(self):
        summary = self._make_summary()
        result  = self.analyse(summary)
        for rel, rs in result.items():
            self.assertLessEqual(rs.mean_das, rs.best_das + 1e-6,
                                 msg=f"mean_das > best_das for {rel}")

    def test_rank_relations_by_das_order(self):
        summary = self._make_summary()
        result  = self.analyse(summary)
        ranking = self.rank(result)
        das_vals = [v for _, v in ranking]
        self.assertEqual(das_vals, sorted(das_vals, reverse=True))

    def test_n_arcs_is_correct(self):
        summary = self._make_summary()
        result  = self.analyse(summary)
        self.assertEqual(result["nsubj"].n_arcs, 50)
        self.assertEqual(result["obj"].n_arcs,   40)

    def test_empty_summary_returns_empty(self):
        summary = make_summary(2, 3, {})
        result  = self.analyse(summary)
        self.assertEqual(result, {})


# ===========================================================================
# 3. distance_binning.py
# ===========================================================================

class TestDistanceBinning(unittest.TestCase):

    def setUp(self):
        from src.analysis.distance_binning import (
            assign_bin, bin_dependencies,
            compute_distance_bin_stats, bin_label,
        )
        self.assign_bin   = assign_bin
        self.bin_deps     = bin_dependencies
        self.bin_stats    = compute_distance_bin_stats
        self.bin_label    = bin_label
        self.BINS = [(1, 2), (3, 5), (6, 10), (11, 9999)]

    def _make_deps(self, distances):
        return [
            make_dep(0, d, "nsubj",
                     torch.rand(2, 3),
                     distance=d)
            for d in distances
        ]

    def test_assign_bin_correct(self):
        self.assertEqual(self.assign_bin(1,  self.BINS), (1, 2))
        self.assertEqual(self.assign_bin(2,  self.BINS), (1, 2))
        self.assertEqual(self.assign_bin(3,  self.BINS), (3, 5))
        self.assertEqual(self.assign_bin(5,  self.BINS), (3, 5))
        self.assertEqual(self.assign_bin(6,  self.BINS), (6, 10))
        self.assertEqual(self.assign_bin(10, self.BINS), (6, 10))
        self.assertEqual(self.assign_bin(11, self.BINS), (11, 9999))
        self.assertEqual(self.assign_bin(100, self.BINS),(11, 9999))

    def test_assign_bin_returns_none_outside_all_bins(self):
        bins = [(3, 5)]
        self.assertIsNone(self.assign_bin(1, bins))
        self.assertIsNone(self.assign_bin(6, bins))

    def test_bin_dependencies_all_bins_present(self):
        deps   = self._make_deps([1, 3, 7, 15])
        result = self.bin_deps(deps, self.BINS)
        for b in self.BINS:
            self.assertIn(b, result)

    def test_bin_dependencies_correct_assignment(self):
        deps   = self._make_deps([1, 2, 4, 8, 20])
        result = self.bin_deps(deps, self.BINS)
        self.assertEqual(len(result[(1, 2)]),    2)   # dist 1 and 2
        self.assertEqual(len(result[(3, 5)]),    1)   # dist 4
        self.assertEqual(len(result[(6, 10)]),   1)   # dist 8
        self.assertEqual(len(result[(11, 9999)]),1)   # dist 20

    def test_bin_dependencies_empty_input(self):
        result = self.bin_deps([], self.BINS)
        for b in self.BINS:
            self.assertEqual(result[b], [])

    def test_compute_bin_stats_shape(self):
        deps  = self._make_deps([1, 3, 7, 15])
        stats = self.bin_stats(deps, self.BINS, num_layers=2, num_heads=3)
        for b, s in stats.items():
            self.assertEqual(s.das_matrix.shape, (2, 3))

    def test_compute_bin_stats_n_arcs(self):
        deps  = self._make_deps([1, 1, 3, 7])
        stats = self.bin_stats(deps, self.BINS, num_layers=2, num_heads=2)
        self.assertEqual(stats[(1, 2)].n_arcs,  2)
        self.assertEqual(stats[(3, 5)].n_arcs,  1)
        self.assertEqual(stats[(6, 10)].n_arcs, 1)
        self.assertEqual(stats[(11, 9999)].n_arcs, 0)

    def test_compute_bin_stats_zero_for_empty_bin(self):
        deps  = self._make_deps([1, 2])   # only bin (1,2) has data
        stats = self.bin_stats(deps, self.BINS, num_layers=2, num_heads=2)
        self.assertTrue((stats[(3, 5)].das_matrix == 0).all())

    def test_bin_label_formatting(self):
        self.assertEqual(self.bin_label((1, 2)),    "1–2")
        self.assertEqual(self.bin_label((3, 5)),    "3–5")
        self.assertEqual(self.bin_label((11, 9999)),"11+")

    def test_mean_distance_within_bin_range(self):
        deps  = self._make_deps([3, 4, 5])
        stats = self.bin_stats(deps, self.BINS, num_layers=2, num_heads=2)
        md = stats[(3, 5)].mean_distance
        self.assertGreaterEqual(md, 3.0)
        self.assertLessEqual(md,    5.0)


# ===========================================================================
# 4. distance_analysis.py
# ===========================================================================

class TestDistanceAnalysis(unittest.TestCase):

    def setUp(self):
        from src.analysis.distance_analysis import (
            analyse_distance, das_vs_distance_matrix
        )
        self.analyse   = analyse_distance
        self.das_mat   = das_vs_distance_matrix
        self.BINS      = [(1, 2), (3, 5), (6, 10), (11, 9999)]
        self.NUM_LAYERS = 3
        self.NUM_HEADS  = 4

    def _make_deps(self, distances):
        return [
            make_dep(0, d, "nsubj",
                     torch.rand(self.NUM_LAYERS, self.NUM_HEADS),
                     distance=d)
            for d in distances
        ]

    def test_returns_distance_analysis_result(self):
        from src.analysis.distance_analysis import DistanceAnalysisResult
        deps   = self._make_deps([1, 3, 7, 15])
        result = self.analyse(deps, self.NUM_LAYERS, self.NUM_HEADS, make_cfg())
        self.assertIsInstance(result, DistanceAnalysisResult)

    def test_all_layer_head_curves_present(self):
        deps   = self._make_deps([1, 3, 7])
        result = self.analyse(deps, self.NUM_LAYERS, self.NUM_HEADS, make_cfg())
        for l in range(self.NUM_LAYERS):
            for h in range(self.NUM_HEADS):
                self.assertIn((l, h), result.curves)

    def test_curve_bin_count_matches_config(self):
        deps   = self._make_deps([1, 3])
        result = self.analyse(deps, self.NUM_LAYERS, self.NUM_HEADS, make_cfg())
        for curve in result.curves.values():
            self.assertEqual(len(curve.das_values), len(self.BINS))
            self.assertEqual(len(curve.bin_keys),   len(self.BINS))
            self.assertEqual(len(curve.n_arcs),     len(self.BINS))

    def test_bin_labels_correct(self):
        deps   = self._make_deps([1])
        result = self.analyse(deps, 1, 1, make_cfg())
        curve  = result.curve_for(0, 0)
        self.assertEqual(curve.bin_labels[0],  "1–2")
        self.assertEqual(curve.bin_labels[-1], "11+")

    def test_peak_bin_returns_bin_key(self):
        deps   = self._make_deps([1, 1, 1, 3])  # most in (1,2)
        result = self.analyse(deps, 2, 2, make_cfg())
        # Just check it returns a valid bin key
        peak = result.curve_for(0, 0).peak_bin()
        self.assertIn(peak, self.BINS)

    def test_das_vs_distance_matrix_shape(self):
        deps   = self._make_deps([1, 3, 7, 15])
        result = self.analyse(deps, self.NUM_LAYERS, self.NUM_HEADS, make_cfg())
        mat    = self.das_mat(result, self.NUM_LAYERS, self.NUM_HEADS)
        self.assertEqual(mat.shape, (self.NUM_LAYERS, self.NUM_HEADS, len(self.BINS)))

    def test_empty_bin_has_zero_das(self):
        # Only distance=1 data → bins (3,5), (6,10), (11,9999) should be 0
        deps   = self._make_deps([1, 1, 1])
        result = self.analyse(deps, 2, 2, make_cfg())
        mat    = self.das_mat(result, 2, 2)
        # bin index 1 is (3,5)
        self.assertTrue((mat[:, :, 1] == 0).all())

    def test_short_range_heads_classification(self):
        # Construct arcs only in distance bin (1,2) so all heads
        # should have their peak in the first bin
        deps   = self._make_deps([1] * 20)
        result = self.analyse(deps, 2, 2, make_cfg())
        short  = result.short_range_heads(short_bins=1)
        # All or most heads should be classified as short-range
        self.assertGreater(len(short), 0)

    def test_long_range_heads_and_short_range_are_complementary(self):
        deps  = self._make_deps([1, 3, 7, 15])
        result = self.analyse(deps, 2, 2, make_cfg())
        short  = set(result.short_range_heads())
        long_  = set(result.long_range_heads())
        all_lh = set(result.curves.keys())
        self.assertEqual(short | long_, all_lh)
        self.assertEqual(short & long_, set())

    def test_n_arcs_per_bin_matches_input(self):
        deps   = self._make_deps([1, 1, 3, 7])
        result = self.analyse(deps, 2, 2, make_cfg())
        stats  = result.bin_stats
        self.assertEqual(stats[(1, 2)].n_arcs,   2)
        self.assertEqual(stats[(3, 5)].n_arcs,   1)
        self.assertEqual(stats[(6, 10)].n_arcs,  1)
        self.assertEqual(stats[(11, 9999)].n_arcs, 0)


# ===========================================================================
# 5. statistical_tests.py
# ===========================================================================

class TestWilcoxonSignedRank(unittest.TestCase):

    def setUp(self):
        from src.analysis.statistical_tests import wilcoxon_signed_rank
        self.test_fn = wilcoxon_signed_rank

    def test_returns_tuple_of_two_floats(self):
        real = [0.8] * 20
        base = [0.2] * 20
        stat, p = self.test_fn(real, base)
        self.assertIsInstance(stat, (int, float))   # W can be int sum
        self.assertIsInstance(p,    float)

    def test_p_value_in_unit_interval(self):
        real = [0.8, 0.7, 0.9, 0.6, 0.8, 0.7, 0.9, 0.6, 0.8, 0.7,
                0.8, 0.7, 0.9, 0.6, 0.8, 0.7, 0.9, 0.6, 0.8, 0.7]
        base = [0.3] * 20
        _, p = self.test_fn(real, base)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p,    1.0)

    def test_significant_when_real_clearly_higher(self):
        # Real >> baseline → should be significant (small p)
        real = [0.9] * 50
        base = [0.1] * 50
        _, p = self.test_fn(real, base)
        self.assertLess(p, 0.01)

    def test_not_significant_when_samples_equal(self):
        vals = [0.5] * 30
        _, p = self.test_fn(vals, vals)
        # Equal samples → p should be 1.0 (no differences)
        self.assertEqual(p, 1.0)

    def test_too_few_observations_returns_nonsig(self):
        _, p = self.test_fn([0.9, 0.8], [0.1, 0.2])
        self.assertEqual(p, 1.0)

    def test_handles_empty_input(self):
        _, p = self.test_fn([], [0.5] * 10)
        self.assertEqual(p, 1.0)


class TestPermutationTest(unittest.TestCase):

    def setUp(self):
        from src.analysis.statistical_tests import permutation_test
        self.test_fn = permutation_test

    def test_returns_two_floats(self):
        real = [0.8] * 20
        base = [0.3] * 20
        diff, p = self.test_fn(real, base, n_permutations=100, seed=0)
        self.assertIsInstance(diff, float)
        self.assertIsInstance(p,    float)

    def test_p_value_in_unit_interval(self):
        real = [0.7] * 15
        base = [0.3] * 15
        _, p = self.test_fn(real, base, n_permutations=200, seed=0)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p,    1.0)

    def test_significant_for_large_difference(self):
        # With very separated distributions, permutation p should be small
        real = [0.95] * 30
        base = [0.05] * 30
        _, p = self.test_fn(real, base, n_permutations=500, seed=42)
        self.assertLess(p, 0.05)

    def test_observed_diff_sign(self):
        # real > base → diff should be positive
        real = [0.8] * 10
        base = [0.3] * 10
        diff, _ = self.test_fn(real, base)
        self.assertGreater(diff, 0.0)

    def test_reproducibility(self):
        real = [0.6, 0.7, 0.8, 0.5] * 5
        base = [0.3, 0.4, 0.2, 0.4] * 5
        d1, p1 = self.test_fn(real, base, n_permutations=100, seed=7)
        d2, p2 = self.test_fn(real, base, n_permutations=100, seed=7)
        self.assertEqual(d1, d2)
        self.assertEqual(p1, p2)

    def test_empty_input(self):
        diff, p = self.test_fn([], [0.5] * 10)
        self.assertEqual(diff, 0.0)
        self.assertEqual(p,    1.0)


class TestCohensD(unittest.TestCase):

    def setUp(self):
        from src.analysis.statistical_tests import cohens_d
        self.cohens_d = cohens_d

    def test_zero_for_identical_samples(self):
        vals = [0.5] * 10
        self.assertAlmostEqual(self.cohens_d(vals, vals), 0.0, places=5)

    def test_large_for_separated_samples(self):
        s1 = [0.9] * 20
        s2 = [0.1] * 20
        d  = self.cohens_d(s1, s2)
        # Zero-variance separated samples → very large or inf effect size
        self.assertTrue(abs(d) > 2.0 or math.isinf(d),
                        msg=f"Expected large effect size, got {d}")

    def test_sign_reflects_direction(self):
        # s1 > s2 → positive d (or +inf for zero-variance samples)
        s1 = [0.8] * 15
        s2 = [0.2] * 15
        d  = self.cohens_d(s1, s2)
        self.assertTrue(d > 0 or (math.isinf(d) and d > 0),
                        msg=f"Expected positive d, got {d}")

    def test_returns_zero_for_too_small_samples(self):
        self.assertEqual(self.cohens_d([0.5], [0.5]), 0.0)


class TestTestAllHeads(unittest.TestCase):

    def setUp(self):
        from src.analysis.statistical_tests import test_all_heads, significant_heads
        self.test_all   = test_all_heads
        self.sig_heads  = significant_heads

    def _make_deps(self, n=50, num_layers=2, num_heads=2,
                   high_layer=0, high_head=0, high_val=0.9, low_val=0.3):
        deps = []
        for _ in range(n):
            w = torch.full((num_layers, num_heads), low_val)
            w[high_layer, high_head] = high_val
            deps.append(make_dep(0, 1, "nsubj", w))
        return deps

    def _make_baseline(self, num_layers, num_heads, n=50, val=0.3):
        return {
            (l, h): [val] * n
            for l in range(num_layers)
            for h in range(num_heads)
        }

    def test_output_has_entry_for_every_head(self):
        deps     = self._make_deps()
        baseline = self._make_baseline(2, 2)
        results  = self.test_all(deps, baseline, num_layers=2, num_heads=2)
        for l in range(2):
            for h in range(2):
                self.assertIn((l, h), results)

    def test_test_result_fields_present(self):
        from src.analysis.statistical_tests import TestResult
        deps    = self._make_deps()
        bl      = self._make_baseline(2, 2)
        results = self.test_all(deps, bl, 2, 2)
        r       = results[(0, 0)]
        self.assertIsInstance(r, TestResult)
        self.assertIsInstance(r.p_value,    float)
        self.assertIsInstance(r.significant,bool)
        self.assertIsInstance(r.effect_size,float)

    def test_p_value_in_unit_interval(self):
        deps    = self._make_deps()
        bl      = self._make_baseline(2, 2)
        results = self.test_all(deps, bl, 2, 2)
        for r in results.values():
            self.assertGreaterEqual(r.p_value, 0.0)
            self.assertLessEqual(r.p_value,    1.0)

    def test_perfect_head_is_significant(self):
        # Head (0,0) always has 0.95, baseline is 0.1 → should be significant
        deps = self._make_deps(n=60, high_val=0.95, low_val=0.1)
        bl   = self._make_baseline(2, 2, val=0.1)
        results = self.test_all(deps, bl, 2, 2, alpha=0.05,
                                 method="wilcoxon", correct=False)
        self.assertTrue(results[(0, 0)].significant,
                        msg="Perfect head should be significant")

    def test_bonferroni_reduces_significant_heads(self):
        deps = self._make_deps(n=60, high_val=0.95, low_val=0.1)
        bl   = self._make_baseline(2, 2, val=0.1)
        results_no_corr = self.test_all(deps, bl, 2, 2, correct=False)
        results_corr    = self.test_all(deps, bl, 2, 2, correct=True)
        sig_no   = sum(1 for r in results_no_corr.values() if r.significant)
        sig_corr = sum(1 for r in results_corr.values()    if r.significant)
        self.assertGreaterEqual(sig_no, sig_corr,
                                msg="Bonferroni must not increase significant count")

    def test_significant_heads_filter(self):
        deps = self._make_deps(n=60, high_val=0.95, low_val=0.1)
        bl   = self._make_baseline(2, 2, val=0.1)
        results = self.test_all(deps, bl, 2, 2, correct=False)
        sig     = self.sig_heads(results)
        for lh in sig:
            self.assertTrue(results[lh].significant)

    def test_no_baseline_returns_nonsignificant(self):
        deps    = self._make_deps(n=20)
        results = self.test_all(deps, {}, 2, 2)
        for r in results.values():
            self.assertFalse(r.significant)

    def test_permutation_method_works(self):
        deps    = self._make_deps(n=30, high_val=0.9, low_val=0.2)
        bl      = self._make_baseline(2, 2, val=0.2)
        results = self.test_all(deps, bl, 2, 2, method="permutation",
                                 correct=False, alpha=0.05)
        for r in results.values():
            self.assertGreaterEqual(r.p_value, 0.0)
            self.assertLessEqual(r.p_value,    1.0)


# ===========================================================================
# 6. Integration: full Phase 5 pipeline on synthetic data
# ===========================================================================

class TestPhase5Integration(unittest.TestCase):
    """
    End-to-end: build an AggregationSummary with controlled structure,
    run all five analysis modules, verify the outputs are consistent.
    """

    def setUp(self):
        self.num_layers = 4
        self.num_heads  = 6
        self.BINS       = [(1, 2), (3, 5), (6, 10), (11, 9999)]
        self.cfg        = make_cfg(self.BINS)

        # nsubj head: layer 2, head 3 is the clear specialist
        nsubj = torch.full((self.num_layers, self.num_heads), 0.2)
        nsubj[2, 3] = 0.85
        obj   = torch.full((self.num_layers, self.num_heads), 0.3)
        det   = torch.full((self.num_layers, self.num_heads), 0.25)

        self.summary = make_summary(
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            das_by_relation={"nsubj": nsubj, "obj": obj, "det": det},
            n_arcs_by_relation={"nsubj": 100, "obj": 80, "det": 60},
        )

        # Deps for distance and statistical analysis
        self.deps = []
        for d in [1, 1, 2, 3, 4, 7, 8, 15, 20]:
            w = torch.full((self.num_layers, self.num_heads), 0.3)
            w[2, 3] = 0.85
            self.deps.append(make_dep(0, d, "nsubj", w, distance=d))

    def test_head_specialization_finds_nsubj_specialist(self):
        from src.analysis.head_specialization import compute_head_specialization
        report = compute_head_specialization(self.summary, threshold=0.0)
        best   = report.top_k_for_relation("nsubj", k=1)
        self.assertTrue(len(best) > 0)
        self.assertEqual((best[0].layer, best[0].head), (2, 3))

    def test_relation_analysis_nsubj_is_best(self):
        from src.analysis.relation_analysis import analyse_relations
        result = analyse_relations(self.summary, min_arcs=1)
        ranked = list(result.keys())
        self.assertEqual(ranked[0], "nsubj",
                         msg="nsubj should rank first by best DAS")

    def test_distance_analysis_bins_match_deps(self):
        from src.analysis.distance_analysis import analyse_distance
        result = analyse_distance(
            self.deps, self.num_layers, self.num_heads, self.cfg
        )
        # bins (1,2) should have arcs with distance 1,1,2
        self.assertEqual(result.bin_stats[(1, 2)].n_arcs, 3)

    def test_statistical_test_specialist_is_significant(self):
        from src.analysis.statistical_tests import test_all_heads
        baseline = {
            (l, h): [0.3] * len(self.deps)
            for l in range(self.num_layers)
            for h in range(self.num_heads)
        }
        results = test_all_heads(
            self.deps, baseline,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            alpha=0.05, correct=False
        )
        # Head (2,3) has high weights → should be significant
        self.assertTrue(results[(2, 3)].significant,
                        msg="Specialist head (2,3) should be significant")

    def test_das_vs_distance_tensor_consistent(self):
        from src.analysis.distance_analysis import analyse_distance, das_vs_distance_matrix
        result = analyse_distance(
            self.deps, self.num_layers, self.num_heads, self.cfg
        )
        mat = das_vs_distance_matrix(result, self.num_layers, self.num_heads)
        self.assertEqual(mat.shape,
                         (self.num_layers, self.num_heads, len(self.BINS)))
        # Tensor should be non-negative
        self.assertTrue((mat >= 0).all())


# ===========================================================================
# main
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)