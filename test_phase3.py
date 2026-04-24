from __future__ import annotations

import sys
import unittest
from typing import Dict, List, Optional

import torch


# ---------------------------------------------------------------------------
# Helper: build a minimal Sentence
# ---------------------------------------------------------------------------

def make_sentence(words, deps):
    """Create a minimal Sentence-like object for testing."""
    from src.preprocessing.ud_parser import Sentence, Token
    tokens = []
    for i, w in enumerate(words):
        tokens.append(Token(idx=i+1, form=w, lemma=w, upos="X", head=0, deprel="root"))
    # Override with real dep structure
    sent = Sentence(sent_id="test_01", text=" ".join(words), tokens=tokens)
    # Patch dependencies via token heads
    for (h0, d0, rel) in deps:
        sent.tokens[d0].head   = h0 + 1   # back to 1-based
        sent.tokens[d0].deprel = rel
    return sent


# ===========================================================================
# 1. wordpiece_mapping.py tests
# ===========================================================================

class TestWordpieceMapping(unittest.TestCase):

    def setUp(self):
        from src.alignment.wordpiece_mapping import (
            build_word_to_token_mapping,
            build_token_to_word_mapping,
            get_token_span,
            get_first_token,
            validate_mapping,
        )
        self.build     = build_word_to_token_mapping
        self.inverse   = build_token_to_word_mapping
        self.span      = get_token_span
        self.first     = get_first_token
        self.validate  = validate_mapping

    def test_basic_single_subword(self):
        # [CLS] w0 w1 w2 [SEP]
        word_ids = [None, 0, 1, 2, None]
        m = self.build(word_ids)
        self.assertEqual(m, {0: [1], 1: [2], 2: [3]})

    def test_multi_subword_word(self):
        # [CLS] w0 w1_a w1_b w2 [SEP]
        word_ids = [None, 0, 1, 1, 2, None]
        m = self.build(word_ids)
        self.assertEqual(m[1], [2, 3])

    def test_all_special_tokens_excluded(self):
        word_ids = [None, None, None]
        m = self.build(word_ids)
        self.assertEqual(m, {})

    def test_number_multi_piece(self):
        # "2023" → ["202", "3"] common in BERT
        word_ids = [None, 0, 0, 1, None]
        m = self.build(word_ids)
        self.assertEqual(m[0], [1, 2])
        self.assertEqual(m[1], [3])

    def test_get_first_token(self):
        word_ids = [None, 0, 1, 1, 2, None]
        m = self.build(word_ids)
        self.assertEqual(self.first(1, m), 2)   # first of [2, 3]
        self.assertIsNone(self.first(99, m))     # absent word

    def test_validate_no_warnings_on_correct(self):
        word_ids = [None, 0, 1, 2, None]
        m = self.build(word_ids)
        self.assertEqual(self.validate(m, 3), [])

    def test_validate_warns_missing_word(self):
        # word 2 is missing (truncated)
        word_ids = [None, 0, 1, None]
        m = self.build(word_ids)
        warnings = self.validate(m, 3)
        self.assertTrue(any("have no token mapping" in w for w in warnings))

    def test_inverse_mapping(self):
        word_ids = [None, 0, 1, 1, 2, None]
        inv = self.inverse(word_ids)
        self.assertIsNone(inv[0])
        self.assertEqual(inv[2], 1)
        self.assertEqual(inv[3], 1)


# ===========================================================================
# 2. alignment_utils.py tests
# ===========================================================================

class TestAlignmentUtils(unittest.TestCase):

    def setUp(self):
        from src.alignment.alignment_utils import (
            aggregate_subword_attention,
            aggregate_batch_attention,
            get_dependency_attention,
            dependency_is_alignable,
        )
        self.agg_single = aggregate_subword_attention
        self.agg_batch  = aggregate_batch_attention
        self.dep_attn   = get_dependency_attention
        self.alignable  = dependency_is_alignable

    def _simple_mapping(self):
        # 3 words, 1 token each (positions 1, 2, 3 with CLS at 0)
        return {0: [1], 1: [2], 2: [3]}

    def test_mean_single_subword_is_exact(self):
        attn = torch.eye(5)   # trivial: token i attends only to itself
        m    = {0: [1], 1: [2], 2: [3]}
        word_attn = self.agg_single(attn, m, strategy="mean")
        # word 0 → word 0: token 1 → token 1 = 1.0 (diagonal)
        self.assertAlmostEqual(word_attn[0, 0].item(), 1.0, places=5)
        # word 0 → word 1: token 1 → token 2 = 0.0
        self.assertAlmostEqual(word_attn[0, 1].item(), 0.0, places=5)

    def test_first_strategy(self):
        # word 1 has two tokens [2, 3]; first=2
        attn = torch.zeros(5, 5)
        attn[2, 1] = 0.8   # token 2 → token 1
        attn[3, 1] = 0.2   # token 3 → token 1
        m = {0: [1], 1: [2, 3]}
        word_attn = self.agg_single(attn, m, strategy="first")
        self.assertAlmostEqual(word_attn[1, 0].item(), 0.8, places=5)

    def test_max_strategy(self):
        attn = torch.zeros(5, 5)
        attn[2, 1] = 0.3
        attn[3, 1] = 0.9
        m = {0: [1], 1: [2, 3]}
        word_attn = self.agg_single(attn, m, strategy="max")
        self.assertAlmostEqual(word_attn[1, 0].item(), 0.9, places=5)

    def test_invalid_strategy_raises(self):
        attn = torch.zeros(4, 4)
        m    = {0: [1], 1: [2]}
        with self.assertRaises(ValueError):
            self.agg_single(attn, m, strategy="sum")

    def test_batch_aggregation_shape(self):
        # (2 layers, 3 heads, 6 tokens, 6 tokens) → (2, 3, 3 words, 3 words)
        attn = torch.rand(2, 3, 6, 6)
        m    = {0: [1], 1: [2], 2: [3]}
        result = self.agg_batch(attn, m)
        self.assertEqual(result.shape, (2, 3, 3, 3))

    def test_dependency_is_alignable(self):
        m = {0: [1], 1: [2], 2: [3]}
        self.assertTrue(self.alignable(0, 2, m))
        self.assertFalse(self.alignable(0, 5, m))   # word 5 absent

    def test_get_dependency_attention_convention(self):
        # dep attends to head: attn[dep, head]
        word_attn = torch.zeros(4, 4)
        word_attn[2, 0] = 0.7   # dep=2 → head=0
        val = self.dep_attn(word_attn, head_idx=0, dep_idx=2)
        self.assertAlmostEqual(val, 0.7, places=5)


# ===========================================================================
# 3. dependency_alignment.py — structural test (no model needed)
# ===========================================================================

class TestDependencyAlignment(unittest.TestCase):

    def _make_alignment(self):
        """Construct a minimal TokenizerAlignment with synthetic data."""
        from src.alignment.tokenizer_alignment import TokenizerAlignment

        sent = make_sentence(
            words=["The", "cat", "sat"],
            deps=[(1, 0, "det"), (2, 1, "nsubj")],
        )
        # word_to_tokens: 1 token per word (positions 1, 2, 3)
        w2t = {0: [1], 1: [2], 2: [3]}

        # word_attn: (2 layers, 3 heads, 3 words, 3 words)
        word_attn = torch.rand(2, 3, 3, 3)
        # Inject known value: dep=0→head=1 at layer 0, head 0
        word_attn[0, 0, 0, 1] = 0.999

        return TokenizerAlignment(
            sentence        = sent,
            word_to_tokens  = w2t,
            word_attn       = word_attn,
            n_words         = 3,
            truncated_words = [],
            strategy        = "mean",
        )

    def test_extract_returns_correct_count(self):
        from src.alignment.dependency_alignment import extract_dependency_attention
        alignment = self._make_alignment()
        deps = extract_dependency_attention(alignment)
        self.assertEqual(len(deps), 2)  # two arcs: det and nsubj

    def test_dep_weight_at_layer_head(self):
        from src.alignment.dependency_alignment import extract_dependency_attention
        alignment = self._make_alignment()
        deps = extract_dependency_attention(alignment)

        # Find the det arc: head=1, dep=0
        det_arc = next((d for d in deps if d.relation == "det"), None)
        self.assertIsNotNone(det_arc)
        self.assertAlmostEqual(det_arc.weight_at(layer=0, head=0), 0.999, places=3)

    def test_distance_computed_correctly(self):
        from src.alignment.dependency_alignment import extract_dependency_attention
        alignment = self._make_alignment()
        deps = extract_dependency_attention(alignment)
        for d in deps:
            self.assertEqual(d.distance, abs(d.head_idx - d.dep_idx))

    def test_filter_by_relation(self):
        from src.alignment.dependency_alignment import (
            extract_dependency_attention,
            filter_by_relation,
        )
        alignment = self._make_alignment()
        deps = extract_dependency_attention(alignment)
        det_only = filter_by_relation(deps, "det")
        self.assertEqual(len(det_only), 1)
        self.assertEqual(det_only[0].relation, "det")

    def test_filter_by_distance(self):
        from src.alignment.dependency_alignment import (
            extract_dependency_attention,
            filter_by_distance,
        )
        alignment = self._make_alignment()
        deps = extract_dependency_attention(alignment)
        # All arcs have distance 1
        within_1 = filter_by_distance(deps, 1, 1)
        self.assertEqual(len(within_1), 2)
        out_of_range = filter_by_distance(deps, 5, 10)
        self.assertEqual(len(out_of_range), 0)


# ===========================================================================
# main
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)