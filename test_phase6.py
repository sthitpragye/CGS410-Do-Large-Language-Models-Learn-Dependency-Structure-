from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def make_das_matrix(num_layers=4, num_heads=6, seed=0) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.rand(num_layers, num_heads)


def make_aggregation_summary(num_layers=4, num_heads=6):
    from src.aggregation import AggregationSummary
    das = make_das_matrix(num_layers, num_heads)
    by_rel = {
        "nsubj": make_das_matrix(num_layers, num_heads, seed=1),
        "obj":   make_das_matrix(num_layers, num_heads, seed=2),
        "det":   make_das_matrix(num_layers, num_heads, seed=3),
    }
    bins = [(1, 2), (3, 5), (6, 10), (11, 9999)]
    return AggregationSummary(
        das_matrix             = das,
        das_by_relation        = by_rel,
        das_by_distance_bin    = {b: make_das_matrix(num_layers, num_heads) for b in bins},
        n_sentences            = 100,
        n_arcs                 = 800,
        n_arcs_by_relation     = {"nsubj": 300, "obj": 280, "det": 220},
        n_arcs_by_distance_bin = {b: 200 for b in bins},
        num_layers             = num_layers,
        num_heads              = num_heads,
    )


def make_sentence(words=None, deps=None):
    from src.preprocessing.ud_parser import Sentence, Token
    words = words or ["The", "cat", "sat", "quietly"]
    tokens = []
    for i, w in enumerate(words):
        tokens.append(Token(
            idx=i+1, form=w, lemma=w, upos="NOUN",
            head=0, deprel="root",
        ))
    sent = Sentence(sent_id="test_sent", text=" ".join(words), tokens=tokens)
    # Use 'is None' so that an explicitly passed empty list [] is respected
    if deps is None:
        deps = [(1, 0, "det"), (2, 1, "nsubj"), (3, 2, "advmod")]
    for h0, d0, rel in deps:
        sent.tokens[d0].head   = h0 + 1
        sent.tokens[d0].deprel = rel
    return sent


def make_tokenizer_alignment(sentence, num_layers=4, num_heads=6):
    from src.alignment.tokenizer_alignment import TokenizerAlignment
    n = len(sentence.tokens)
    w2t = {i: [i + 1] for i in range(n)}
    torch.manual_seed(42)
    word_attn = torch.rand(num_layers, num_heads, n, n)
    return TokenizerAlignment(
        sentence=sentence,
        word_to_tokens=w2t,
        word_attn=word_attn,
        n_words=n,
        truncated_words=[],
        strategy="mean",
    )


def make_distance_result(num_layers=4, num_heads=6):
    from src.alignment.dependency_alignment import AlignedDependency
    from src.analysis.distance_analysis import analyse_distance
    from src.config import AnalysisConfig
    cfg  = AnalysisConfig(distance_bins=[(1, 2), (3, 5), (6, 10), (11, 9999)])
    deps = []
    for d in [1, 1, 2, 3, 4, 7, 8, 15]:
        w = torch.rand(num_layers, num_heads)
        deps.append(AlignedDependency(
            sent_id="s0", head_idx=0, dep_idx=d,
            relation="nsubj", distance=d, attn_weights=w,
        ))
    return analyse_distance(deps, num_layers, num_heads, cfg)


# ===========================================================================
# 1. heatmap.py
# ===========================================================================

class TestHeatmap(unittest.TestCase):

    def test_plot_das_heatmap_returns_figure(self):
        import matplotlib.figure
        from src.visualization.heatmap import plot_das_heatmap
        das = make_das_matrix(4, 6)
        fig = plot_das_heatmap(das, title="Test DAS")
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_das_heatmap_no_crash_on_single_layer(self):
        from src.visualization.heatmap import plot_das_heatmap
        das = make_das_matrix(1, 12)
        fig = plot_das_heatmap(das)
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_relation_heatmaps_returns_figure(self):
        import matplotlib.figure
        from src.visualization.heatmap import plot_relation_heatmaps
        by_rel = {
            "nsubj": make_das_matrix(4, 6, seed=1),
            "obj":   make_das_matrix(4, 6, seed=2),
        }
        fig = plot_relation_heatmaps(by_rel)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_relation_heatmaps_empty_dict(self):
        from src.visualization.heatmap import plot_relation_heatmaps
        fig = plot_relation_heatmaps({})
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_relation_heatmaps_subset(self):
        from src.visualization.heatmap import plot_relation_heatmaps
        by_rel = {r: make_das_matrix(3, 4) for r in ["nsubj", "obj", "det"]}
        fig = plot_relation_heatmaps(by_rel, relations=["nsubj", "obj"])
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_specialization_map_returns_figure(self):
        import matplotlib.figure
        from src.visualization.heatmap import plot_specialization_map
        spec_mat = torch.randn(4, 6, 3)
        fig = plot_specialization_map(spec_mat, "nsubj", ["det", "nsubj", "obj"])
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_specialization_map_raises_on_unknown_relation(self):
        from src.visualization.heatmap import plot_specialization_map
        spec_mat = torch.randn(4, 6, 2)
        with self.assertRaises(ValueError):
            plot_specialization_map(spec_mat, "unknown_rel", ["nsubj", "obj"])

    def test_plot_das_comparison_two_matrices(self):
        import matplotlib.figure
        from src.visualization.heatmap import plot_das_comparison
        matrices = {
            "BERT":  make_das_matrix(4, 6, seed=0),
            "GPT-2": make_das_matrix(4, 6, seed=1),
        }
        fig = plot_das_comparison(matrices)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_das_comparison_empty(self):
        from src.visualization.heatmap import plot_das_comparison
        fig = plot_das_comparison({})
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_save_figure_writes_file(self):
        from src.visualization.heatmap import plot_das_heatmap, save_figure
        from src.config import PLOTS_DIR
        das = make_das_matrix(2, 3)
        fig = plot_das_heatmap(das)
        path = save_figure(fig, "_test_heatmap_tmp.png")
        self.assertTrue(path.exists())
        path.unlink()
        import matplotlib.pyplot as plt; plt.close(fig)


# ===========================================================================
# 2. attention_graph.py
# ===========================================================================

class TestAttentionGraph(unittest.TestCase):

    def setUp(self):
        self.sent      = make_sentence()
        self.alignment = make_tokenizer_alignment(self.sent)

    def test_plot_attention_arcs_returns_figure(self):
        import matplotlib.figure
        from src.visualization.attention_graph import plot_attention_arcs
        fig = plot_attention_arcs(self.sent, self.alignment, layer=0, head=0)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_attention_arcs_custom_top_k(self):
        from src.visualization.attention_graph import plot_attention_arcs
        fig = plot_attention_arcs(
            self.sent, self.alignment, layer=1, head=2, top_k=2
        )
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_dependency_tree_returns_figure(self):
        import matplotlib.figure
        from src.visualization.attention_graph import plot_dependency_tree
        fig = plot_dependency_tree(self.sent)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_dependency_tree_with_title(self):
        from src.visualization.attention_graph import plot_dependency_tree
        fig = plot_dependency_tree(self.sent, title="My Sentence")
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_head_attention_grid_returns_figure(self):
        import matplotlib.figure
        from src.visualization.attention_graph import plot_head_attention_grid
        fig = plot_head_attention_grid(self.sent, self.alignment, layer=0, cols=3)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_head_attention_grid_layer_1(self):
        from src.visualization.attention_graph import plot_head_attention_grid
        fig = plot_head_attention_grid(self.sent, self.alignment, layer=1)
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_attention_arcs_single_word_sentence(self):
        # Should not crash on a minimal sentence
        from src.visualization.attention_graph import plot_attention_arcs
        sent = make_sentence(words=["Hello"], deps=[])
        aln  = make_tokenizer_alignment(sent, num_layers=2, num_heads=2)
        fig  = plot_attention_arcs(sent, aln, layer=0, head=0)
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)


# ===========================================================================
# 3. distance_plots.py
# ===========================================================================

class TestDistancePlots(unittest.TestCase):

    def setUp(self):
        self.result = make_distance_result(num_layers=3, num_heads=4)
        self.bins   = self.result.bins

    def test_plot_das_vs_distance_returns_figure(self):
        import matplotlib.figure
        from src.visualization.distance_plots import plot_das_vs_distance
        fig = plot_das_vs_distance(self.result)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_das_vs_distance_specific_heads(self):
        from src.visualization.distance_plots import plot_das_vs_distance
        fig = plot_das_vs_distance(self.result, layer_head_pairs=[(0, 0), (1, 2)])
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_das_vs_distance_no_counts(self):
        from src.visualization.distance_plots import plot_das_vs_distance
        fig = plot_das_vs_distance(self.result, show_counts=False)
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_das_vs_distance_grid_returns_figure(self):
        import matplotlib.figure
        from src.visualization.distance_plots import plot_das_vs_distance_grid
        fig = plot_das_vs_distance_grid(self.result, num_layers=3, num_heads=4)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_distance_bin_counts_returns_figure(self):
        import matplotlib.figure
        from src.visualization.distance_plots import plot_distance_bin_counts
        fig = plot_distance_bin_counts(self.result)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_distance_comparison_returns_figure(self):
        import matplotlib.figure
        from src.visualization.distance_plots import plot_distance_comparison
        curves = {
            "BERT":  [0.6, 0.5, 0.4, 0.3],
            "GPT-2": [0.5, 0.55, 0.45, 0.35],
        }
        fig = plot_distance_comparison(curves, self.bins)
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        import matplotlib.pyplot as plt; plt.close(fig)

    def test_plot_distance_comparison_single_curve(self):
        from src.visualization.distance_plots import plot_distance_comparison
        curves = {"BERT": [0.6, 0.5, 0.4, 0.3]}
        fig = plot_distance_comparison(curves, self.bins)
        self.assertIsNotNone(fig)
        import matplotlib.pyplot as plt; plt.close(fig)


# ===========================================================================
# 4. visualization/__init__.py — plot_all
# ===========================================================================

class TestPlotAll(unittest.TestCase):

    def test_plot_all_returns_dict_of_paths(self):
        from src.visualization import plot_all
        summary = make_aggregation_summary()
        saved   = plot_all(summary, experiment_name="_test_plot_all_tmp")
        self.assertIsInstance(saved, dict)
        self.assertIn("das_heatmap", saved)
        self.assertIn("relation_heatmaps", saved)
        # Cleanup
        for p in saved.values():
            Path(p).unlink(missing_ok=True)

    def test_plot_all_with_distance_result(self):
        from src.visualization import plot_all
        summary = make_aggregation_summary()
        dist    = make_distance_result()
        saved   = plot_all(summary, distance_result=dist,
                            experiment_name="_test_plot_all_dist_tmp")
        self.assertIn("distance_curves",     saved)
        self.assertIn("distance_bin_counts", saved)
        for p in saved.values():
            Path(p).unlink(missing_ok=True)

    def test_plot_all_files_actually_exist(self):
        from src.visualization import plot_all
        summary = make_aggregation_summary()
        saved   = plot_all(summary, experiment_name="_test_plot_all_exist_tmp")
        for name, p in saved.items():
            self.assertTrue(Path(p).exists(), msg=f"{name} file not found at {p}")
            Path(p).unlink(missing_ok=True)

    def test_plot_all_no_distance_result(self):
        from src.visualization import plot_all
        summary = make_aggregation_summary()
        saved   = plot_all(summary, experiment_name="_test_plot_all_nodist_tmp")
        self.assertNotIn("distance_curves",     saved)
        self.assertNotIn("distance_bin_counts", saved)
        for p in saved.values():
            Path(p).unlink(missing_ok=True)


# ===========================================================================
# 5. result_writer.py
# ===========================================================================

class TestResultWriter(unittest.TestCase):

    def setUp(self):
        # Use a temp directory so we don't pollute outputs/results/
        self._tmpdir = tempfile.mkdtemp()
        self._tmp    = Path(self._tmpdir)

    def tearDown(self):
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_write_json_creates_file(self):
        from src.io.result_writer import write_json
        data = {"a": 1, "b": [1, 2, 3]}
        path = write_json(data, self._tmp / "out.json")
        self.assertTrue(path.exists())

    def test_write_json_content_is_valid(self):
        from src.io.result_writer import write_json
        data = {"key": "value", "nums": [1, 2]}
        path = write_json(data, self._tmp / "out.json")
        with open(path) as f:
            loaded = json.load(f)
        self.assertEqual(loaded["key"], "value")
        self.assertEqual(loaded["nums"], [1, 2])

    def test_write_json_serialises_tensor(self):
        from src.io.result_writer import write_json
        data = {"matrix": torch.ones(2, 3)}
        path = write_json(data, self._tmp / "tensor.json")
        with open(path) as f:
            loaded = json.load(f)
        self.assertEqual(loaded["matrix"], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    def test_write_json_creates_parent_dirs(self):
        from src.io.result_writer import write_json
        path = write_json({"x": 1}, self._tmp / "deep" / "nested" / "out.json")
        self.assertTrue(path.exists())

    def test_write_das_csv_creates_file(self):
        from src.io.result_writer import write_das_csv
        das  = make_das_matrix(3, 4)
        path = write_das_csv(das, self._tmp / "das.csv")
        self.assertTrue(path.exists())

    def test_write_das_csv_row_count(self):
        from src.io.result_writer import write_das_csv
        das  = make_das_matrix(3, 4)
        path = write_das_csv(das, self._tmp / "das.csv")
        with open(path) as f:
            reader = csv.DictReader(f)
            rows   = list(reader)
        # 3 layers × 4 heads = 12 rows
        self.assertEqual(len(rows), 12)

    def test_write_das_csv_columns(self):
        from src.io.result_writer import write_das_csv
        das  = make_das_matrix(2, 3)
        path = write_das_csv(das, self._tmp / "das.csv")
        with open(path) as f:
            reader = csv.DictReader(f)
            row    = next(reader)
        self.assertIn("layer", row)
        self.assertIn("head",  row)
        self.assertIn("das",   row)

    def test_write_das_csv_values_in_range(self):
        from src.io.result_writer import write_das_csv
        das  = torch.rand(2, 3)
        path = write_das_csv(das, self._tmp / "das.csv")
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.assertGreaterEqual(float(row["das"]), 0.0)
                self.assertLessEqual(   float(row["das"]), 1.0)

    def test_write_das_csv_with_prefix(self):
        from src.io.result_writer import write_das_csv
        das  = make_das_matrix(2, 2)
        path = write_das_csv(das, self._tmp / "das_prefix.csv", prefix="nsubj")
        with open(path) as f:
            reader = csv.DictReader(f)
            row    = next(reader)
        self.assertIn("prefix", row)
        self.assertEqual(row["prefix"], "nsubj")

    def test_result_writer_write_summary_json(self):
        from src.io.result_writer import ResultWriter
        from src.config import ExperimentConfig, RESULTS_DIR

        cfg     = ExperimentConfig(experiment_name="_test_rw_tmp")
        summary = make_aggregation_summary()
        writer  = ResultWriter(cfg)
        paths   = writer.write_summary(summary)

        self.assertIn("json", paths)
        self.assertTrue(paths["json"].exists())

        # Cleanup
        for p in paths.values():
            Path(p).unlink(missing_ok=True)

    def test_result_writer_write_summary_csv_files(self):
        from src.io.result_writer import ResultWriter
        from src.config import ExperimentConfig

        cfg     = ExperimentConfig(experiment_name="_test_rw_csv_tmp")
        summary = make_aggregation_summary()
        writer  = ResultWriter(cfg)
        paths   = writer.write_summary(summary)

        for key in ("das_csv", "rel_csv", "dist_csv"):
            self.assertIn(key, paths)
            self.assertTrue(paths[key].exists(), msg=f"{key} not found")

        for p in paths.values():
            Path(p).unlink(missing_ok=True)

    def test_result_writer_json_is_valid(self):
        from src.io.result_writer import ResultWriter
        from src.config import ExperimentConfig

        cfg     = ExperimentConfig(experiment_name="_test_rw_valid_tmp")
        summary = make_aggregation_summary()
        writer  = ResultWriter(cfg)
        paths   = writer.write_summary(summary)

        with open(paths["json"]) as f:
            loaded = json.load(f)

        self.assertIn("das_matrix",      loaded)
        self.assertIn("n_arcs",          loaded)
        self.assertIn("das_by_relation", loaded)

        for p in paths.values():
            Path(p).unlink(missing_ok=True)

    def test_result_writer_write_config(self):
        from src.io.result_writer import ResultWriter
        from src.config import ExperimentConfig

        cfg    = ExperimentConfig(experiment_name="_test_rw_cfg_tmp")
        writer = ResultWriter(cfg)
        path   = writer.write_config()

        self.assertTrue(path.exists())
        with open(path) as f:
            loaded = json.load(f)
        self.assertEqual(loaded["experiment_name"], "_test_rw_cfg_tmp")
        path.unlink(missing_ok=True)

    def test_to_serialisable_handles_nested(self):
        from src.io.result_writer import _to_serialisable
        data = {
            "matrix": torch.ones(2, 2),
            "nested": {"vals": torch.zeros(3)},
            "plain":  42,
        }
        out = _to_serialisable(data)
        self.assertEqual(out["matrix"],         [[1.0, 1.0], [1.0, 1.0]])
        self.assertEqual(out["nested"]["vals"], [0.0, 0.0, 0.0])
        self.assertEqual(out["plain"],          42)


# ===========================================================================
# main
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)