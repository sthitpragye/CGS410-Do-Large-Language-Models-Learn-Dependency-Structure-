from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def make_sentences(n=10, length=8):
    """Build n synthetic Sentence objects with one nsubj arc each."""
    from src.preprocessing.ud_parser import Sentence, Token
    sents = []
    for i in range(n):
        tokens = [
            Token(idx=j+1, form=f"w{j}", lemma=f"w{j}",
                  upos="NOUN", head=0, deprel="root")
            for j in range(length)
        ]
        # head=3 (verb), dep=1 (subject)
        tokens[0].head   = 3
        tokens[0].deprel = "nsubj"
        tokens[2].head   = 3
        tokens[2].deprel = "obj"
        sents.append(Sentence(
            sent_id=f"sent_{i:04d}",
            text=" ".join(t.form for t in tokens),
            tokens=tokens,
        ))
    return sents


def make_mock_model(num_layers=2, num_heads=3, seq_len=10):
    """
    Build a mock BaseTransformerModel that returns deterministic attention
    tensors without loading any weights.
    """
    from src.models.base_model import BaseTransformerModel
    from transformers import BertTokenizerFast

    class MockModel(BaseTransformerModel):
        def load(self):
            self._num_layers = num_layers
            self._num_heads  = num_heads
            self._model      = True   # non-None sentinel
            # Use a real fast tokenizer so word_ids() works
            self._tokenizer  = BertTokenizerFast.from_pretrained(
                "bert-base-uncased"
            )

        def tokenize(self, sentences):
            enc = self._tokenizer(
                sentences,
                is_split_into_words=True,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=64,
            )
            return enc.to(self.device)

        def get_attention(self, sentences):
            enc   = self.tokenize(sentences)
            bs    = enc["input_ids"].shape[0]
            s_len = enc["input_ids"].shape[1]
            # Uniform softmax attention
            attn  = torch.ones(bs, num_layers, num_heads, s_len, s_len)
            attn  = attn / s_len
            return attn.cpu(), enc

        def word_ids_for_sentence(self, encoding, batch_idx):
            return encoding.word_ids(batch_index=batch_idx)

    cfg = SimpleNamespace(
        model_name="mock-bert",
        model_type="bert",
        force_cpu=True,
        batch_size=4,
        use_cache=False,
    )
    m = MockModel(cfg)
    m.load()
    return m


def make_experiment_config(n_sentences=10, experiment_name="test_exp"):
    from src.config import ExperimentConfig, DataConfig, ModelConfig, AlignmentConfig, AnalysisConfig
    cfg = ExperimentConfig(
        experiment_name=experiment_name,
        data=DataConfig(
            treebank_path="data/en_ewt-ud-train.conllu",
            max_sentence_length=20,
            min_sentence_length=3,
            max_sentences=n_sentences,
            sample_seed=42,
        ),
        model=ModelConfig(
            model_name="mock-bert",
            model_type="bert",
            force_cpu=True,
            batch_size=4,
            use_cache=False,
        ),
        alignment=AlignmentConfig(subword_aggregation="mean"),
        analysis=AnalysisConfig(
            distance_bins=[(1, 2), (3, 5), (6, 10), (11, 9999)],
            target_relations=["nsubj", "obj"],
            n_random_baseline_pairs=10,
            alpha=0.05,
        ),
    )
    return cfg


# ===========================================================================
# 1. pipeline_runner.py — structural tests (mock model)
# ===========================================================================

class TestPipelineRunner(unittest.TestCase):

    def setUp(self):
        self.sentences = make_sentences(n=8, length=6)
        self.cfg       = make_experiment_config(n_sentences=8)
        self.model     = make_mock_model(num_layers=2, num_heads=3)

    def test_pipeline_result_has_expected_fields(self):
        from src.pipeline.pipeline_runner import PipelineResult, PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        self.assertIsInstance(result, PipelineResult)
        self.assertIsNotNone(result.summary)
        self.assertIsNotNone(result.relation_summaries)
        self.assertIsNotNone(result.specialization)
        self.assertIsNotNone(result.distance_analysis)
        self.assertIsNotNone(result.test_results)
        self.assertGreater(result.elapsed_seconds, 0.0)

    def test_summary_shape_matches_model(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        self.assertEqual(result.summary.das_matrix.shape, (2, 3))

    def test_summary_n_arcs_positive(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        self.assertGreater(result.summary.n_arcs, 0)

    def test_summary_n_sentences_correct(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        self.assertEqual(result.summary.n_sentences, len(self.sentences))

    def test_relation_summaries_contains_nsubj(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        # nsubj arcs were injected in make_sentences
        self.assertIn("nsubj", result.relation_summaries)

    def test_test_results_covers_all_heads(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        for l in range(2):
            for h in range(3):
                self.assertIn((l, h), result.test_results)

    def test_distance_analysis_has_bins(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        self.assertGreater(len(result.distance_analysis.bins), 0)

    def test_specialization_relations_match_summary(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        # Specialization relations should be a subset of summary relations
        for rel in result.specialization.relations:
            self.assertIn(rel, result.summary.das_by_relation)

    def test_write_results_false_produces_no_output_paths(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=False)
        self.assertEqual(result.output_paths, {})

    def test_write_results_true_produces_output_paths(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        cfg = make_experiment_config(experiment_name="_test_pipeline_write_tmp")
        runner = PipelineRunner(cfg=cfg, sentences=self.sentences,
                                model=self.model)
        result = runner.run(write_results=True)
        self.assertIn("json", result.output_paths)
        self.assertTrue(Path(result.output_paths["json"]).exists())
        # Cleanup
        for p in result.output_paths.values():
            Path(p).unlink(missing_ok=True)
        from src.config import RESULTS_DIR
        cfg_file = RESULTS_DIR / "_test_pipeline_write_tmp_config.json"
        cfg_file.unlink(missing_ok=True)

    def test_pipeline_with_empty_sentences_does_not_crash(self):
        from src.pipeline.pipeline_runner import PipelineRunner
        runner = PipelineRunner(cfg=self.cfg, sentences=[],
                                model=self.model)
        # Empty input → zero arcs, but should not raise
        try:
            result = runner.run(write_results=False)
            self.assertEqual(result.summary.n_arcs, 0)
        except Exception as e:
            self.fail(f"Pipeline raised on empty sentences: {e}")


# ===========================================================================
# 2. run.py — config loading and seed_everything
# ===========================================================================

class TestRunPyConfigLoading(unittest.TestCase):

    def test_load_config_from_shorthand(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="bert",
            config_path=None,
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=None,
            seed=None,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        self.assertEqual(cfg.model.model_type, "bert")
        self.assertEqual(cfg.model.model_name, "bert-base-uncased")

    def test_load_config_gpt2(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="gpt2",
            config_path=None,
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=None,
            seed=None,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        self.assertEqual(cfg.model.model_type, "gpt2")
        self.assertEqual(cfg.model.batch_size, 8)

    def test_load_config_inherits_base(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="bert",
            config_path=None,
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=None,
            seed=None,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        # Base config defines max_sentence_length=50
        self.assertEqual(cfg.data.max_sentence_length, 50)

    def test_load_config_name_override(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="bert",
            config_path=None,
            base_config="base",
            model_config=None,
            name="my_custom_run",
            max_sentences=None,
            seed=None,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        self.assertEqual(cfg.experiment_name, "my_custom_run")

    def test_load_config_max_sentences_override(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="bert",
            config_path=None,
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=250,
            seed=None,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        self.assertEqual(cfg.data.max_sentences, 250)

    def test_load_config_seed_override(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="bert",
            config_path=None,
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=None,
            seed=99,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        self.assertEqual(cfg.data.sample_seed, 99)

    def test_load_config_no_cache_override(self):
        from experiments.run import load_config
        args = SimpleNamespace(
            config="bert",
            config_path=None,
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=None,
            seed=None,
            no_cache=True,
            split="train",
        )
        cfg = load_config(args)
        self.assertFalse(cfg.model.use_cache)

    def test_load_config_explicit_path(self):
        from experiments.run import load_config
        from src.config import CONFIG_DIR
        args = SimpleNamespace(
            config=None,
            config_path=str(CONFIG_DIR / "bert.json"),
            base_config="base",
            model_config=None,
            name=None,
            max_sentences=None,
            seed=None,
            no_cache=False,
            split="train",
        )
        cfg = load_config(args)
        self.assertEqual(cfg.model.model_name, "bert-base-uncased")

    def test_seed_everything_runs_without_error(self):
        from experiments.run import seed_everything
        # Should not raise even with or without numpy
        seed_everything(42)
        seed_everything(0)

    def test_seed_everything_sets_torch_seed(self):
        from experiments.run import seed_everything
        seed_everything(7)
        t1 = torch.rand(3)
        seed_everything(7)
        t2 = torch.rand(3)
        self.assertTrue(torch.allclose(t1, t2),
                        msg="Same seed should produce same random tensor")


# ===========================================================================
# 3. cli.py — argument parser and subcommand structure
# ===========================================================================

class TestCLIParser(unittest.TestCase):

    def setUp(self):
        from cli import build_parser
        self.parser = build_parser()

    def test_run_subcommand_parses_config(self):
        args = self.parser.parse_args(["run", "--config", "bert"])
        self.assertEqual(args.config, "bert")
        self.assertEqual(args.command, "run")

    def test_run_subcommand_default_split(self):
        args = self.parser.parse_args(["run", "--config", "bert"])
        self.assertEqual(args.split, "train")

    def test_run_subcommand_split_dev(self):
        args = self.parser.parse_args(["run", "--config", "bert", "--split", "dev"])
        self.assertEqual(args.split, "dev")

    def test_run_subcommand_max_sentences(self):
        args = self.parser.parse_args(["run", "--config", "bert", "--max-sentences", "500"])
        self.assertEqual(args.max_sentences, 500)

    def test_run_subcommand_no_cache_flag(self):
        args = self.parser.parse_args(["run", "--config", "bert", "--no-cache"])
        self.assertTrue(args.no_cache)

    def test_run_subcommand_no_write_flag(self):
        args = self.parser.parse_args(["run", "--config", "bert", "--no-write"])
        self.assertTrue(args.no_write)

    def test_run_subcommand_name_override(self):
        args = self.parser.parse_args(["run", "--config", "bert", "--name", "my_exp"])
        self.assertEqual(args.name, "my_exp")

    def test_run_subcommand_seed(self):
        args = self.parser.parse_args(["run", "--config", "bert", "--seed", "123"])
        self.assertEqual(args.seed, 123)

    def test_list_results_subcommand(self):
        args = self.parser.parse_args(["list-results"])
        self.assertEqual(args.command, "list-results")

    def test_show_result_subcommand(self):
        args = self.parser.parse_args(["show-result", "bert_experiment"])
        self.assertEqual(args.command,  "show-result")
        self.assertEqual(args.name,     "bert_experiment")

    def test_clear_cache_subcommand(self):
        args = self.parser.parse_args(["clear-cache"])
        self.assertEqual(args.command, "clear-cache")

    def test_invalid_split_rejected(self):
        with self.assertRaises(SystemExit):
            self.parser.parse_args(["run", "--config", "bert", "--split", "invalid"])

    def test_missing_command_raises(self):
        with self.assertRaises(SystemExit):
            self.parser.parse_args([])

    def test_subcommands_have_func(self):
        for sub in ["run --config bert", "list-results",
                    "show-result x", "clear-cache"]:
            args = self.parser.parse_args(sub.split())
            self.assertTrue(callable(args.func),
                            msg=f"subcommand '{sub}' missing func")


# ===========================================================================
# 4. cli.py — cmd_list_results and cmd_show_result (no model needed)
# ===========================================================================

class TestCLICommands(unittest.TestCase):

    def test_cmd_list_results_no_crash_when_empty(self):
        from cli import cmd_list_results
        from src.config import RESULTS_DIR
        # Just check it doesn't raise even if results dir is empty or populated
        args = SimpleNamespace()
        try:
            cmd_list_results(args)
        except Exception as e:
            self.fail(f"cmd_list_results raised: {e}")

    def test_cmd_show_result_exits_on_missing_file(self):
        from cli import cmd_show_result
        args = SimpleNamespace(name="nonexistent_result_xyz")
        with self.assertRaises(SystemExit):
            cmd_show_result(args)

    def test_cmd_show_result_reads_valid_file(self):
        """Write a minimal result JSON and verify cmd_show_result reads it."""
        from cli import cmd_show_result
        from src.config import RESULTS_DIR
        import json

        test_data = {
            "das_matrix":          [[0.5, 0.6], [0.4, 0.7]],
            "n_sentences":         100,
            "n_arcs":              800,
            "num_layers":          2,
            "num_heads":           2,
            "n_arcs_by_relation":  {"nsubj": 300, "obj": 200},
            "das_by_relation":     {},
            "das_by_distance_bin": {},
            "n_arcs_by_distance_bin": {},
        }
        path = RESULTS_DIR / "_test_show_result_tmp.json"
        with open(path, "w") as f:
            json.dump(test_data, f)

        args = SimpleNamespace(name="_test_show_result_tmp")
        try:
            cmd_show_result(args)
        except SystemExit:
            self.fail("cmd_show_result raised SystemExit on valid file")
        finally:
            path.unlink(missing_ok=True)


# ===========================================================================
# 5. seeds.json
# ===========================================================================

class TestSeedsJson(unittest.TestCase):

    def test_seeds_file_exists(self):
        path = PROJECT_ROOT / "experiments" / "seeds.json"
        self.assertTrue(path.exists(), msg="experiments/seeds.json not found")

    def test_seeds_file_is_valid_json(self):
        path = PROJECT_ROOT / "experiments" / "seeds.json"
        with open(path) as f:
            data = json.load(f)
        self.assertIsInstance(data, dict)

    def test_seeds_has_train_split(self):
        path = PROJECT_ROOT / "experiments" / "seeds.json"
        with open(path) as f:
            data = json.load(f)
        self.assertIn("train", data)
        self.assertIsInstance(data["train"], int)

    def test_seeds_has_dev_and_test(self):
        path = PROJECT_ROOT / "experiments" / "seeds.json"
        with open(path) as f:
            data = json.load(f)
        self.assertIn("dev",  data)
        self.assertIn("test", data)


# ===========================================================================
# main
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)