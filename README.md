# Do Large Language Models Capture Dependency Grammar?

A quantitative study of whether attention heads in BERT and GPT-2 align with gold-standard syntactic dependency relations from the Universal Dependencies English Web Treebank.

**Course:** CGS410 — Language in the Mind and Machines, IIT Kanpur  
**Author:** Sthit Pragye (Roll No. 241045)  
**Instructor:** Himanshu Yadav

---

## What This Project Does

Takes two transformer models (BERT and GPT-2), runs them on 11,183 English sentences from UD EWT, extracts all attention weights, and measures how well each of the 144 attention heads (per model) aligns with annotated grammatical dependency arcs.

The core metric is the **Dependency Alignment Score (DAS)**: for a given head, what fraction of dependent words pay more attention to their grammatical head than to the average of all other words?

Random baseline ≈ 0.04–0.05. BERT's best head scores 0.287. GPT-2's best scores 0.07.

---

## Key Results

| Relation | BERT Best DAS | GPT-2 Best DAS |
|----------|--------------|----------------|
| amod (adjective → noun) | 0.71 | 0.01 |
| det (determiner → noun) | 0.69 | 0.00 |
| obj (verb → object) | 0.42 | 0.33 |
| advmod (adverb → verb) | 0.41 | 0.10 |
| nsubj (subject → verb) | 0.34 | 0.01 |

GPT-2 only succeeds on `obj` — the one relation where the dependent follows the head, so GPT-2's left-only attention can reach it. All other failures are structurally caused by the causal mask.

---

## Project Structure

```
.
├── __pycache__
│   └── cli.cpython-314.pyc
├── analysis.py
├── cli.py
├── data
│   ├── en_ewt-ud-dev.conllu
│   ├── en_ewt-ud-test.conllu
│   ├── en_ewt-ud-train.conllu
│   └── metadata.json
├── experiments
│   ├── __pycache__
│   │   └── run.cpython-314.pyc
│   ├── config
│   │   ├── base.json
│   │   ├── bert.json
│   │   └── gpt2.json
│   ├── run.py
│   └── seeds.json
├── generate_plots.py
├── outputs
│   ├── cache
│   ├── plots
│   │   ├── bert_base_uncased_best_heads.png
│   │   ├── bert_base_uncased_by_relation_heatmap.png
│   │   ├── bert_base_uncased_das_heatmap.png
│   │   ├── bert_base_uncased_das_vs_distance.png
│   │   ├── comparison_das_heatmap.png
│   │   ├── comparison_das_vs_distance.png
│   │   ├── gpt2_best_heads.png
│   │   ├── gpt2_by_relation_heatmap.png
│   │   ├── gpt2_das_heatmap.png
│   │   └── gpt2_das_vs_distance.png
│   └── results
│       ├── bert_base_uncased.json
│       ├── bert_base_uncased_by_dist.csv
│       ├── bert_base_uncased_by_rel.csv
│       ├── bert_base_uncased_config.json
│       ├── bert_base_uncased_das.csv
│       ├── gpt2.json
│       ├── gpt2_by_dist.csv
│       ├── gpt2_by_rel.csv
│       ├── gpt2_config.json
│       └── gpt2_das.csv
├── requirements.txt
├── src
│   ├── __pycache__
│   │   ├── aggregation.cpython-314.pyc
│   │   ├── alignment_engine.cpython-314.pyc
│   │   ├── config.cpython-314.pyc
│   │   └── data_loader.cpython-314.pyc
│   ├── aggregation.py
│   ├── alignment
│   │   ├── __init__.py
│   │   ├── __pycache__
│   │   │   ├── __init__.cpython-314.pyc
│   │   │   ├── alignment_utils.cpython-314.pyc
│   │   │   ├── dependency_alignment.cpython-314.pyc
│   │   │   ├── tokenizer_alignment.cpython-314.pyc
│   │   │   └── wordpiece_mapping.cpython-314.pyc
│   │   ├── alignment_utils.py
│   │   ├── dependency_alignment.py
│   │   ├── tokenizer_alignment.py
│   │   └── wordpiece_mapping.py
│   ├── alignment_engine.py
│   ├── analysis
│   │   ├── __pycache__
│   │   │   ├── distance_analysis.cpython-314.pyc
│   │   │   ├── distance_binning.cpython-314.pyc
│   │   │   ├── head_specialization.cpython-314.pyc
│   │   │   ├── relation_analysis.cpython-314.pyc
│   │   │   └── statistical_tests.cpython-314.pyc
│   │   ├── distance_analysis.py
│   │   ├── distance_binning.py
│   │   ├── head_specialization.py
│   │   ├── relation_analysis.py
│   │   └── statistical_tests.py
│   ├── attention
│   │   ├── __pycache__
│   │   │   └── attention_extractor.cpython-314.pyc
│   │   └── attention_extractor.py
│   ├── baselines
│   │   ├── __pycache__
│   │   │   └── random_baseline.cpython-314.pyc
│   │   └── random_baseline.py
│   ├── config.py
│   ├── data_loader.py
│   ├── io
│   │   ├── __pycache__
│   │   │   └── result_writer.cpython-314.pyc
│   │   └── result_writer.py
│   ├── metrics
│   │   ├── __pycache__
│   │   │   └── dependency_metrics.cpython-314.pyc
│   │   └── dependency_metrics.py
│   ├── models
│   │   ├── __pycache__
│   │   │   ├── base_model.cpython-314.pyc
│   │   │   ├── bert_model.cpython-314.pyc
│   │   │   └── gpt2_model.cpython-314.pyc
│   │   ├── base_model.py
│   │   ├── bert_model.py
│   │   └── gpt2_model.py
│   ├── pipeline
│   │   ├── __pycache__
│   │   │   └── pipeline_runner.cpython-314.pyc
│   │   └── pipeline_runner.py
│   ├── preprocessing
│   │   ├── __pycache__
│   │   │   ├── sentence_filter.cpython-314.pyc
│   │   │   └── ud_parser.cpython-314.pyc
│   │   ├── sentence_filter.py
│   │   └── ud_parser.py
│   └── visualization
│       ├── __init__.py
│       ├── __pycache__
│       │   ├── __init__.cpython-314.pyc
│       │   ├── attention_graph.cpython-314.pyc
│       │   ├── distance_plots.cpython-314.pyc
│       │   └── heatmap.cpython-314.pyc
│       ├── attention_graph.py
│       ├── distance_plots.py
│       └── heatmap.py
├── test_phase1.py
├── test_phase2.py
├── test_phase3.py
├── test_phase4.py
├── test_phase5.py
├── test_phase6.py
└── test_phase7.py
```

---

## Setup

**Requirements:** Python 3.9+, PyTorch, HuggingFace Transformers

```bash
git clone https://github.com/sthitpragye/Do-Large-Language-Models-Learn-Dependency-Structure.git
pip install -r requirements.txt
```

## Running

**Run for both models:**

```bash
python experiments/run.py --config bert
python experiments/run.py --config gpt2
```

Each run produces four files in `results/`:

| File | Contents |
|------|----------|
| `{name}.json` | Per-head p-values, Cohen's d, significance flags |
| `{name}_das.csv` | Corpus-wide DAS for all 144 heads (layer × head) |
| `{name}_by_rel.csv` | DAS broken down by dependency relation type |
| `{name}_by_dist.csv` | DAS broken down by distance bin (1–2, 3–5, 6–10, 11+) |


**Expected runtime:** ~2–4 hours per model on Apple Silicon MPS; longer on CPU.

---

## How It Works

### 1. Data loading and filtering

Loads UD EWT CoNLL-U files. Filters sentences to length 3–50 tokens, removes malformed parses. Retains 11,183 of 12,544 sentences.

### 2. Attention extraction

Loads the model in inference mode via HuggingFace. For each sentence, extracts the full attention tensor of shape `(layers, heads, seq_len, seq_len)`. Batches: 16 (BERT), 8 (GPT-2).

### 3. Subword alignment

Maps subword tokens back to UD words by mean-pooling attention weights across all subword pieces belonging to each word (WordPiece for BERT, BPE for GPT-2).

### 4. DAS computation

For each dependency arc `(dep_i → head_j)` and each attention head `(l, h)`:

```
arc_score = 1  if  attn[l, h, dep_i, head_j] > mean_k(attn[l, h, dep_i, k]),  k ≠ dep_i
          = 0  otherwise

DAS(l, h) = (1/N) * sum over all arcs of arc_score
```

### 5. Statistical testing

Wilcoxon signed-rank test comparing real arc attention weights against 50 randomly sampled baseline pairs per sentence. Bonferroni correction applied across all 144 tests (α = 0.05). Effect size computed as Cohen's d.

---

## Configuration

`config/base.json` controls shared settings:

```json
{
  "experiment_name": "base",

  "data": {
    "treebank_path": "data/en_ewt-ud-train.conllu",
    "max_sentence_length": 50,
    "min_sentence_length": 3,
    "filter_relations": [],
    "max_sentences": null,
    "sample_seed": 42
  },

  "alignment": {
    "subword_aggregation": "mean",
    "include_special_tokens": false
  },

  "analysis": {
    "distance_bins": [[1,2],[3,5],[6,10],[11,9999]],
    "target_relations": ["nsubj", "obj", "amod", "advmod", "det"],
    "n_random_baseline_pairs": 50,
    "alpha": 0.05
  }
}
```

`config/bert.json`:

```json
{
  "experiment_name": "bert_base_uncased",

  "model": {
    "model_name": "bert-base-uncased",
    "model_type": "bert",
    "force_cpu": false,
    "batch_size": 16,
    "use_cache": false 
  }
}
```

`config/gpt2.json`:

```json
{
  "experiment_name": "gpt2",

  "model": {
    "model_name": "gpt2",
    "model_type": "gpt2",
    "force_cpu": false,
    "batch_size": 8,
    "use_cache": false
  },

  "alignment": {
    "subword_aggregation": "mean",
    "include_special_tokens": false
  }
}
```

---


## References

1. Clark et al. (2019). What Does BERT Look At? *ACL Workshop BlackboxNLP.*
2. Voita et al. (2019). Analyzing Multi-Head Self-Attention. *ACL 2019.*
3. Devlin et al. (2019). BERT. *NAACL 2019.*
4. Radford et al. (2019). Language Models are Unsupervised Multitask Learners. *OpenAI Blog.*
5. Nivre et al. (2016). Universal Dependencies v1. *LREC 2016.*
6. Tenney et al. (2019). BERT Rediscovers the Classical NLP Pipeline. *ACL 2019.*
