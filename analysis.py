import json, torch
from src.config import ExperimentConfig, RESULTS_DIR
from src.aggregation import AggregationSummary
from src.analysis.head_specialization import compute_head_specialization
from src.analysis.relation_analysis import analyse_relations, print_relation_ranking
from src.analysis.distance_analysis import analyse_distance
from src.analysis.head_specialization import print_specialization_report
from src.visualization import plot_all, plot_das_comparison, save_figure

# Load results
with open(RESULTS_DIR / "bert_run.json") as f:
    bert_data = json.load(f)
with open(RESULTS_DIR / "gpt2_run.json") as f:
    gpt2_data = json.load(f)

# Reconstruct DAS matrices
bert_das  = torch.tensor(bert_data["das_matrix"])
gpt2_das  = torch.tensor(gpt2_data["das_matrix"])
bert_rels = {k: torch.tensor(v) for k, v in bert_data["das_by_relation"].items()}
gpt2_rels = {k: torch.tensor(v) for k, v in gpt2_data["das_by_relation"].items()}

# 1. Side-by-side DAS heatmap: BERT vs GPT-2
from src.visualization.heatmap import plot_das_comparison
fig = plot_das_comparison({"BERT": bert_das, "GPT-2": gpt2_das})
save_figure(fig, "bert_vs_gpt2_das.png")

# 2. BERT relation heatmaps
from src.visualization.heatmap import plot_relation_heatmaps
fig = plot_relation_heatmaps(bert_rels, title="BERT DAS by Relation")
save_figure(fig, "bert_relation_heatmaps.png")

# 3. Print relation rankings
from src.aggregation import AggregationSummary
# (reconstruct minimal summary for analysis functions)
bins = [(1,2),(3,5),(6,10),(11,9999)]
bert_summary = AggregationSummary(
    das_matrix=bert_das,
    das_by_relation=bert_rels,
    das_by_distance_bin={tuple(map(int,k.strip("()").split(", "))): torch.tensor(v)
                         for k, v in bert_data["das_by_distance_bin"].items()},
    n_sentences=bert_data["n_sentences"],
    n_arcs=bert_data["n_arcs"],
    n_arcs_by_relation=bert_data["n_arcs_by_relation"],
    n_arcs_by_distance_bin={},
    num_layers=bert_data["num_layers"],
    num_heads=bert_data["num_heads"],
)

rel_summaries = analyse_relations(bert_summary, min_arcs=10)
print_relation_ranking(rel_summaries)

report = compute_head_specialization(bert_summary)
print_specialization_report(report)