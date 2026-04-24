from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.aggregation import AggregationSummary
from src.config import ExperimentConfig, get_result_path


# ---------------------------------------------------------------------------
# Core serialisation helpers
# ---------------------------------------------------------------------------

def _to_serialisable(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serialisable(x) for x in obj]
    if hasattr(obj, "__dataclass_fields__"):
        import dataclasses
        return _to_serialisable(dataclasses.asdict(obj))
    return obj


# ---------------------------------------------------------------------------
# JSON writer
# ---------------------------------------------------------------------------

def write_json(
    data:     Any,
    path:     Path,
    indent:   int = 2,
) -> Path:
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = _to_serialisable(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(safe, f, indent=indent)
    print(f"[ResultWriter] JSON → {path}")
    return path


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

def write_das_csv(
    das_matrix:  torch.Tensor,
    path:        Path,
    prefix:      str = "",
) -> Path:
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_layers, num_heads = das_matrix.shape

    fieldnames = (["prefix", "layer", "head", "das"] if prefix
                  else ["layer", "head", "das"])

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for l in range(num_layers):
            for h in range(num_heads):
                row: Dict = {"layer": l, "head": h, "das": float(das_matrix[l, h].item())}
                if prefix:
                    row["prefix"] = prefix
                writer.writerow(row)

    print(f"[ResultWriter] CSV → {path}")
    return path


# ---------------------------------------------------------------------------
# High-level experiment result writer
# ---------------------------------------------------------------------------

class ResultWriter:

    def __init__(self, cfg: ExperimentConfig):
        self.cfg  = cfg
        self.name = cfg.experiment_name

    def write_summary(self, summary: AggregationSummary) -> Dict[str, Path]:
        
        from src.config import RESULTS_DIR

        paths: Dict[str, Path] = {}

        # --- JSON ---
        json_path = RESULTS_DIR / f"{self.name}.json"
        write_json(summary.to_dict(), json_path)
        paths["json"] = json_path

        # --- Corpus DAS CSV ---
        das_path = RESULTS_DIR / f"{self.name}_das.csv"
        write_das_csv(summary.das_matrix, das_path)
        paths["das_csv"] = das_path

        # --- Per-relation CSV ---
        rel_path = RESULTS_DIR / f"{self.name}_by_rel.csv"
        self._write_multi_das_csv(summary.das_by_relation, rel_path)
        paths["rel_csv"] = rel_path

        # --- Per-distance-bin CSV ---
        dist_data = {
            f"{lo}-{hi}": mat
            for (lo, hi), mat in summary.das_by_distance_bin.items()
        }
        dist_path = RESULTS_DIR / f"{self.name}_by_dist.csv"
        self._write_multi_das_csv(dist_data, dist_path)
        paths["dist_csv"] = dist_path

        return paths

    def write_config(self) -> Path:
        
        from src.config import RESULTS_DIR
        path = RESULTS_DIR / f"{self.name}_config.json"
        self.cfg.save(path)
        print(f"[ResultWriter] Config → {path}")
        return path

    @staticmethod
    def _write_multi_das_csv(
        data: Dict[str, torch.Tensor],
        path: Path,
    ) -> None:
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["prefix", "layer", "head", "das"])
            writer.writeheader()
            for prefix, mat in data.items():
                num_layers, num_heads = mat.shape
                for l in range(num_layers):
                    for h in range(num_heads):
                        writer.writerow({
                            "prefix": prefix,
                            "layer":  l,
                            "head":   h,
                            "das":    float(mat[l, h].item()),
                        })
        print(f"[ResultWriter] CSV → {path}")