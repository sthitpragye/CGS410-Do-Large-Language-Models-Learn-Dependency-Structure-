from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from src.alignment.dependency_alignment import AlignedDependency


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    statistic:   float
    p_value:     float
    significant: bool
    test_name:   str
    layer:       int
    head:        int
    n_real:      int
    n_baseline:  int
    effect_size: float = 0.0


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test (no scipy dependency via manual impl)
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank(
    real_weights:     List[float],
    baseline_weights: List[float],
) -> Tuple[float, float]:
    # Pair up by taking differences (truncate to shorter length)
    n = min(len(real_weights), len(baseline_weights))
    if n < 6:
        # Too few observations — return non-significant
        return 0.0, 1.0

    diffs = [real_weights[i] - baseline_weights[i] for i in range(n)]
    diffs = [d for d in diffs if d != 0.0]   # exclude ties

    if not diffs:
        return 0.0, 1.0

    # Rank absolute differences
    abs_diffs  = [abs(d) for d in diffs]
    sorted_abs = sorted(enumerate(abs_diffs), key=lambda x: x[1])
    ranks      = [0.0] * len(diffs)

    i = 0
    while i < len(sorted_abs):
        j = i
        while j < len(sorted_abs) - 1 and sorted_abs[j+1][1] == sorted_abs[j][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[sorted_abs[k][0]] = avg_rank
        i = j + 1

    W_plus  = sum(ranks[i] for i, d in enumerate(diffs) if d > 0)
    W_minus = sum(ranks[i] for i, d in enumerate(diffs) if d < 0)
    # Cast to float explicitly — sum() over floats is float, but guard anyway
    W     = float(min(W_plus, W_minus))
    n_eff = len(diffs)

    # Normal approximation
    mu    = n_eff * (n_eff + 1) / 4.0
    sigma = math.sqrt(n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0)
    if sigma == 0:
        return W, 1.0

    z       = (W - mu) / sigma
    p_value = 2 * _standard_normal_cdf(z)   # two-tailed

    return W, min(p_value, 1.0)


def _standard_normal_cdf(z: float) -> float:
    """CDF of standard normal using math.erfc (no scipy required)."""
    return 0.5 * math.erfc(-z / math.sqrt(2))


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------

def permutation_test(
    real_weights:     List[float],
    baseline_weights: List[float],
    n_permutations:   int = 1000,
    seed:             int = 42,
) -> Tuple[float, float]:
    import random
    rng = random.Random(seed)

    if not real_weights or not baseline_weights:
        return 0.0, 1.0

    observed_diff = (
        sum(real_weights) / len(real_weights)
        - sum(baseline_weights) / len(baseline_weights)
    )

    combined = real_weights + baseline_weights
    n_real   = len(real_weights)
    count    = 0

    for _ in range(n_permutations):
        rng.shuffle(combined)
        perm_real     = combined[:n_real]
        perm_baseline = combined[n_real:]
        perm_diff = (
            sum(perm_real) / len(perm_real)
            - sum(perm_baseline) / len(perm_baseline)
        )
        if perm_diff >= observed_diff:
            count += 1

    p_value = count / n_permutations
    return observed_diff, p_value


# ---------------------------------------------------------------------------
# Effect size
# ---------------------------------------------------------------------------

def cohens_d(sample1: List[float], sample2: List[float]) -> float:
    if len(sample1) < 2 or len(sample2) < 2:
        return 0.0

    mean1 = sum(sample1) / len(sample1)
    mean2 = sum(sample2) / len(sample2)
    var1  = sum((x - mean1) ** 2 for x in sample1) / (len(sample1) - 1)
    var2  = sum((x - mean2) ** 2 for x in sample2) / (len(sample2) - 1)

    pooled_sd = math.sqrt((var1 + var2) / 2)

    if pooled_sd == 0:
        # Means are equal → no effect; means differ → infinite effect size
        if mean1 == mean2:
            return 0.0
        return math.copysign(float("inf"), mean1 - mean2)

    return (mean1 - mean2) / pooled_sd


# ---------------------------------------------------------------------------
# Multi-head testing with correction
# ---------------------------------------------------------------------------

def test_all_heads(
    all_deps:         List[AlignedDependency],
    baseline_weights: Dict[Tuple[int, int], List[float]],
    num_layers:       int,
    num_heads:        int,
    alpha:            float = 0.05,
    method:           str   = "wilcoxon",
    correct:          bool  = True,
) -> Dict[Tuple[int, int], TestResult]:
    n_tests = num_layers * num_heads
    results: Dict[Tuple[int, int], TestResult] = {}

    for l in range(num_layers):
        for h in range(num_heads):
            real_w = [float(d.attn_weights[l, h].item()) for d in all_deps]
            base_w = baseline_weights.get((l, h), [])

            if not real_w or not base_w:
                results[(l, h)] = TestResult(
                    statistic=0.0, p_value=1.0, significant=False,
                    test_name=method, layer=l, head=h,
                    n_real=len(real_w), n_baseline=len(base_w),
                )
                continue

            if method == "wilcoxon":
                stat, p = wilcoxon_signed_rank(real_w, base_w)
            else:
                stat, p = permutation_test(real_w, base_w)

            effect = cohens_d(real_w, base_w)

            # Bonferroni correction
            corrected_alpha = alpha / n_tests if correct else alpha

            results[(l, h)] = TestResult(
                statistic   = stat,
                p_value     = p,
                significant = p < corrected_alpha,
                test_name   = method,
                layer       = l,
                head        = h,
                n_real      = len(real_w),
                n_baseline  = len(base_w),
                effect_size = effect,
            )

    return results


def significant_heads(
    test_results: Dict[Tuple[int, int], TestResult],
) -> List[Tuple[int, int]]:
    return [lh for lh, r in test_results.items() if r.significant]