"""Deterministic statistics for experiment comparison. No LLM is involved in any number."""

from __future__ import annotations

import math
from typing import Any

# two-sided 95% Student-t critical values, df = 1..30
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]  # fmt: skip
MIN_SEEDS_FOR_CLAIM = 3


def mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return m, sd


def paired_comparison(a: dict[int, float], b: dict[int, float], higher_is_better: bool = True) -> dict[str, Any]:
    """Compare configuration A against B on shared seeds: mean paired difference with a 95% t-interval.

    The interval reflects training-seed variance on a FIXED split. It does not capture
    data-sampling variance, so 'supported' means 'robust to seed', not 'will generalise'.
    """
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    n = len(diffs)
    out: dict[str, Any] = {"n_paired_seeds": n, "seeds": seeds, "diffs": [round(d, 6) for d in diffs]}
    if n == 0:
        return {**out, "mean_diff": None, "ci95": None, "verdict": "no shared seeds", "supported": False}
    m, sd = mean_std(diffs)
    out["mean_diff"] = round(m, 6)
    if n < 2:
        return {
            **out,
            "ci95": None,
            "verdict": "inconclusive: single seed, no uncertainty estimate",
            "supported": False,
        }
    half = T95[min(n - 1, 30) - 1] * sd / math.sqrt(n)
    lo, hi = m - half, m + half
    out["ci95"] = [round(lo, 6), round(hi, 6)]
    excludes_zero = lo > 0 or hi < 0
    if n < MIN_SEEDS_FOR_CLAIM:
        verdict, supported = f"inconclusive: only {n} paired seeds (need >= {MIN_SEEDS_FOR_CLAIM})", False
    elif not excludes_zero:
        verdict, supported = "inconclusive: 95% interval of the paired difference includes 0", False
    else:
        better = (m > 0) == higher_is_better
        verdict, supported = (
            f"supported: A is {'better' if better else 'worse'} than B across seeds (95% interval excludes 0)",
            True,
        )
    return {
        **out,
        "verdict": verdict,
        "supported": supported,
        "a_better": (m > 0) == higher_is_better if m != 0 else None,
    }
