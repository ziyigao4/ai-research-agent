"""Build the analysis record from tracked results. Pure functions over verified numbers."""

from __future__ import annotations

from typing import Any

from ..models import ExperimentSpec
from .stats import mean_std, paired_comparison


def aggregate(
    specs: list[ExperimentSpec], values: dict[str, float], metric: str, higher_is_better: bool
) -> list[dict[str, Any]]:
    """Group per-seed values by configuration. `values` maps experiment_id -> metric value (completed runs only)."""
    groups: dict[str, dict[str, Any]] = {}
    for s in specs:
        g = groups.setdefault(s.config_hash, {
            "config_hash": s.config_hash, "name": s.config_name, "params": {**s.model_cfg, **s.training_cfg}, "purpose": s.purpose,
            "proposed_by": s.proposed_by, "hypothesis": s.hypothesis, "by_seed": {}, "experiment_ids": [], "planned_seeds": 0,
            "metric": metric, "higher_is_better": higher_is_better, "first_id": s.experiment_id,
        })  # fmt: skip
        g["planned_seeds"] += 1
        g["experiment_ids"].append(s.experiment_id)
        if s.experiment_id in values:
            g["by_seed"][s.seed] = values[s.experiment_id]
    out = []
    for g in groups.values():
        vals = list(g["by_seed"].values())
        g["n"] = len(vals)
        g["mean"], g["std"] = (round(x, 6) for x in mean_std(vals)) if vals else (None, None)
        g["complete"] = g["n"] == g["planned_seeds"]
        out.append(g)
    return sorted(out, key=lambda g: g["first_id"])


def best_of(configs: list[dict[str, Any]], require_complete: bool = True) -> dict[str, Any] | None:
    pool = [c for c in configs if c["mean"] is not None and (c["complete"] or not require_complete)]
    if not pool:
        return None
    sign = 1 if pool[0]["higher_is_better"] else -1
    return max(pool, key=lambda c: (sign * c["mean"], -len(str(c["params"]))))


def compare_all(configs: list[dict[str, Any]], reference: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in configs:
        if c["config_hash"] == reference["config_hash"] or c["mean"] is None:
            continue
        cmp = paired_comparison(
            {int(k): v for k, v in c["by_seed"].items()},
            {int(k): v for k, v in reference["by_seed"].items()},
            c["higher_is_better"],
        )
        out.append(
            {
                "a": c["name"],
                "a_hash": c["config_hash"],
                "b": reference["name"],
                "b_hash": reference["config_hash"],
                **cmp,
            }
        )
    return out


def progress_stalled(configs: list[dict[str, Any]], patience: int, min_delta: float) -> bool:
    """True when the last `patience` non-baseline configurations failed to beat the running best by min_delta."""
    done = [c for c in configs if c["mean"] is not None]
    if not done:
        return False
    sign = 1 if done[0]["higher_is_better"] else -1
    best, stale = None, 0
    for c in done:
        score = sign * c["mean"]
        if best is None or score > best + min_delta:
            best, stale = score, 0
        elif c["purpose"] != "baseline":
            stale += 1
    return stale >= patience
