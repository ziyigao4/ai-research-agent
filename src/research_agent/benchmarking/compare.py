"""Benchmark the agent's experiment selection against simple alternatives under equal budgets.

Every strategy gets the same baselines for free, then the same number of configuration evaluations.
Evaluations go through the normal ExperimentRunner (in-process, separate database, no MLflow), so
benchmark runs never mix with the project's research record. Selection uses validation data only.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any

from ..analysis.stats import mean_std
from ..execution.executor import InProcessExecutor
from ..execution.runner import ExperimentRegistry, ExperimentRunner
from ..models import ExperimentProposal, ExperimentSpec, ResourceLimits, stable_hash
from ..reasoner import HeuristicReasoner
from ..storage import Store


class ConfigEvaluator:
    """Mean validation metric over seeds for a configuration; cached, since runs are deterministic given seed."""

    def __init__(self, ctx, bench_dir: Path):
        self.ctx, self.adapter = ctx, ctx.adapter()
        self.plan = ctx.store.get_record("plan", "current")
        self.profile = ctx.store.get_record("dataset_profile", "current")
        if not self.plan or not self.profile:
            raise RuntimeError("benchmark needs an approved research plan; run `research-agent plan` first")
        bench_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(bench_dir / "benchmark.db")
        self.runner = ExperimentRunner(
            ctx.ws.dir, ctx.cfg.adapter, self.store, InProcessExecutor(), tracker=None, runs_dir=bench_dir / "runs"
        )
        self.reg = ExperimentRegistry(self.store)
        self.cache: dict[str, float | None] = {}
        self.runs = 0

    def __call__(self, params: dict[str, Any]) -> float | None:
        params = self.adapter.canonicalize(dict(params))
        key = stable_hash(params)
        if key in self.cache:
            return self.cache[key]
        values = []
        for seed in self.plan["seeds"]:
            spec = ExperimentSpec(project_id=f"{self.ctx.ws.name}-benchmark", experiment_id=self.reg.next_id(), hypothesis="selection benchmark", config_name=key,
                                  model_cfg=params, seed=seed, split=self.plan["split"], dataset_fingerprint=self.profile["fingerprint"],
                                  proposed_by="benchmark", resource_limits=ResourceLimits(timeout_s=self.ctx.cfg.execution.timeout_s))  # fmt: skip
            self.reg.register(spec)
            res = self.runner.run(spec)
            self.runs += 1
            if res.status == "completed":
                values.append(res.metrics["val"][self.plan["primary_metric"]])
        self.cache[key] = sum(values) / len(values) if len(values) == len(self.plan["seeds"]) else None
        return self.cache[key]


def _grid(space: dict[str, list[Any]], canonicalize) -> list[dict[str, Any]]:
    keys, seen, out = sorted(space), set(), []
    for combo in itertools.product(*(space[k] for k in keys)):
        p = canonicalize(dict(zip(keys, combo, strict=True)))
        if (h := stable_hash(p)) not in seen:
            seen.add(h)
            out.append(p)
    return out


def _trace(evaluate, picks, start_best: float | None, hib: bool) -> list[float | None]:
    best, trace = start_best, []
    for p in picks:
        v = evaluate(p)
        if v is not None and (best is None or (v > best if hib else v < best)):
            best = v
        trace.append(best)
    return trace


def run_benchmark(ctx, budget: int, repeats: int) -> dict[str, Any]:
    evaluate = ConfigEvaluator(ctx, ctx.ws.path("artifacts", "benchmark"))
    adapter, plan = evaluate.adapter, evaluate.plan
    space, hib, metric = plan["search_space"], plan["higher_is_better"], plan["primary_metric"]
    grid = _grid(space, adapter.canonicalize)
    budget = min(budget, len(grid))
    base = [
        {
            "name": b["name"],
            "params": b["params"],
            "mean": evaluate(b["params"]),
            "purpose": "baseline",
            "metric": metric,
            "higher_is_better": hib,
        }
        for b in plan["baselines"]
    ]
    done = [b["mean"] for b in base if b["mean"] is not None]
    start_best = (max(done) if hib else min(done)) if done else None
    base_hashes = {stable_hash(adapter.canonicalize(dict(b["params"]))) for b in base}
    results: dict[str, list[list[float | None]]] = {}
    notes: list[str] = []

    def sequential(proposer) -> list[float | None]:
        history, tried = [dict(b) for b in base], set(base_hashes)
        best, trace = start_best, []
        for i in range(budget):
            prop: ExperimentProposal | None = proposer(history, tried)
            if prop is None:
                trace += [best] * (budget - i)
                break
            p = adapter.canonicalize(dict(prop.params))
            tried.add(stable_hash(p))
            v = evaluate(p)
            history.append(
                {
                    "name": f"c{i}",
                    "params": p,
                    "mean": v,
                    "purpose": "candidate",
                    "metric": metric,
                    "higher_is_better": hib,
                }
            )
            if v is not None and (best is None or (v > best if hib else v < best)):
                best = v
            trace.append(best)
        return trace

    heuristic = HeuristicReasoner()
    for r in range(repeats):
        rng = random.Random(r)
        results.setdefault("random_search", []).append(_trace(evaluate, rng.sample(grid, budget), start_best, hib))
        results.setdefault("fixed_grid_order (manual baseline)", []).append(
            _trace(evaluate, grid[:budget], start_best, hib)
        )
        results.setdefault("agent:heuristic", []).append(
            sequential(lambda h, t: heuristic.propose_experiment(h, space, t, adapter.canonicalize))
        )
        if ctx.llm is not None:
            from ..phases.experiments import validate_proposal

            def llm_proposer(h, t):
                prop = ctx.reasoner.propose_experiment(h, space, t, adapter.canonicalize)
                params, _ = validate_proposal(prop, space, adapter.canonicalize, t)
                return (
                    ExperimentProposal(params=params)
                    if params is not None
                    else heuristic.propose_experiment(h, space, t, adapter.canonicalize)
                )

            results.setdefault(f"agent:{ctx.reasoner.mode}", []).append(sequential(llm_proposer))
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.ERROR)
            study = optuna.create_study(
                direction="maximize" if hib else "minimize", sampler=optuna.samplers.TPESampler(seed=r)
            )
            best, trace = start_best, []
            for _ in range(budget):
                trial = study.ask()
                p = {k: trial.suggest_categorical(k, v) for k, v in sorted(space.items())}
                v = evaluate(p)
                if v is None:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                else:
                    study.tell(trial, v)
                    if best is None or (v > best if hib else v < best):
                        best = v
                trace.append(best)
            results.setdefault("optuna_tpe", []).append(trace)
        except ImportError:
            if r == 0:
                notes.append("Optuna is not installed (pip install 'research-agent[optuna]'); it was not compared.")
    if ctx.llm is None:
        notes.append(
            "No LLM configured: 'agent' here is the deterministic heuristic proposer. LLM-driven selection was not benchmarked."
        )
    summary = {}
    for name, traces in results.items():
        finals = [t[-1] for t in traces if t and t[-1] is not None]
        m, sd = mean_std(finals) if finals else (None, None)
        summary[name] = {
            "final_best_mean": m,
            "final_best_std": sd,
            "repeats": len(traces),
            "distinct_outcomes": len({round(f, 9) for f in finals}),
            "traces": traces,
        }
    return {"metric": metric, "higher_is_better": hib, "budget": budget, "repeats": repeats, "seeds": plan["seeds"], "grid_size": len(grid),
            "baseline_best": start_best, "strategies": summary, "notes": notes, "unique_runs": evaluate.runs}  # fmt: skip


def render_benchmark(res: dict[str, Any]) -> str:
    L = ["# Experiment-selection benchmark", "",
         f"Validation `{res['metric']}`; each strategy evaluates {res['budget']} configuration(s) x {len(res['seeds'])} seeds after the shared baselines "
         f"(best baseline {res['baseline_best']}). Search space: {res['grid_size']} distinct configurations. {res['repeats']} repeat(s); {res['unique_runs']} unique runs executed (identical configurations are cached).", "",
         "| Strategy | Best-so-far after budget (mean ± std over repeats) | Repeats | Distinct outcomes |", "|---|---|---|---|"]  # fmt: skip
    for name, s in res["strategies"].items():
        val = "n/a" if s["final_best_mean"] is None else f"{s['final_best_mean']:.4f} ± {s['final_best_std']:.4f}"
        L.append(f"| {name} | {val} | {s['repeats']} | {s['distinct_outcomes']} |")
    L += ["", *[f"- Note: {n}" for n in res["notes"]],
          "- Deterministic strategies give the same outcome every repeat (distinct outcomes = 1), so their std of 0 is not evidence of reliability.",
          "- This is a descriptive comparison on validation data for one dataset and one small budget. **No claim of agent superiority is made**; "
          "that would need more repeats, held-out evaluation and multiple tasks.", ""]  # fmt: skip
    return "\n".join(L)
