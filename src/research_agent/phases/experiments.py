"""EXPERIMENT_EXECUTION, EXPERIMENT_ANALYSIS and RESEARCH_ITERATION: the bounded research loop."""

from __future__ import annotations

import csv
from typing import Any

from ..analysis.compare import aggregate, best_of, compare_all, progress_stalled
from ..execution.runner import ExperimentRegistry, ExperimentRunner
from ..models import (
    Epistemic,
    Evidence,
    ExperimentProposal,
    ExperimentSpec,
    ResearchPlan,
    RunResult,
    stable_hash,
)
from ..workflow.states import Outcome, Phase
from .base import Context, PhaseHandler, PhaseResult
from .design import check_protected, register_config


def _plan(ctx: Context) -> ResearchPlan:
    return ResearchPlan.model_validate(ctx.store.get_record("plan", "current"))


class ExperimentExecution(PhaseHandler):
    phase = Phase.EXPERIMENT_EXECUTION
    inputs = "Registered experiment specs without a completed run"
    completion = (
        "Every registered experiment is completed, failed-after-retries, timed out or skipped; none is left runnable"
    )
    approval = "required if protected files changed since they were pinned"
    failure_states = (
        "FAILED on repeated execution failure; BUDGET_EXHAUSTED if compute budget runs out; PAUSED on request"
    )
    max_attempts = 1  # runs have their own retry policy; never re-run the whole phase automatically

    def run(self, ctx: Context) -> PhaseResult:
        reg = ExperimentRegistry(ctx.store)
        reg.mark_interrupted()
        if blocked := check_protected(ctx, self.phase):
            return blocked
        runner = ExperimentRunner(ctx.ws.dir, ctx.cfg.adapter, ctx.store, ctx.executor, ctx.tracker)
        retries, cfg = ctx.cfg.execution.max_retries, ctx.cfg.budget
        ran = 0

        def pause_requested() -> bool:
            return ctx.workflow.state.pause_requested

        while pending := reg.runnable(retries):
            spec = pending[0]
            if pause_requested():
                return PhaseResult(Outcome.PAUSED, f"Paused with {len(pending)} experiment(s) still to run.")
            usage = ctx.budget.usage()
            if usage.compute_seconds >= cfg.max_compute_seconds or (
                cfg.max_gpu_hours and usage.gpu_hours >= cfg.max_gpu_hours
            ):
                return PhaseResult(
                    Outcome.BUDGET_EXHAUSTED,
                    f"Compute budget exhausted with {len(pending)} experiment(s) not run. Raise budget in project.yaml and resume, or run `report` for a partial report.",
                )
            if spec.resource_limits.gpu and not cfg.max_gpu_hours:
                return PhaseResult(
                    Outcome.BLOCKED,
                    f"{spec.experiment_id} needs a GPU but budget.max_gpu_hours is 0. Set a GPU budget to authorise it.",
                )
            result = runner.run(spec, should_cancel=pause_requested)
            ran += 1
            if hook := ctx.hooks.get("after_experiment"):
                hook(spec, result)
            if result.status == "cancelled":
                return PhaseResult(
                    Outcome.PAUSED, f"Paused; {spec.experiment_id} was cancelled mid-run and will be re-run on resume."
                )
            if result.status in ("failed", "timeout"):
                exhausted = (
                    result.status == "timeout"
                    or sum(a["status"] == "failed" for a in reg.attempts(spec.experiment_id)) > retries
                )
                if not exhausted:
                    ctx.store.log_event(
                        "recovery_attempt",
                        tool="experiment_runner",
                        experiment=spec.experiment_id,
                        reason="retrying failed run",
                    )
                else:
                    self._skip_siblings(reg, spec)
                    ctx.memory.add_once("experiment", Epistemic.VERIFIED, f"{spec.experiment_id} ({spec.config_name}, seed {spec.seed}) {result.status}: {result.error[:200]}",
                                        evidence=[Evidence(kind="experiment", ref=spec.experiment_id)], source="execution")  # fmt: skip
                if reg.consecutive_failures() >= cfg.max_consecutive_failures:
                    return PhaseResult(
                        Outcome.FAILED,
                        f"Repeated execution failure ({reg.consecutive_failures()} in a row). Last error: {result.error[:300]}",
                    )
            elif result.attempt > 1:
                ctx.store.log_event("recovery_success", experiment=spec.experiment_id)
        completed = sum(reg.status(s.experiment_id) == "completed" for s in reg.specs())
        if completed == 0:
            return PhaseResult(Outcome.FAILED, "No experiment has completed successfully.")
        return PhaseResult(
            Outcome.DONE,
            f"Ran {ran} run(s) this pass; {completed} experiment(s) completed in total.",
            {"ran": ran, "completed": completed},
        )

    @staticmethod
    def _skip_siblings(reg: ExperimentRegistry, failed: ExperimentSpec) -> None:
        """A configuration that cannot run on one seed is not attempted on the others."""
        for s in reg.specs():
            if (
                s.config_hash == failed.config_hash
                and s.evaluation_protocol == failed.evaluation_protocol
                and reg.status(s.experiment_id) == "planned"
            ):
                attempt = reg.begin(s.experiment_id)
                reg.finalize(
                    RunResult(
                        experiment_id=s.experiment_id,
                        attempt=attempt,
                        status="skipped",
                        error=f"same configuration failed as {failed.experiment_id}",
                    )
                )

    def validate(self, ctx: Context, result: PhaseResult) -> list[str]:
        left = ExperimentRegistry(ctx.store).runnable(ctx.cfg.execution.max_retries)
        return [f"{len(left)} experiment(s) still runnable"] if left else []


# =========================================================================== analysis


def build_analysis(ctx: Context) -> tuple[dict[str, Any], list[str]]:
    """Read results back from MLflow, cross-check them against the immutable run records, aggregate."""
    reg, plan = ExperimentRegistry(ctx.store), _plan(ctx)
    metric = plan.primary_metric
    specs = reg.specs()
    problems: list[str] = []
    val: dict[str, float] = {}
    test: dict[str, float] = {}
    failed = []
    for s in specs:
        st = reg.status(s.experiment_id)
        if st != "completed":
            last = reg.attempts(s.experiment_id)
            failed.append(
                {
                    "experiment_id": s.experiment_id,
                    "config": s.config_name,
                    "seed": s.seed,
                    "status": st,
                    "error": last[-1]["result"].get("error", "") if last else "",
                }
            )
            continue
        tracked = ctx.tracker.metrics_for(s.experiment_id)
        record = reg.result(s.experiment_id)
        if tracked is None:
            problems.append(f"{s.experiment_id}: completed in the run log but missing from MLflow")
            continue
        for split, target in (("val", val), ("test", test)):
            key = f"{split}_{metric}"
            if split not in record.metrics:
                continue
            if key not in tracked["metrics"] or abs(tracked["metrics"][key] - record.metrics[split][metric]) > 1e-9:
                problems.append(f"{s.experiment_id}: {key} in MLflow does not match the run record")
                continue
            if split == "val" and s.evaluation_protocol == "confirmatory":
                continue  # confirmatory runs contribute test numbers only; selection used their model-selection twins
            target[s.experiment_id] = tracked["metrics"][key]

    sel_specs = [s for s in specs if s.evaluation_protocol != "confirmatory"]
    conf_specs = [s for s in specs if s.evaluation_protocol == "confirmatory"]
    configs = aggregate(sel_specs, val, metric, plan.higher_is_better)
    baselines = [c for c in configs if c["purpose"] == "baseline" and c["mean"] is not None]
    simple = baselines[0] if baselines else None
    best_baseline = best_of(baselines, require_complete=False)
    best = best_of(configs) or best_of(configs, require_complete=False)
    analysis: dict[str, Any] = {
        "metric": metric, "higher_is_better": plan.higher_is_better, "configs": configs, "failed": failed,
        "best": best["config_hash"] if best else None, "simple_baseline": simple["config_hash"] if simple else None,
        "best_baseline": best_baseline["config_hash"] if best_baseline else None,
        "validation_comparisons": compare_all(configs, best_baseline) if best_baseline else [],
        "confirmatory": None, "claims_allowed": plan.performance_claims_allowed,
    }  # fmt: skip
    if conf_specs:
        tconfigs = aggregate(conf_specs, test, metric, plan.higher_is_better)
        ref = next(
            (c for c in tconfigs if simple and c["config_hash"] == simple["config_hash"] and c["mean"] is not None),
            None,
        )
        comparisons = compare_all(tconfigs, ref) if ref else []
        # The comparison that matters most: the selected configuration against the strongest baseline.
        t_by = {c["config_hash"]: c for c in tconfigs if c["mean"] is not None}
        sel, bb = t_by.get(analysis["best"]), t_by.get(analysis["best_baseline"])
        if sel and bb and sel is not bb and bb is not ref:
            comparisons += compare_all([sel], bb)
        analysis["confirmatory"] = {"configs": tconfigs, "comparisons": comparisons,
                                    "complete": all(c["complete"] for c in tconfigs) and bool(tconfigs)}  # fmt: skip
    return analysis, problems


class ExperimentAnalysis(PhaseHandler):
    phase = Phase.EXPERIMENT_ANALYSIS
    inputs = "Completed runs in MLflow and the immutable run records"
    outputs = ("results_summary", "experiment_history")
    completion = "Every completed run read back from MLflow and matching its run record; summary and history written"
    failure_states = "FAILED if tracked metrics disagree with run records (possible tampering or tracking failure)"

    def run(self, ctx: Context) -> PhaseResult:
        from ..reporting.report import render_results_summary

        analysis, problems = build_analysis(ctx)
        ctx.store.put_record("analysis", "current", analysis)
        ctx.store.put_record("analysis_problems", "current", problems)
        facts = {"metric": analysis["metric"], "configs": [{k: c[k] for k in ("name", "params", "purpose", "n", "mean", "std")} for c in analysis["configs"]],
                 "validation_comparisons": analysis["validation_comparisons"], "confirmatory": analysis["confirmatory"], "failed": analysis["failed"]}  # fmt: skip
        interp = ctx.reasoner.interpret(facts)
        ctx.store.put_record("interpretation", "current", interp.model_dump(mode="json"))

        mem = ctx.memory
        for c in analysis["configs"]:
            if c["mean"] is not None:
                mem.add_once("experiment", Epistemic.VERIFIED, f"Config '{c['name']}' {c['params']}: validation {c['metric']} = {c['mean']:.4f} +/- {c['std']:.4f} over {c['n']} seed(s).",
                             evidence=[Evidence(kind="experiment", ref=e) for e in c["experiment_ids"]], source="analysis")  # fmt: skip
        for cmp in analysis["validation_comparisons"]:
            mem.add_once("experiment", Epistemic.VERIFIED, f"Validation comparison '{cmp['a']}' vs '{cmp['b']}': mean paired diff {cmp['mean_diff']}, 95% CI {cmp['ci95']} -> {cmp['verdict']}.",
                         evidence=[Evidence(kind="artifact", ref="reports/results_summary.md")], source="analysis")  # fmt: skip
        for h in interp.likely_explanations:
            mem.add_once("experiment", Epistemic.HYPOTHESIS, f"Possible explanation: {h}", source=ctx.reasoner.mode)
        for h in interp.missing_controls:
            mem.add_once("experiment", Epistemic.HYPOTHESIS, f"Missing control/ablation: {h}", source=ctx.reasoner.mode)

        write_history(ctx)
        ctx.ws.artifact("results_summary").write_text(render_results_summary(ctx, analysis, interp))
        best = next((c for c in analysis["configs"] if c["config_hash"] == analysis["best"]), None)
        msg = f"Best on validation: {best['name']} ({best['mean']:.4f})" if best else "No completed configuration."
        return PhaseResult(Outcome.DONE, msg, {"best": best["name"] if best else None, "problems": problems})

    def validate(self, ctx: Context, result: PhaseResult) -> list[str]:
        return super().validate(ctx, result) + list(result.outputs.get("problems", []))


# =========================================================================== iteration


def validate_proposal(
    p: ExperimentProposal | None, space: dict[str, list[Any]], canonicalize, tried: set[str]
) -> tuple[dict[str, Any] | None, str]:
    """Deterministic gate on anything a reasoner proposes."""
    if p is None:
        return None, "no proposal"
    unknown = [k for k in p.params if k not in space]
    if unknown:
        return None, f"parameters outside the declared search space: {unknown}"
    missing = [k for k in space if k not in p.params]
    if missing:
        return None, f"missing parameters: {missing}"
    bad = {k: v for k, v in p.params.items() if v not in space[k]}
    if bad:
        return None, f"values outside the declared search space: {bad}"
    params = canonicalize(dict(p.params))
    if stable_hash(params) in tried:
        return None, "configuration already tried"
    return params, ""


class ResearchIteration(PhaseHandler):
    phase = Phase.RESEARCH_ITERATION
    inputs = "Analysis record, budget usage, search space"
    completion = "Either a validated next experiment is registered (loop), confirmatory runs are scheduled (loop), or the loop is closed with stated reasons"
    approval = (
        "required when a proposed run's estimated cost exceeds approvals.experiment_seconds_threshold or needs a GPU"
    )
    failure_states = (
        "Cannot loop forever: bounded by max_experiments, compute/LLM budgets, patience, and max_workflow_steps"
    )

    def run(self, ctx: Context) -> PhaseResult:
        analysis = ctx.store.get_record("analysis", "current")
        plan, adapter, reg = _plan(ctx), ctx.adapter(), ExperimentRegistry(ctx.store)
        loop = ctx.store.get_record("loop", "state") or {
            "stop_reasons": [],
            "confirmatory_scheduled": False,
            "decisions": [],
        }
        configs = analysis["configs"]

        def close(message: str) -> PhaseResult:
            ctx.store.put_record("loop", "state", loop)
            return PhaseResult(Outcome.DONE, message, {"stop_reasons": loop["stop_reasons"]})

        if loop["confirmatory_scheduled"]:
            return close("Confirmatory evaluation finished; closing the research loop.")

        # ---- 1. stopping conditions (all deterministic)
        reasons = ctx.budget.compute_stop_reasons()
        remaining = ctx.budget.experiments_remaining()
        if not reasons and remaining < len(plan.seeds):
            reasons.append(
                f"maximum experiments reached: {remaining} run(s) left, a configuration needs {len(plan.seeds)} seeds"
            )
        if progress_stalled(configs, ctx.cfg.budget.patience, ctx.cfg.budget.min_delta):
            reasons.append(
                f"no meaningful progress: last {ctx.cfg.budget.patience} candidate configurations did not improve validation {plan.primary_metric} by {ctx.cfg.budget.min_delta}"
            )
        if reg.consecutive_failures() >= ctx.cfg.budget.max_consecutive_failures:
            reasons.append("repeated execution failure")

        # ---- 2. otherwise ask for the next experiment and gate it
        params, proposal, proposer = None, None, ctx.reasoner.mode
        if not reasons:
            space = plan.search_space
            tried = {stable_hash({**s.model_cfg, **s.training_cfg}) for s in reg.specs()}  # flat-params hash
            history = [
                {k: c[k] for k in ("name", "params", "purpose", "n", "mean", "std", "metric", "higher_is_better")}
                for c in configs
            ]
            proposal = ctx.reasoner.propose_experiment(
                history, space, tried, adapter.canonicalize, ctx.memory.context(("experiment", "dataset"), 3000)
            )
            params, why = validate_proposal(proposal, space, adapter.canonicalize, tried)
            if params is None and ctx.llm is not None:
                # The LLM's suggestion was rejected by the gate: record it and fall back to the deterministic proposer.
                ctx.store.log_event(
                    "recovery_attempt", tool="propose_experiment", reason=f"LLM proposal rejected: {why}"
                )
                from ..reasoner import HeuristicReasoner

                proposal = HeuristicReasoner().propose_experiment(history, space, tried, adapter.canonicalize)
                params, why = validate_proposal(proposal, space, adapter.canonicalize, tried)
                proposer = "heuristic (fallback)"
            if params is None:
                reasons.append(f"research objectives completed for the declared search space ({why})")

        if params is not None:
            est = adapter.estimate_resources(params)
            if est.wall_seconds > ctx.cfg.approvals.experiment_seconds_threshold or est.gpu_hours > 0:
                status = ctx.require_approval("expensive_experiment", f"exp:{stable_hash(params)}", self.phase,
                                              f"Run {params} x {len(plan.seeds)} seeds: ~{est.wall_seconds:.0f}s and {est.gpu_hours:.2f} GPU-h each", {"params": params})  # fmt: skip
                if status == "pending":
                    return PhaseResult(Outcome.NEEDS_APPROVAL, "Next experiment is expensive; approval required.")
                if status == "rejected":
                    reasons.append("required human approval was declined for the next experiment")
                    params = None
        if params is not None:
            best = next((c for c in configs if c["config_hash"] == analysis["best"]), None)
            parents = {s.seed: s.experiment_id for s in reg.specs() if best and s.config_hash == best["config_hash"]}
            name = "cand-" + stable_hash(params, 6)
            specs = register_config(
                ctx,
                name,
                params,
                "candidate",
                "model_selection",
                proposal.hypothesis or "Untested configuration.",
                proposer,
                parents,
            )
            cost = est.wall_seconds * len(specs)
            loop["decisions"].append({"action": "continue", "config": name, "params": params, "hypothesis": proposal.hypothesis, "rationale": proposal.rationale,
                                      "proposed_by": proposer, "estimated_seconds": cost, "experiments": [s.experiment_id for s in specs]})  # fmt: skip
            ctx.store.put_record("loop", "state", loop)
            ctx.memory.add_once(
                "experiment",
                Epistemic.HYPOTHESIS,
                f"[{name}] {proposal.hypothesis} (rationale: {proposal.rationale})",
                source=proposer,
            )
            return PhaseResult(
                Outcome.LOOP,
                f"Next: {name} {params} ({len(specs)} runs, ~{cost:.0f}s est.) proposed by {proposer}.",
                {"next": name},
            )

        # ---- 3. stop exploring; schedule the one-shot confirmatory evaluation if claims are possible
        loop["stop_reasons"] = reasons
        loop["decisions"].append({"action": "stop", "reasons": reasons})
        by_hash = {c["config_hash"]: c for c in configs}
        best, simple = by_hash.get(analysis["best"]), by_hash.get(analysis["simple_baseline"])
        if not plan.performance_claims_allowed:
            loop["confirmatory_skipped"] = (
                "Performance claims are blocked by the data feasibility review, so the test split was not evaluated."
            )
            return close(
                "Loop closed: " + "; ".join(reasons) + ". Confirmatory test evaluation skipped (claims blocked)."
            )
        if best is None or simple is None:
            loop["confirmatory_skipped"] = "No completed configuration/baseline pair to confirm."
            return close("Loop closed without a confirmable result: " + "; ".join(reasons))
        scheduled = []
        for c in {
            best["config_hash"]: best,
            simple["config_hash"]: simple,
            analysis["best_baseline"]: by_hash[analysis["best_baseline"]],
        }.values():
            parents = {s.seed: s.experiment_id for s in reg.specs() if s.config_hash == c["config_hash"]}
            scheduled += register_config(
                ctx,
                c["name"],
                c["params"],
                "confirmatory",
                "confirmatory",
                f"Confirmatory test evaluation of '{c['name']}' selected on validation.",
                "plan",
                parents,
            )
        loop["confirmatory_scheduled"] = True
        ctx.store.put_record("loop", "state", loop)
        if not scheduled:
            return close("Loop closed: " + "; ".join(reasons))
        return PhaseResult(
            Outcome.LOOP,
            f"Exploration stopped ({'; '.join(reasons)}). Scheduled {len(scheduled)} confirmatory test run(s).",
            {"confirmatory": len(scheduled)},
        )

    def validate(self, ctx: Context, result: PhaseResult) -> list[str]:
        if result.outcome == Outcome.LOOP and not ExperimentRegistry(ctx.store).runnable(ctx.cfg.execution.max_retries):
            return ["loop requested but no experiment is runnable"]
        return []


def write_history_rows(ctx: Context) -> list[list[Any]]:
    reg = ExperimentRegistry(ctx.store)
    rows = []
    for s in reg.specs():
        res, att = reg.result(s.experiment_id), reg.attempts(s.experiment_id)
        last = (
            RunResult.model_validate(att[-1]["result"]) if att and att[-1]["finalized"] and att[-1]["result"] else None
        )
        r = res or last
        metrics = "; ".join(f"{sp}_{k}={v:.6f}" for sp, m in (res.metrics if res else {}).items() for k, v in m.items())
        rows.append([s.experiment_id, s.parent_experiment or "", s.config_name, s.config_hash, s.purpose, s.evaluation_protocol, s.seed,
                     str({**s.model_cfg, **s.training_cfg}), reg.status(s.experiment_id), len(att), metrics, r.runtime_s if r else "", r.max_rss_mb if r else "",
                     s.git_commit[:10], s.code_fingerprint, s.dataset_fingerprint, r.mlflow_run_id if r else "", s.proposed_by, s.hypothesis, (r.error if r else "")[:200]])  # fmt: skip
    return rows


HISTORY_COLUMNS = ["experiment_id", "parent_experiment", "config_name", "config_hash", "purpose", "protocol", "seed", "params", "status", "attempts",
                   "metrics", "runtime_s", "max_rss_mb", "git_commit", "code_fingerprint", "dataset_fingerprint", "mlflow_run_id", "proposed_by", "hypothesis", "error"]  # fmt: skip


def write_history(ctx: Context) -> None:
    with ctx.ws.artifact("experiment_history").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HISTORY_COLUMNS)
        w.writerows(write_history_rows(ctx))
