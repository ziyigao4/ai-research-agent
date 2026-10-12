"""RESEARCH_DESIGN and BASELINE_IMPLEMENTATION."""

from __future__ import annotations

import fnmatch
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from ..execution.executor import scrubbed_env
from ..execution.runner import ExperimentRegistry, code_fingerprint
from ..models import (
    Epistemic,
    Evidence,
    ExperimentSpec,
    FeasibilityReport,
    PlannedConfig,
    ResearchPlan,
    ResourceLimits,
    stable_hash,
)
from ..workflow.states import Outcome, Phase
from .base import Context, PhaseHandler, PhaseResult

STAGES = {
    "exploratory": "Free-form probing. Never reported as a result; never touches the test split.",
    "model_selection": "Baselines and candidates compared on the VALIDATION split over all seeds. Used to choose a configuration.",
    "confirmatory": "The selected configuration and the simple baseline evaluated ONCE on the held-out TEST split. Only these numbers support claims.",
}


def build_plan(ctx: Context) -> ResearchPlan:
    spec, adapter, cfg = ctx.spec(), ctx.adapter(), ctx.cfg
    feas = FeasibilityReport.model_validate(ctx.store.get_record("feasibility", "current"))
    baselines = [
        PlannedConfig(
            name=b["name"],
            params=adapter.canonicalize(b["params"]),
            purpose="baseline",
            rationale=b.get("rationale", ""),
        )
        for b in adapter.baseline_configs()
    ]
    space = adapter.search_space()
    seeds = cfg.execution.seeds
    est = [adapter.estimate_resources(b.params) for b in baselines]
    per_run = max((e.wall_seconds for e in est), default=60.0)
    budget = {
        "max_experiments": cfg.budget.max_experiments, "max_compute_seconds": cfg.budget.max_compute_seconds,
        "max_gpu_hours": cfg.budget.max_gpu_hours, "max_llm_tokens": cfg.budget.max_llm_tokens, "max_llm_cost_usd": cfg.budget.max_llm_cost_usd,
        "estimated_seconds_per_run": per_run, "estimated_baseline_seconds": sum(e.wall_seconds for e in est) * len(seeds),
        "estimated_worst_case_seconds": per_run * (cfg.budget.max_experiments + 3 * len(seeds)),
        "uses_gpu": any(e.gpu_hours > 0 for e in est),
    }  # fmt: skip
    facts = {
        "baselines": [b.model_dump() for b in baselines], "search_space": space, "seeds": seeds, "split": adapter.split_spec().as_dict(),
        "primary_metric": adapter.primary_metric, "feasibility_decision": feas.decision.value,
        "performance_claims_allowed": feas.performance_claims_allowed,
        "data_warnings": [f"{f.check}: {f.detail}" for f in feas.leakage if f.severity in ("critical", "warning")],
        "budget": budget, "scientific_constraints": adapter.scientific_constraints(),
    }  # fmt: skip
    n = ctx.reasoner.plan_narrative(spec, facts)
    plan = ResearchPlan(
        hypotheses=n.hypotheses or spec.hypotheses,
        dataset_plan=(
            f"Dataset '{feas.dataset}' (fingerprint {feas.dataset_fingerprint}). Split: {adapter.split_spec().as_dict()}. "
            "Validation and test rows are drawn from gold labels only; unlabelled and non-gold rows are training-only."
        ),
        baselines=baselines, methodology=n.methodology, architecture_choices=n.architecture_choices, training_objectives=n.training_objectives,
        primary_metric=adapter.primary_metric, higher_is_better=adapter.higher_is_better, metrics=spec.metrics or [adapter.primary_metric],
        ablations=n.ablations, robustness_checks=n.robustness_checks,
        statistical_plan=(
            f"Every configuration runs on seeds {seeds}. Configurations are compared by paired per-seed differences with a 95% t-interval. "
            "A difference is called 'supported' only with >= 3 paired seeds and an interval excluding 0; otherwise 'inconclusive'. "
            "Intervals capture seed variance on a fixed split, not data-sampling variance."
        ),
        seeds=seeds, split=adapter.split_spec().as_dict(), search_space=space, stages=STAGES, budget=budget, risks=n.risks,
        scientific_constraints=adapter.scientific_constraints(), performance_claims_allowed=feas.performance_claims_allowed,
        generated_by=ctx.reasoner.mode,
    )  # fmt: skip
    plan.plan_hash = stable_hash(plan.model_dump(mode="json", exclude={"plan_hash"}))
    return plan


def render_plan(plan: ResearchPlan, spec_question: str) -> str:
    L = ["# Research Plan", "", f"Plan hash: `{plan.plan_hash}` - narrative written by: {plan.generated_by}", "",
         f"**Research question:** {spec_question}", ""]  # fmt: skip
    if not plan.performance_claims_allowed:
        L += [
            "> **Performance claims are blocked** by the data feasibility review. Results from this plan are exploratory only.",
            "",
        ]
    L += [
        "## Hypotheses (to be tested - not yet supported)",
        *([f"- H{i}: {h}" for i, h in enumerate(plan.hypotheses, 1)] or ["- none stated in the proposal"]),
        "",
    ]
    L += ["## Dataset usage", plan.dataset_plan, ""]
    L += [
        "## Baselines (fixed by the project adapter)",
        *[f"- `{b.name}`: {b.params} {('- ' + b.rationale) if b.rationale else ''}" for b in plan.baselines],
        "",
    ]
    L += [
        "## Methodology",
        plan.methodology,
        "",
        "### Architecture choices",
        plan.architecture_choices,
        "",
        "### Training objectives",
        plan.training_objectives,
        "",
    ]
    L += ["## Search space", *[f"- `{k}`: {v}" for k, v in plan.search_space.items()], ""]
    L += [
        "## Evaluation",
        f"- Primary metric: `{plan.primary_metric}` ({'higher' if plan.higher_is_better else 'lower'} is better)",
        f"- Metrics named in the proposal: {', '.join(plan.metrics)}",
        "",
    ]
    L += ["## Experiment stages", *[f"- **{k}**: {v}" for k, v in plan.stages.items()], ""]
    L += ["## Ablation plan", *([f"- {a}" for a in plan.ablations] or ["- none"]), ""]
    L += ["## Robustness checks", *([f"- {a}" for a in plan.robustness_checks] or ["- none"]), ""]
    L += ["## Statistical validation", plan.statistical_plan, ""]
    L += ["## Compute and budget", *[f"- {k}: {v}" for k, v in plan.budget.items()], ""]
    L += [
        "## Risk register",
        "",
        "| Risk | Likelihood | Impact | Mitigation |",
        "|---|---|---|---|",
        *[f"| {r.risk} | {r.likelihood} | {r.impact} | {r.mitigation} |" for r in plan.risks],
        "",
    ]
    L += [
        "## Scientific constraints",
        *([f"- {c}" for c in plan.scientific_constraints] or ["- none declared by the adapter"]),
        "",
    ]
    return "\n".join(L)


class ResearchDesign(PhaseHandler):
    phase = Phase.RESEARCH_DESIGN
    inputs = "Specification, feasibility report, adapter-declared baselines and search space, budget"
    outputs = ("research_plan", "experiment_plan")
    completion = "Plan written with >= 1 simple baseline, and approved"
    approval = "always (approvals.require_plan_approval); the approval is bound to the plan hash"
    failure_states = "BLOCKED without an adapter or if the plan is rejected"

    def run(self, ctx: Context) -> PhaseResult:
        if not ctx.has_adapter():
            return PhaseResult(
                Outcome.BLOCKED, f"No project adapter at {ctx.cfg.adapter}. See docs/HOW_TO_ADD_NEW_PROJECT.md."
            )
        plan = build_plan(ctx)
        if not plan.baselines:
            return PhaseResult(
                Outcome.BLOCKED, "The adapter declares no baseline. At least one simple baseline is required."
            )
        ctx.store.put_record("plan", "current", plan.model_dump(mode="json"))
        ctx.ws.artifact("research_plan").write_text(render_plan(plan, ctx.spec().research_question))
        ctx.ws.artifact("experiment_plan").write_text(yaml.safe_dump(
            {"plan_hash": plan.plan_hash, "primary_metric": plan.primary_metric, "higher_is_better": plan.higher_is_better, "seeds": plan.seeds,
             "split": plan.split, "baselines": [b.model_dump() for b in plan.baselines], "search_space": plan.search_space,
             "stages": plan.stages, "budget": plan.budget}, sort_keys=False))  # fmt: skip
        if ctx.cfg.approvals.require_plan_approval:
            b = plan.budget
            summary = (f"Approve research plan {plan.plan_hash}: {len(plan.baselines)} baseline(s) x {len(plan.seeds)} seeds, up to {b['max_experiments']} runs, "
                       f"worst case ~{b['estimated_worst_case_seconds']:.0f}s compute{' (GPU)' if b['uses_gpu'] else ' (CPU)'}")  # fmt: skip
            status = ctx.require_approval("research_plan", f"plan:{plan.plan_hash}", self.phase, summary, {"budget": b})
            if status == "pending":
                return PhaseResult(
                    Outcome.NEEDS_APPROVAL, "Research plan awaits approval (methodology/research_plan.md)."
                )
            if status == "rejected":
                return PhaseResult(
                    Outcome.BLOCKED,
                    "Research plan was rejected. Adjust the adapter/config/proposal, then resume to regenerate it.",
                )
            ctx.memory.add_once(
                "project",
                Epistemic.DECISION,
                f"User approved research plan {plan.plan_hash}.",
                evidence=[Evidence(kind="artifact", ref="methodology/research_plan.md")],
                source="approval",
            )
        return PhaseResult(Outcome.DONE, f"Research plan {plan.plan_hash} ready.", {"plan_hash": plan.plan_hash})


# --------------------------------------------------------------------------- implementation


def protected_hashes(project_dir: Path, globs: list[str]) -> dict[str, str]:
    out = {}
    for f in sorted(project_dir.rglob("*")):
        rel = f.relative_to(project_dir).as_posix()
        if (
            f.is_file()
            and ".git/" not in rel
            and "__pycache__" not in rel
            and any(fnmatch.fnmatch(rel, g) for g in globs)
        ):
            if rel.startswith(("datasets/", "artifacts/")) and f.stat().st_size > 50_000_000:
                out[rel] = f"size:{f.stat().st_size}"  # very large data files: size only
            else:
                out[rel] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return out


def check_protected(ctx: Context, phase: Phase) -> PhaseResult | None:
    """Evaluation code and data are pinned once approved. Any later change needs explicit approval."""
    current = protected_hashes(ctx.ws.dir, ctx.cfg.code.protected_globs)
    pinned = ctx.store.get_record("protected_hashes", "current")
    if pinned is None or pinned == current:
        ctx.store.put_record("protected_hashes", "current", current)
        return None
    changed = sorted(k for k in set(pinned) | set(current) if pinned.get(k) != current.get(k))
    status = ctx.require_approval(
        "protected_change",
        f"protected:{stable_hash(current)}",
        phase,
        f"Protected files changed: {', '.join(changed)}",
        {"changed": changed},
    )
    if status == "approved":
        ctx.store.put_record("protected_hashes", "current", current)
        ctx.memory.add_once(
            "project",
            Epistemic.DECISION,
            f"User approved changes to protected files: {', '.join(changed)}.",
            source="approval",
        )
        return None
    if status == "rejected":
        return PhaseResult(
            Outcome.BLOCKED, f"Change to protected files rejected ({', '.join(changed)}). Revert them, then resume."
        )
    return PhaseResult(
        Outcome.NEEDS_APPROVAL, f"Protected evaluation/data files changed ({', '.join(changed)}); approval required."
    )


def register_config(ctx: Context, name: str, params: dict[str, Any], purpose: str, protocol: str, hypothesis: str,
                    proposed_by: str, parents: dict[int, str] | None = None) -> list[ExperimentSpec]:  # fmt: skip
    """Create one immutable experiment record per seed for a configuration (idempotent)."""
    reg = ExperimentRegistry(ctx.store)
    plan = ResearchPlan.model_validate(ctx.store.get_record("plan", "current"))
    profile = ctx.store.get_record("dataset_profile", "current")
    adapter = ctx.adapter()
    training_keys = set(getattr(adapter, "training_param_names", ()))
    est = adapter.estimate_resources(params)
    existing = {(s.config_hash, s.seed, s.evaluation_protocol) for s in reg.specs()}
    out = []
    for seed in plan.seeds:
        spec = ExperimentSpec(
            project_id=ctx.ws.name, experiment_id=reg.next_id(), hypothesis=hypothesis, parent_experiment=(parents or {}).get(seed),
            git_commit=ctx.ws.head(), code_fingerprint=code_fingerprint(ctx.ws.dir), dataset_version=profile["version"],
            dataset_fingerprint=profile["fingerprint"], config_name=name,
            model_cfg={k: v for k, v in params.items() if k not in training_keys}, training_cfg={k: v for k, v in params.items() if k in training_keys},
            seed=seed, split=plan.split, evaluation_protocol=protocol, purpose=purpose, proposed_by=proposed_by,
            resource_limits=ResourceLimits(timeout_s=ctx.cfg.execution.timeout_s, memory_mb=ctx.cfg.execution.memory_mb, gpu=est.gpu_hours > 0),
        )  # fmt: skip
        if (spec.config_hash, seed, protocol) in existing:
            continue
        reg.register(spec)
        out.append(spec)
    return out


class BaselineImplementation(PhaseHandler):
    phase = Phase.BASELINE_IMPLEMENTATION
    inputs = "Approved plan; project code in src/"
    completion = "Adapter contract holds, project tests pass, protected files pinned, code committed to agent/work, baseline runs registered"
    approval = "required if protected files (evaluation code, data, project.yaml) changed since they were pinned"
    failure_states = "FAILED if project tests fail (output saved); BLOCKED without an adapter"

    def run(self, ctx: Context) -> PhaseResult:
        if not ctx.has_adapter():
            return PhaseResult(Outcome.BLOCKED, f"No project adapter at {ctx.cfg.adapter}.")
        adapter = ctx.adapter()
        space = adapter.search_space()
        if not space or any(not isinstance(v, list) or not v for v in space.values()):
            return PhaseResult(Outcome.FAILED, "adapter.search_space() must map every parameter to a non-empty list")
        tests_dir = next((d for d in (ctx.ws.path("src", "tests"), ctx.ws.path("tests")) if d.is_dir()), None)
        log_dir = ctx.ws.path("artifacts", "coding")
        log_dir.mkdir(parents=True, exist_ok=True)
        if tests_dir:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tests_dir)], cwd=ctx.ws.dir,
                               capture_output=True, text=True, timeout=600, env=scrubbed_env(log_dir))  # fmt: skip
            (log_dir / "baseline_tests.log").write_text(r.stdout + r.stderr)
            ctx.store.log_event(
                "tool_call" if r.returncode == 0 else "tool_failure", tool="project_tests", ok=r.returncode == 0
            )
            if r.returncode != 0:
                return PhaseResult(
                    Outcome.FAILED,
                    "Project tests failed; see artifacts/coding/baseline_tests.log. " + (r.stdout + r.stderr)[-400:],
                )
            tests_msg = "project tests passed"
        else:
            tests_msg = "no project tests found (none were run)"
        if blocked := check_protected(ctx, self.phase):
            return blocked
        commit = ctx.ws.commit("Baseline implementation verified by research-agent")
        plan = ResearchPlan.model_validate(ctx.store.get_record("plan", "current"))
        registered = []
        for b in plan.baselines:
            registered += register_config(
                ctx, b.name, b.params, "baseline", "model_selection", f"Baseline reference: {b.name}", "plan"
            )
        return PhaseResult(
            Outcome.DONE,
            f"Baseline ready ({tests_msg}); {len(registered)} baseline run(s) registered at commit {commit[:8]}.",
            {"registered": [s.experiment_id for s in registered], "commit": commit},
        )

    def validate(self, ctx: Context, result: PhaseResult) -> list[str]:
        return [] if ExperimentRegistry(ctx.store).specs() else ["no baseline experiments were registered"]
