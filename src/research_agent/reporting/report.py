"""Report rendering. Every number is read from the store / MLflow-verified analysis record.
If something does not exist, the report says so and says why - nothing is filled in."""

from __future__ import annotations

import json
from typing import Any

from ..budget import Budget
from ..execution.runner import ExperimentRegistry
from ..models import Interpretation
from ..workflow.states import PHASE_ORDER
from ..workspace import ARTIFACTS

CLAIMS_BLOCKED = "> **Performance claims are blocked** (see data feasibility). Numbers below are exploratory and must not be reported as results."


def _fmt(v: float | None, std: float | None = None) -> str:
    if v is None:
        return "n/a"
    return f"{v:.4f}" + (f" ± {std:.4f}" if std is not None else "")


def _config_table(configs: list[dict[str, Any]], split: str, best: str | None = None) -> list[str]:
    L = [
        f"| Configuration | Purpose | Params | Seeds done | {split} mean ± std | Experiments |",
        "|---|---|---|---|---|---|",
    ]
    for c in configs:
        star = " **(selected)**" if best and c["config_hash"] == best else ""
        L.append(
            f"| `{c['name']}`{star} | {c['purpose']} | `{c['params']}` | {c['n']}/{c['planned_seeds']} | {_fmt(c['mean'], c['std'])} | {', '.join(c['experiment_ids'])} |"
        )
    return L


def _cmp_table(cmps: list[dict[str, Any]]) -> list[str]:
    if not cmps:
        return ["No comparison available (fewer than two completed configurations)."]
    L = ["| A | B (reference) | Paired seeds | Mean diff (A−B) | 95% CI | Verdict |", "|---|---|---|---|---|---|"]
    for c in cmps:
        L.append(
            f"| `{c['a']}` | `{c['b']}` | {c['n_paired_seeds']} | {c['mean_diff']} | {c['ci95']} | {c['verdict']} |"
        )
    return L


def render_results_summary(ctx, analysis: dict[str, Any], interp: Interpretation) -> str:
    metric = analysis["metric"]
    L = ["# Results Summary", "", f"Primary metric: `{metric}` ({'higher' if analysis['higher_is_better'] else 'lower'} is better). "
         "All numbers were read back from MLflow and cross-checked against the immutable run records.", ""]  # fmt: skip
    if not analysis["claims_allowed"]:
        L += [CLAIMS_BLOCKED, ""]
    L += [
        "## Validation results (model selection)",
        "",
        *_config_table(analysis["configs"], "validation", analysis["best"]),
        "",
    ]
    L += [
        "## Validation comparisons against the best baseline",
        "",
        *_cmp_table(analysis["validation_comparisons"]),
        "",
    ]
    L += ["_Validation numbers were used for selection, so they are optimistically biased and are not claims._", ""]
    conf = analysis.get("confirmatory")
    L += ["## Confirmatory results (held-out test)", ""]
    if conf:
        L += [
            *_config_table(conf["configs"], "test"),
            "",
            "### Test comparisons against the simple baseline",
            "",
            *_cmp_table(conf["comparisons"]),
            "",
        ]
    else:
        L += ["Not run yet. The test split is evaluated once, after exploration stops.", ""]
    L += ["## Failed or incomplete runs", ""]
    L += [
        f"- `{f['experiment_id']}` ({f['config']}, seed {f['seed']}): {f['status']} - {f['error'][:200]}"
        for f in analysis["failed"]
    ] or ["- none"]
    L += [
        "",
        "## Interpretation (hypotheses, not findings)",
        "",
        f"_Source: {ctx.reasoner.mode}. Correlation between a configuration change and a metric change does not establish why it happened._",
        "",
    ]
    L += [f"- Possible explanation: {x}" for x in interp.likely_explanations]
    L += [f"- Missing control/ablation: {x}" for x in interp.missing_controls]
    L += [f"- Caveat: {x}" for x in interp.caveats]
    L += [
        "- Caveat: confidence intervals reflect seed-to-seed variance on one fixed data split, not sampling variance of the dataset.",
        "",
    ]
    return "\n".join(L)


def system_metrics(ctx) -> dict[str, Any]:
    """Agent-system benchmark metrics, all derived from the event log and run records."""
    store = ctx.store
    usage = Budget(store, ctx.cfg.budget).usage()
    reg = ExperimentRegistry(store)
    specs = reg.specs()
    calls, fails = store.events("tool_call"), store.events("tool_failure")
    total_calls = len(calls) + len(fails)
    statuses = [reg.status(s.experiment_id) for s in specs]
    recovered = sum(
        1 for s in specs if reg.status(s.experiment_id) == "completed" and len(reg.attempts(s.experiment_id)) > 1
    )
    had_failure = sum(
        1
        for s in specs
        if any(a["status"] in ("failed", "timeout", "interrupted", "cancelled") for a in reg.attempts(s.experiment_id))
    )
    phases_done = sum(ctx.workflow.phase_validated(p) for p in PHASE_ORDER)
    # reproducibility: for each config/seed run under both protocols, do validation metrics agree exactly?
    by_key: dict[tuple, list[float]] = {}
    metric = (store.get_record("plan", "current") or {}).get("primary_metric")
    for s in specs:
        r = reg.result(s.experiment_id)
        if r and metric and "val" in r.metrics:
            by_key.setdefault((s.config_hash, s.seed), []).append(r.metrics["val"][metric])
    repeated = [v for v in by_key.values() if len(v) > 1]
    completed = statuses.count("completed")
    return {
        "experiments_registered": len(specs), "experiments_completed": completed,
        "task_completion_rate": round(completed / len(specs), 3) if specs else None,
        "tool_calls": total_calls, "tool_call_success_rate": round(len(calls) / total_calls, 3) if total_calls else None,
        "failed_experiment_recovery_rate": round(recovered / had_failure, 3) if had_failure else None,
        "workflow_phases_completed": f"{phases_done}/{len(PHASE_ORDER)}", "workflow_status": ctx.workflow.state.status.value,
        "human_interventions": len(store.events("human_intervention")), "recovery_attempts": len(store.events("recovery_attempt")),
        "llm_calls": usage.llm_calls, "llm_tokens": usage.llm_tokens, "llm_cost_usd": usage.llm_cost_usd,
        "compute_seconds": round(usage.compute_seconds, 2), "gpu_hours": round(usage.gpu_hours, 4),
        "cost_usd_per_successful_experiment": round(usage.llm_cost_usd / completed, 4) if completed and usage.llm_cost_usd is not None else None,
        "compute_seconds_per_successful_experiment": round(usage.compute_seconds / completed, 2) if completed else None,
        "reproducibility_rate": round(sum(max(v) - min(v) < 1e-12 for v in repeated) / len(repeated), 3) if repeated else None,
        "reproducibility_pairs": len(repeated),
    }  # fmt: skip


def render_research_log(ctx) -> str:
    L = [
        "# Research Log",
        "",
        "Chronological record generated from the project database (transitions, phase runs, approvals, loop decisions).",
        "",
        "## Phase runs",
        "",
    ]
    for r in ctx.store.query("SELECT * FROM phase_runs ORDER BY id"):
        L.append(f"- {r['finished_at']} `{r['phase']}` attempt {r['attempt']}: **{r['outcome']}** - {r['message']}")
        L += [f"  - validation problem: {p}" for p in json.loads(r["problems"])]
    L += ["", "## Approvals", ""]
    L += [
        f"- `{a['id']}` [{a['kind']}] {a['summary']} -> **{a['status']}**"
        + (f" by {a['decided_by']} at {a['decided_at']}" if a["decided_at"] else "")
        + (f" ({a['note']})" if a["note"] else "")
        for a in ctx.approvals.all()
    ] or ["- none requested"]
    loop = ctx.store.get_record("loop", "state") or {}
    L += ["", "## Research-loop decisions", ""]
    for d in loop.get("decisions", []):
        if d["action"] == "continue":
            L.append(
                f"- CONTINUE with `{d['config']}` {d['params']} (proposed by {d['proposed_by']}; est. {d['estimated_seconds']:.0f}s). Hypothesis: {d['hypothesis']} Rationale: {d['rationale']} -> {', '.join(d['experiments'])}"
            )
        else:
            L.append("- STOP exploring: " + "; ".join(d["reasons"]))
    if not loop.get("decisions"):
        L.append("- none yet")
    L += ["", "## State transitions", ""]
    L += [
        f"- {e['ts']} {e['from_phase']}/{e['from_status']} -> {e['to_phase']}/{e['to_status']} {('- ' + e['detail']) if e['detail'] else ''}"
        for e in ctx.store.events("transition")
    ]
    L += ["", "## Tool failures and recovery", ""]
    L += [f"- {e['ts']} FAILURE {e.get('tool')}: {e.get('error', '')}" for e in ctx.store.events("tool_failure")] + [
        f"- {e['ts']} RECOVERY {e.get('tool', '')}: {e.get('reason', '')}" for e in ctx.store.events("recovery_attempt")
    ] or ["- none"]
    return "\n".join(L) + "\n"


def render_final_report(ctx) -> str:
    spec = ctx.spec()
    state = ctx.workflow.state
    analysis = ctx.store.get_record("analysis", "current")
    feas = ctx.store.get_record("feasibility", "current")
    plan = ctx.store.get_record("plan", "current")
    loop = ctx.store.get_record("loop", "state") or {}
    L = [f"# Research Report: {spec.title if spec and spec.title else ctx.ws.name}", "",
         f"Project `{ctx.ws.name}` - workflow state `{state.phase.value}` / `{state.status.value}` - reasoning mode: {ctx.reasoner.mode}", ""]  # fmt: skip
    if state.status.value not in ("COMPLETED", "ACTIVE") or state.phase.value != "FINAL_REPORT":
        L += [
            f"> **This is a partial report.** The workflow has not finished: {state.detail or state.status.value}",
            "",
        ]

    L += ["## 1. Research question", ""]
    if spec:
        L += [
            spec.research_question or "_not identified_",
            "",
            "**Hypotheses as proposed (status: untested unless stated below):**",
            *([f"- {h}" for h in spec.hypotheses] or ["- none stated"]),
            "",
        ]
        if spec.unresolved_questions:
            L += ["**Unresolved questions:**", *[f"- {q}" for q in spec.unresolved_questions], ""]
    else:
        L += ["_Skipped: no proposal has been ingested._", ""]

    L += ["## 2. Literature", ""]
    n_papers = len(ctx.store.list_records("paper"))
    if ctx.workflow.phase_validated(PHASE_ORDER[1]):
        L += [
            f"{n_papers} paper(s) retrieved. "
            + (
                "See `literature/literature_review.md` and `literature_matrix.csv` (keys there are the citation identifiers)."
                if n_papers
                else "No retrieval source was configured, so this report cites no literature and makes no novelty claim."
            ),
            "",
        ]
    else:
        L += ["_Skipped: the literature phase has not completed._", ""]

    L += ["## 3. Data", ""]
    if feas:
        L += [
            f"Decision: **{feas['decision']}** on dataset `{feas['dataset'] or 'none'}` (fingerprint `{feas['dataset_fingerprint'] or 'n/a'}`). Performance claims: {'permitted on the gold test split' if feas['performance_claims_allowed'] else '**blocked**'}.",
            "",
            *[f"- {r}" for r in feas["reasoning"]],
            "",
        ]
        flagged = [f for f in feas["leakage"] if f["severity"] in ("critical", "warning")]
        L += [
            "Leakage findings: "
            + (
                "; ".join(f"{f['check']} ({f['severity']})" for f in flagged)
                if flagged
                else "none at warning level or above."
            ),
            "",
        ]
    else:
        L += ["_Skipped: data feasibility has not been assessed._", ""]

    L += ["## 4. Method", ""]
    if plan:
        L += [
            plan["methodology"],
            "",
            f"- Baselines: {', '.join(b['name'] for b in plan['baselines'])}",
            f"- Seeds: {plan['seeds']}; split: {plan['split']}",
            f"- {plan['statistical_plan']}",
            f"- Plan hash `{plan['plan_hash']}` (approved: {'yes' if any(a['key'] == 'plan:' + plan['plan_hash'] and a['status'] == 'approved' for a in ctx.approvals.all()) else 'no'})",
            "",
        ]
    else:
        L += ["_Skipped: no research plan exists (blocked or not reached)._", ""]

    L += ["## 5. Results", ""]
    if analysis:
        if not analysis["claims_allowed"]:
            L += [CLAIMS_BLOCKED, ""]
        L += [
            "### Validation (used for selection - not a claim)",
            "",
            *_config_table(analysis["configs"], "validation", analysis["best"]),
            "",
        ]
        conf = analysis.get("confirmatory")
        L += ["### Held-out test (confirmatory)", ""]
        if conf and conf["complete"]:
            L += [*_config_table(conf["configs"], "test"), "", *_cmp_table(conf["comparisons"]), ""]
        elif conf:
            L += [
                "Confirmatory runs are incomplete; no test claim is made.",
                "",
                *_config_table(conf["configs"], "test"),
                "",
            ]
        else:
            L += [loop.get("confirmatory_skipped") or "_Not run: exploration has not finished._", ""]
        if analysis["failed"]:
            L += [
                "### Failed runs",
                *[
                    f"- `{f['experiment_id']}` {f['config']} seed {f['seed']}: {f['status']} - {f['error'][:160]}"
                    for f in analysis["failed"]
                ],
                "",
            ]
    else:
        L += ["_No experiments have been analysed. No results are reported._", ""]

    L += ["## 6. Conclusions", ""]
    conf = (analysis or {}).get("confirmatory")
    if conf and conf["complete"] and analysis["claims_allowed"]:
        for c in conf["comparisons"]:
            if c["supported"]:
                L.append(
                    f"- **Supported on the test split:** `{c['a']}` is {'better' if c['a_better'] else 'worse'} than `{c['b']}` on {analysis['metric']} (mean paired difference {c['mean_diff']}, 95% CI {c['ci95']}, {c['n_paired_seeds']} seeds)."
                )
            else:
                L.append(
                    f"- **Not established:** `{c['a']}` vs `{c['b']}` on the test split - {c['verdict']} (mean paired difference {c['mean_diff']})."
                )
        if not conf["comparisons"]:
            L.append("- Only one configuration was confirmed; there is no comparison to draw a conclusion from.")
        L.append(
            "- Scope: one dataset, one fixed split, seed variance only. These statements do not establish generality or causes."
        )
        L.append(
            "- The proposal's hypotheses (section 1) are not adjudicated automatically. Only the comparisons listed here were tested; a hypothesis whose configurations do not appear above remains untested."
        )
    else:
        L.append("- No conclusion is drawn: confirmatory evaluation is missing, incomplete, or claims are blocked.")
    L += ["", "**Why exploration stopped:** " + ("; ".join(loop.get("stop_reasons", [])) or "not stopped yet"), ""]

    L += ["## 7. Hypotheses and open items from memory", ""]
    from ..models import Epistemic

    hyps = ctx.memory.items(status=Epistemic.HYPOTHESIS)
    L += [f"- (hypothesis, unverified) {h.content}" for h in hyps[:25]] or ["- none"]
    L += ["", "## 8. Reproducibility and cost", ""]
    m = system_metrics(ctx)
    L += [f"- {k}: {v if v is not None else 'n/a'}" for k, v in m.items()]
    L += [
        "- Each experiment record stores git commit, code fingerprint, dataset fingerprint, split, seed and config: see `experiments/experiment_history.csv`.",
        "",
    ]
    L += ["## 9. Artifacts", ""]
    for key, rel in ARTIFACTS.items():
        exists = (ctx.ws.dir / rel).exists() or key == "final_report"
        L.append(
            f"- `{rel}`: {'present' if exists else 'NOT PRODUCED - the phase that writes it was blocked, skipped or not reached'}"
        )
    return "\n".join(L) + "\n"
