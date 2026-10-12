"""M7 / section 19: end-to-end acceptance on the digits demo (real CPU training, no network, no LLM)."""

import csv
import json

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.execution.runner import ExperimentRegistry
from research_agent.models import Epistemic
from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.workflow.states import Phase, Status
from research_agent.workspace import ARTIFACTS, Workspace

from .conftest import EXAMPLES, approve_all, make_project

cli = CliRunner()
DIGITS = EXAMPLES / "digits_demo"


def digits_project(root, name="digits", executor="inprocess", max_experiments=9):
    ws = make_project(root, name, template=DIGITS, ingest=False)
    cfg = ws.config
    cfg.execution.executor = executor
    cfg.budget.max_experiments = max_experiments
    cfg.save(ws.dir / "project.yaml")
    return ws


def invoke(root, *args):
    r = cli.invoke(app, ["--root", str(root), *args])
    assert r.exit_code == 0, r.output
    return r.output


def pending_id(root, name):
    ctx = Context(Workspace(root, name))
    pending = ctx.approvals.pending()
    assert len(pending) == 1, pending
    return pending[0]["id"]


def test_acceptance_walkthrough_via_cli(root):
    # 1. create a research project
    ws = digits_project(root)
    # 2-3. ingest a proposal -> research specification
    out = invoke(root, "ingest", "digits", str(DIGITS / "proposal.md"))
    assert "LITERATURE_REVIEW / ACTIVE" in out
    spec = yaml.safe_load(ws.artifact("research_spec").read_text())
    assert (
        "self-training" in spec["research_question"] and len(spec["hypotheses"]) == 3 and spec["unresolved_questions"]
    )

    # 4-6. inspect dataset metadata, detect the incomplete label schema, propose legitimate strategies
    out = invoke(root, "data-audit", "digits")
    assert "WAITING_FOR_APPROVAL" in out and "unlabelled" in out
    cands = json.loads(ws.artifact("dataset_candidates").read_text())
    local = cands["candidates"][0]
    assert local["accessible"] and local["num_examples"] == 1797 and "num_examples" in local["verified_fields"]
    assert (
        "license" not in local["verified_fields"]
        and "declared by the adapter author, not verified" in local["evidence"][1]["excerpt"]
    )
    assert 0.25 < cands["inspected_profile"]["label_coverage"] < 0.35
    feas = ws.artifact("data_feasibility").read_text()
    assert "`FEASIBLE_WITH_MODIFICATIONS`" in feas and "rows are unlabelled" in feas
    assert "C. Pseudo-labeling (recommended #1)" in feas and "A. Self-supervised learning (recommended #2)" in feas
    assert "never treated as ground truth" in feas and "pseudo_label_contamination | ok" in feas
    assert "No literature retrieval source is configured" in ws.artifact("literature_review").read_text()

    # 8. approval is required; nothing proceeds without it
    assert "WAITING_FOR_APPROVAL" in invoke(root, "run", "digits")
    assert not ws.artifact("research_plan").exists()
    invoke(root, "approve", "digits", pending_id(root, "digits"), "--note", "accept partial labels")

    # 7. methodology plan, gated by a second approval bound to the plan hash
    out = invoke(root, "plan", "digits")
    assert "RESEARCH_DESIGN / WAITING_FOR_APPROVAL" in out
    plan = ws.artifact("research_plan").read_text()
    for section in (
        "## Hypotheses",
        "## Baselines",
        "## Ablation plan",
        "## Statistical validation",
        "## Risk register",
        "**confirmatory**",
        "majority_class",
    ):
        assert section in plan
    assert ExperimentRegistry(ws.store).specs() == []  # no experiment exists before plan approval
    invoke(root, "approve", "digits", pending_id(root, "digits"))

    # 9-12. run real CPU experiments, capture metrics, store them, compare configurations
    out = invoke(root, "run", "digits", "--max-experiments", "9")
    assert "FINAL_REPORT / COMPLETED" in out, out
    ctx = Context(ws)
    reg = ExperimentRegistry(ctx.store)
    specs = reg.specs()
    assert all(reg.status(s.experiment_id) == "completed" for s in specs)
    explore = [s for s in specs if s.evaluation_protocol == "model_selection"]
    assert len(explore) == 9 and len({s.config_hash for s in explore}) == 3  # 2 baselines + 1 agent-chosen candidate
    cand = next(s for s in explore if s.purpose == "candidate")
    assert (
        cand.model_cfg["self_training"] is True and cand.parent_experiment
    )  # the factor the question is about was tried first
    analysis = ctx.store.get_record("analysis", "current")
    by_name = {c["name"]: c for c in analysis["configs"]}
    assert (
        by_name["majority_class"]["mean"] < 0.2 < 0.85 < by_name["logreg_supervised"]["mean"] <= 1.0
    )  # authentic, plausible numbers
    assert by_name["logreg_supervised"]["std"] > 0  # seeds produce real variance
    assert analysis["validation_comparisons"] and analysis["confirmatory"]["complete"]

    # metrics are authentic: recompute one from saved predictions + original labels
    from sklearn.datasets import load_digits

    truth = load_digits().target
    res = reg.result(cand.experiment_id)
    preds = np.load(ws.path("experiments", "runs", cand.experiment_id, "attempt-1", "predictions.npz"))
    idx = np.array([int(i) for i in preds["val_ids"]])
    assert np.mean(truth[idx] == preds["val_pred"]) == pytest.approx(res.metrics["val"]["accuracy"])
    assert ctx.tracker.metrics_for(cand.experiment_id)["metrics"]["val_accuracy"] == res.metrics["val"]["accuracy"]

    # 13. research report and every listed artifact
    for key in ARTIFACTS:
        assert ws.artifact(key).exists() and ws.artifact(key).stat().st_size > 0, key
    report = ws.artifact("final_report").read_text()
    assert "FINAL_REPORT` / `COMPLETED" in report and "partial report" not in report
    assert "Held-out test (confirmatory)" in report and "exp-0001" in report and "majority_class" in report
    assert "Supported on the test split" in report and "logreg_supervised" in report
    assert "not adjudicated automatically" in report and "makes no novelty claim" in report
    rows = list(csv.DictReader(ws.artifact("experiment_history").open()))
    assert len(rows) == len(specs) and all(
        r["git_commit"] and r["dataset_fingerprint"] and r["mlflow_run_id"] for r in rows
    )
    log = ws.artifact("research_log").read_text()
    assert "CONTINUE with" in log and "STOP exploring: maximum experiments reached" in log and "by user" in log

    # memory keeps measured facts and speculation apart
    verified = ctx.memory.items("experiment", Epistemic.VERIFIED)
    assert verified and all(v.evidence for v in verified)
    assert all(i.status == Epistemic.HYPOTHESIS for i in ctx.memory.items("experiment") if "Changing" in i.content)

    # inspection commands
    assert "reproducibility_rate" in invoke(root, "costs", "digits") and "1.0" in invoke(root, "costs", "digits")
    assert "[x] reports/final_report.md" in invoke(root, "status", "digits")
    assert "exp-0001 completed" in invoke(root, "experiments", "digits")
    assert "[verified_observation]" in invoke(root, "memory", "digits", "--category", "experiment")
    assert len(ctx.approvals.all("approved")) == 2 and all(a["decided_by"] == "user" for a in ctx.approvals.all())


def test_resume_after_simulated_crash_does_not_repeat_finished_work(root):
    """Acceptance 14: kill the process mid-experiment-loop, then resume from the last valid checkpoint."""
    ws = digits_project(root, "crashy", max_experiments=6)
    invoke(root, "ingest", "crashy", str(DIGITS / "proposal.md"))
    ctx = Context(ws)
    for _ in range(3):
        Orchestrator(ctx).run(until=Phase.BASELINE_IMPLEMENTATION)
        approve_all(ctx)
    assert ctx.workflow.state.phase == Phase.EXPERIMENT_EXECUTION

    done = []

    def crash_after_three(spec, result):
        done.append(spec.experiment_id)
        if len(done) == 3:
            ExperimentRegistry(ctx.store).begin("exp-0004")  # the 4th run had started when the process died
            raise KeyboardInterrupt("simulated power loss")

    crashing = Context(ws, hooks={"after_experiment": crash_after_three})
    with pytest.raises(KeyboardInterrupt):
        Orchestrator(crashing).run()
    state = Context(ws).workflow.state
    assert (state.phase, state.status) == (Phase.EXPERIMENT_EXECUTION, Status.ACTIVE)  # the durable checkpoint
    before = {e: ExperimentRegistry(ws.store).result(e).metrics for e in done}

    out = invoke(root, "resume", "crashy")  # a fresh process
    assert "COMPLETED" in out
    reg = ExperimentRegistry(ws.store)
    for e in done:
        assert (
            len(reg.attempts(e)) == 1 and reg.result(e).metrics == before[e]
        )  # finished runs were not repeated or altered
    assert [a["status"] for a in reg.attempts("exp-0004")] == ["interrupted", "completed"]
    assert any(e.get("reason") == "interrupted runs detected" for e in ws.store.events("recovery_attempt"))
    assert ws.artifact("final_report").exists()
    assert "COMPLETED" in invoke(root, "resume", "crashy")  # resuming a finished project is a harmless no-op


def test_pause_and_resume(root):
    ws = digits_project(root, "pausable", max_experiments=6)
    invoke(root, "ingest", "pausable", str(DIGITS / "proposal.md"))

    def pause_after_first(spec, result):
        if spec.experiment_id == "exp-0001":
            Context(ws).workflow.request_pause()  # what `research-agent pause` does from another terminal

    ctx = Context(ws, hooks={"after_experiment": pause_after_first})
    for _ in range(4):
        Orchestrator(ctx).run()
        approve_all(ctx)
    assert ctx.workflow.state.status == Status.PAUSED and ctx.workflow.state.phase == Phase.EXPERIMENT_EXECUTION
    reg = ExperimentRegistry(ws.store)
    assert reg.status("exp-0001") == "completed" and reg.status("exp-0002") == "planned"
    assert "PAUSED" in invoke(root, "run", "pausable")  # `run` does not silently un-pause
    assert reg.status("exp-0002") == "planned"
    assert "COMPLETED" in invoke(root, "resume", "pausable")


def test_report_on_blocked_project_explains_what_is_missing(root):
    make_project(root, "blocked", settings={"labeled_fraction": 0.0})
    assert "BLOCKED" in invoke(root, "run", "blocked")
    out = invoke(root, "report", "blocked")
    assert "BLOCKED" in out
    report = (root / "projects/blocked/reports/final_report.md").read_text()
    assert "This is a partial report" in report and "NEEDS_ANNOTATION" in report
    assert "No experiments have been analysed. No results are reported." in report
    assert "_Skipped: no research plan exists" in report and "No conclusion is drawn" in report
    assert (
        "`methodology/research_plan.md`: NOT PRODUCED" in report
        and "`experiments/experiment_history.csv`: NOT PRODUCED" in report
    )
    assert not (
        root / "projects/blocked/experiments/experiment_history.csv"
    ).exists()  # nothing fabricated to fill the list


def test_claims_blocked_when_split_leaks(root):
    ws = make_project(root, "leaky", settings={"groups": True, "split": "random"})
    ctx = Context(ws)
    for _ in range(5):
        Orchestrator(ctx).run()
        if not approve_all(ctx):
            break
    assert ctx.workflow.state.status == Status.COMPLETED
    assert not any(
        s.evaluation_protocol == "confirmatory" for s in ExperimentRegistry(ctx.store).specs()
    )  # test split never evaluated
    report = ws.artifact("final_report").read_text()
    assert (
        "Performance claims are blocked" in report
        and "No conclusion is drawn" in report
        and "Supported on the test split" not in report
    )
    assert "Performance claims are blocked" in ws.artifact("research_plan").read_text()


def test_selection_benchmark_under_equal_budgets(root):
    ws = make_project(root, "bench")
    ctx = Context(ws)
    Orchestrator(ctx).run(until=Phase.RESEARCH_DESIGN)
    approve_all(ctx)
    Orchestrator(ctx).run(until=Phase.RESEARCH_DESIGN)
    out = invoke(root, "benchmark", "bench", "--budget", "3", "--repeats", "2")
    assert "random_search" in out and "agent:heuristic" in out and "fixed_grid_order" in out and "optuna_tpe" in out
    assert "No claim of agent superiority is made" in out and "No LLM configured" in out
    assert ExperimentRegistry(ws.store).specs() == []  # benchmark runs never enter the project's research record


def test_demo_command_with_real_subprocess_executor(root):
    """The shipped demo exactly as a user runs it: local sandboxed subprocess per experiment."""
    out = invoke(root, "demo", "--name", "shipped_demo", "--auto-approve", "--max-experiments", "6")
    assert "FINAL_REPORT / COMPLETED" in out, out
    ctx = Context(Workspace(root, "shipped_demo"))
    assert ctx.executor.name == "local"
    approvals = ctx.approvals.all()
    assert len(approvals) == 2 and all(
        a["decided_by"] == "demo-auto-approve" for a in approvals
    )  # auto-approval is on the record
    reg = ExperimentRegistry(ctx.store)
    r = reg.result("exp-0004")
    assert r.info["executor"] == "local" and r.max_rss_mb > 10 and r.metrics["val"]["accuracy"] > 0.8
    assert (ctx.ws.dir / "experiments/runs/exp-0004/attempt-1/stdout.log").exists()
