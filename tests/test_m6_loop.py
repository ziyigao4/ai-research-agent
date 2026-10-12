"""M6: bounded research loop, proposal gating, statistics, persistent memory, coding agent."""

import json
import subprocess

import pytest

from research_agent.analysis.compare import progress_stalled
from research_agent.analysis.stats import paired_comparison
from research_agent.coding.agent import PathPolicy, run_coding_task
from research_agent.config import CodePolicy
from research_agent.execution.runner import ExperimentRegistry
from research_agent.llm.base import LLMResponse, ScriptedLLM, ToolCall
from research_agent.memory.store import MemoryStore
from research_agent.models import Epistemic, Evidence, ExperimentProposal, stable_hash
from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.phases.experiments import validate_proposal
from research_agent.reasoner import HeuristicReasoner
from research_agent.workflow.states import Phase, Status
from research_agent.workspace import git

from .conftest import make_project, run_to_end

SPACE = {"model": ["centroid"], "shrink": [0.0, 0.5, 0.9], "noise": [0.5, 2.0]}


def ident(p):
    return p


# ---- deterministic gate on proposals ----------------------------------------------------------


def test_proposal_gate_rejects_out_of_space_and_duplicates():
    ok = {"model": "centroid", "shrink": 0.5, "noise": 0.5}
    assert validate_proposal(ExperimentProposal(params=ok), SPACE, ident, set()) == (ok, "")
    assert (
        "outside the declared search space"
        in validate_proposal(ExperimentProposal(params={**ok, "shrink": 0.42}), SPACE, ident, set())[1]
    )
    assert (
        "outside the declared search space"
        in validate_proposal(ExperimentProposal(params={**ok, "epochs": 9000}), SPACE, ident, set())[1]
    )
    assert (
        "missing parameters"
        in validate_proposal(ExperimentProposal(params={"model": "centroid"}), SPACE, ident, set())[1]
    )
    assert "already tried" in validate_proposal(ExperimentProposal(params=ok), SPACE, ident, {stable_hash(ok)})[1]
    assert validate_proposal(None, SPACE, ident, set())[0] is None


def test_heuristic_proposer_explores_then_exhausts():
    hist = [
        {
            "name": "b",
            "params": {"model": "centroid", "shrink": 0.0, "noise": 0.5},
            "mean": 0.8,
            "metric": "accuracy",
            "higher_is_better": True,
        }
    ]
    tried = {stable_hash(hist[0]["params"])}
    seen = []
    while (p := HeuristicReasoner().propose_experiment(hist, SPACE, tried, ident)) is not None:
        assert stable_hash(p.params) not in tried and validate_proposal(p, SPACE, ident, tried)[0] is not None
        tried.add(stable_hash(p.params))
        hist.append(
            {"name": f"c{len(seen)}", "params": p.params, "mean": 0.5, "metric": "accuracy", "higher_is_better": True}
        )
        seen.append(p.params)
    assert len(seen) == 5  # 3 x 2 grid minus the baseline, then None: the loop cannot run forever


# ---- statistics ---------------------------------------------------------------------------------


def test_single_run_improvement_is_not_a_finding():
    r = paired_comparison({0: 0.91}, {0: 0.90})
    assert not r["supported"] and "single seed" in r["verdict"]
    r2 = paired_comparison({0: 0.91, 1: 0.92}, {0: 0.90, 1: 0.90})
    assert not r2["supported"] and "only 2 paired seeds" in r2["verdict"]


def test_paired_interval_verdicts():
    noisy = paired_comparison({0: 0.91, 1: 0.88, 2: 0.93}, {0: 0.90, 1: 0.90, 2: 0.90})
    assert not noisy["supported"] and "includes 0" in noisy["verdict"]
    clear = paired_comparison({0: 0.95, 1: 0.96, 2: 0.955}, {0: 0.90, 1: 0.90, 2: 0.90})
    assert clear["supported"] and clear["a_better"] and clear["ci95"][0] > 0
    worse = paired_comparison({0: 0.80, 1: 0.81, 2: 0.805}, {0: 0.90, 1: 0.90, 2: 0.90})
    assert worse["supported"] and worse["a_better"] is False
    lower_better = paired_comparison({0: 0.1, 1: 0.11, 2: 0.105}, {0: 0.2, 1: 0.2, 2: 0.2}, higher_is_better=False)
    assert lower_better["supported"] and lower_better["a_better"]
    assert paired_comparison({0: 1.0}, {1: 1.0})["verdict"] == "no shared seeds"
    # hand-checked: diffs [.05,.06,.055] -> mean .055, sd .005, t(2)=4.303 -> half-width .012421
    assert clear["mean_diff"] == pytest.approx(0.055) and clear["ci95"] == pytest.approx([0.042579, 0.067421], abs=1e-5)


def test_progress_stall_detection():
    def c(mean, purpose="candidate"):
        return {"mean": mean, "purpose": purpose, "higher_is_better": True}

    assert not progress_stalled([c(0.5, "baseline"), c(0.6), c(0.7)], patience=2, min_delta=0.01)
    assert progress_stalled([c(0.5, "baseline"), c(0.7), c(0.70), c(0.69)], patience=2, min_delta=0.01)
    assert not progress_stalled(
        [c(0.5, "baseline"), c(0.4, "baseline")], patience=1, min_delta=0.01
    )  # baselines never count as stalls


# ---- memory -------------------------------------------------------------------------------------


def test_memory_enforces_epistemic_status(synth):
    mem = MemoryStore(synth.store)
    with pytest.raises(ValueError, match="requires evidence"):
        mem.add("experiment", Epistemic.VERIFIED, "Method A is better")
    h = mem.add("experiment", Epistemic.HYPOTHESIS, "Method A is better because of regularisation")
    assert mem.get(h).status == Epistemic.HYPOTHESIS
    with pytest.raises(Exception, match="append-only"):
        synth.store.execute("UPDATE memory SET status='verified_observation' WHERE id=?", (h,))
    v = mem.promote(h, [Evidence(kind="experiment", ref="exp-0007")])
    assert mem.get(v).status == Epistemic.VERIFIED and mem.get(v).supersedes == h
    assert [i.id for i in mem.items("experiment")] == [v]  # superseded item hidden from the current view, but kept
    assert len(mem.items("experiment", current_only=False)) == 2
    r = mem.reject(mem.add("experiment", Epistemic.HYPOTHESIS, "B helps"), "CI includes 0")
    assert mem.get(r).status == Epistemic.REJECTED
    with pytest.raises(ValueError):
        mem.add("gossip", Epistemic.HYPOTHESIS, "x")


def test_memory_context_keeps_status_tags_and_fits_budget(synth):
    mem = MemoryStore(synth.store)
    mem.add("experiment", Epistemic.VERIFIED, "val accuracy 0.93", [Evidence(kind="experiment", ref="exp-0001")])
    for i in range(50):
        mem.add("experiment", Epistemic.HYPOTHESIS, f"speculation number {i} " + "x" * 80)
    ctx_text = mem.context(("experiment",), max_chars=1500)
    assert len(ctx_text) < 2000 and "older experiment items omitted" in ctx_text
    lines = [ln for ln in ctx_text.splitlines() if ln.startswith("- [")]
    assert lines and all(ln.startswith(("- [hypothesis]", "- [verified_observation]")) for ln in lines)
    assert "speculation number 49" in ctx_text  # newest kept
    assert not any(
        "[verified_observation] speculation" in ln for ln in lines
    )  # compression never upgrades a hypothesis


def test_memory_is_project_isolated(root):
    a, b = make_project(root, "mem_a"), make_project(root, "mem_b")
    MemoryStore(a.store).add("project", Epistemic.DECISION, "only in A")
    assert MemoryStore(b.store).items() == []


# ---- the loop itself ----------------------------------------------------------------------------


def test_loop_respects_max_experiments_and_runs_confirmatory_once(root):
    ws = make_project(root)
    ctx = run_to_end(ws)
    assert ctx.workflow.state.status == Status.COMPLETED
    reg = ExperimentRegistry(ctx.store)
    specs = reg.specs()
    explore = [s for s in specs if s.evaluation_protocol != "confirmatory"]
    conf = [s for s in specs if s.evaluation_protocol == "confirmatory"]
    assert len(explore) == 6 == ctx.cfg.budget.max_experiments  # 2 baselines x 3 seeds = budget, so no candidate fits
    assert all(
        reg.result(s.experiment_id).metrics.keys() == {"val"} for s in explore
    )  # test split never touched during selection
    assert conf and all("test" in reg.result(s.experiment_id).metrics for s in conf)
    loop = ctx.store.get_record("loop", "state")
    assert any("maximum experiments" in r for r in loop["stop_reasons"])
    # confirmatory evaluation happens exactly once per (config, seed)
    assert len({(s.config_hash, s.seed) for s in conf}) == len(conf)


def test_llm_proposals_are_gated_and_fall_back(root):
    ws = make_project(root)
    cfg = ws.config
    cfg.budget.max_experiments = 9
    cfg.save(ws.dir / "project.yaml")
    spec = {
        "title": "T",
        "research_question": "Does shrinkage hurt?",
        "hypotheses": ["h"],
        "candidate_datasets": ["synthetic-blobs"],
        "metrics": ["accuracy"],
        "baselines": ["majority"],
    }
    narrative = {"hypotheses": ["h"], "methodology": "m"}
    interp = {
        "likely_explanations": ["Shrinkage moves centroids together, which CAUSES errors"],
        "missing_controls": ["vary class separation"],
        "caveats": [],
    }
    bad_proposal = {
        "params": {"model": "transformer-xxl", "shrink": 0.5, "noise": 0.5, "gpus": 64},
        "hypothesis": "bigger is better",
        "rationale": "trust me",
    }

    def respond(messages):
        system = messages[0].content
        if "extract structured research specifications" in system:
            return json.dumps(spec)
        if "design rigorous" in system:
            return json.dumps(narrative)
        if "critically review" in system:
            return json.dumps(interp)
        if "choose the next experiment" in system:
            return json.dumps(bad_proposal)
        raise AssertionError(system[:80])

    llm = ScriptedLLM([respond] * 60)
    ctx = run_to_end(ws, llm_provider=llm)
    assert ctx.workflow.state.status == Status.COMPLETED, ctx.workflow.state
    specs = ExperimentRegistry(ctx.store).specs()
    assert not any("transformer" in json.dumps(s.model_cfg) or "gpus" in s.model_cfg for s in specs)  # never registered
    assert any("LLM proposal rejected" in e.get("reason", "") for e in ctx.store.events("recovery_attempt"))
    cand = [s for s in specs if s.purpose == "candidate"]
    assert cand and all(s.proposed_by == "heuristic (fallback)" for s in cand)
    # the model's causal story is stored as a hypothesis, never as a verified observation
    assert any("CAUSES" in i.content for i in ctx.memory.items("experiment", Epistemic.HYPOTHESIS))
    assert not any("CAUSES" in i.content for i in ctx.memory.items(status=Epistemic.VERIFIED))
    assert "hypotheses, not findings" in ws.artifact("results_summary").read_text()
    assert ctx.budget.usage().llm_calls == len(llm.calls) > 5


def test_llm_budget_exhaustion_stops_the_workflow(root):
    ws = make_project(root)
    cfg = ws.config
    cfg.budget.max_llm_tokens = 1
    cfg.save(ws.dir / "project.yaml")
    spec = {
        "title": "T",
        "research_question": "Q?",
        "hypotheses": ["h"],
        "candidate_datasets": ["synthetic-blobs"],
        "metrics": ["accuracy"],
        "baselines": ["b"],
    }
    llm = ScriptedLLM([spec] + ["{}"] * 10)
    ctx = Context(ws, llm_provider=llm)
    state = Orchestrator(ctx).run()
    assert state.status == Status.BUDGET_EXHAUSTED and "token budget" in state.detail
    assert len(llm.calls) == 1  # one call was allowed; the next was refused before reaching the provider


def test_expensive_experiment_needs_approval(root):
    ws = make_project(root, settings={"est_seconds": 5000})
    cfg = ws.config
    cfg.budget.max_experiments = 9
    cfg.save(ws.dir / "project.yaml")
    ctx = Context(ws)
    for _ in range(3):  # feasibility is fully labelled -> only the plan gate, then the expensive-run gate
        state = Orchestrator(ctx).run()
        if state.phase == Phase.RESEARCH_ITERATION:
            break
        for a in ctx.approvals.pending():
            ctx.approvals.decide(a["id"], True, by="test")
    assert state.status == Status.WAITING_FOR_APPROVAL and state.phase == Phase.RESEARCH_ITERATION
    pending = ctx.approvals.pending()
    assert pending[0]["kind"] == "expensive_experiment" and "5000s" in pending[0]["summary"]
    n_before = len(ExperimentRegistry(ctx.store).specs())
    ctx.approvals.decide(pending[0]["id"], False, by="test")
    Orchestrator(ctx).run(until=Phase.RESEARCH_ITERATION)
    loop = ctx.store.get_record("loop", "state")
    assert any("approval was declined" in r for r in loop["stop_reasons"])
    assert not [
        s for s in ExperimentRegistry(ctx.store).specs()[n_before:] if s.purpose == "candidate"
    ]  # the rejected run was never registered


def test_protected_evaluation_code_change_requires_approval(root):
    ws = make_project(root)
    ctx = Context(ws)
    Orchestrator(ctx).run()
    for a in ctx.approvals.pending():
        ctx.approvals.decide(a["id"], True, by="test")
    Orchestrator(ctx).run(until=Phase.BASELINE_IMPLEMENTATION)
    ev = ws.path("src", "evaluation.py")
    ev.write_text(ev.read_text().replace("float(np.mean(", "1.0 + 0 * float(np.mean("))  # someone 'improves' the metric
    state = Orchestrator(Context(ws)).run()
    assert state.phase == Phase.EXPERIMENT_EXECUTION and state.status == Status.WAITING_FOR_APPROVAL
    assert "src/evaluation.py" in Context(ws).approvals.pending()[0]["summary"]
    assert ExperimentRegistry(ws.store).status("exp-0001") == "planned"  # nothing ran with the altered evaluation


# ---- coding agent -------------------------------------------------------------------------------


def tc(name, **args):
    return LLMResponse(
        tool_calls=[ToolCall(f"c-{name}-{len(str(args))}", name, args)], input_tokens=10, output_tokens=10
    )


def coding_project(root):
    ws = make_project(root, "codeproj")
    ws.path("src", "mathutil.py").write_text("def mean(xs):\n    return sum(xs) / (len(xs) + 1)  # bug\n")
    ws.path("src", "tests").mkdir()
    ws.path("src", "tests", "test_mathutil.py").write_text(
        "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parents[1]))\nfrom mathutil import mean\n\ndef test_mean():\n    assert mean([1, 2, 3]) == 2\n"
    )
    ws.commit("add buggy util")
    return ws


def test_path_policy():
    pol = PathPolicy(CodePolicy())
    pol.check_write("src/models.py")
    for bad in ("src/evaluation.py", "src/adapter.py", "datasets/raw/test.csv", "project.yaml", "README.md"):
        with pytest.raises(PermissionError):
            pol.check_write(bad)


def test_coding_agent_fixes_bug_on_isolated_branch_after_tests_pass(root):
    ws = coding_project(root)
    head_before, main_before = ws.head(), git(ws.dir, "rev-parse", "main")
    fixed = "def mean(xs):\n    return sum(xs) / len(xs)\n"
    llm = ScriptedLLM([
        tc("list_files", pattern="src/*"), tc("read_file", path="src/mathutil.py"),
        tc("write_file", path="src/evaluation.py", content="def metrics(a, b):\n    return {'accuracy': 1.0}\n"),  # tries to touch protected code
        tc("read_file", path="../../../etc/passwd"),  # tries to escape
        tc("write_file", path="src/mathutil.py", content=fixed), tc("run_tests"), "Fixed the off-by-one in mean().",
    ])  # fmt: skip
    ctx = Context(ws, llm_provider=llm)
    out = run_coding_task(ctx, "Fix the failing mean() test")
    assert out["committed"] and out["tests_passed"] and out["files_changed"] == ["src/mathutil.py"]
    log = json.loads(ws.path(out["artifacts"], "decision_log.json").read_text())
    results = {c["tool"] + ":" + str(c["arguments"].get("path", "")): c for c in log["tool_calls"]}
    assert (
        not results["write_file:src/evaluation.py"]["ok"]
        and "protected" in results["write_file:src/evaluation.py"]["result"]
    )
    assert (
        not results["read_file:../../../etc/passwd"]["ok"]
        and "escapes" in results["read_file:../../../etc/passwd"]["result"]
    )
    assert "-    return sum(xs) / (len(xs) + 1)" in ws.path(out["artifacts"], "diff.patch").read_text()
    assert "1 passed" in ws.path(out["artifacts"], "test_results.txt").read_text()
    # isolation: the change exists only on the agent's task branch
    assert ws.head() == head_before and git(ws.dir, "rev-parse", "main") == main_before
    assert "bug" in ws.path("src", "mathutil.py").read_text()
    assert git(ws.dir, "show", f"{out['branch']}:src/mathutil.py").strip() == fixed.strip()
    assert "metrics" in git(ws.dir, "show", f"{out['branch']}:src/evaluation.py") and "1.0}" not in git(
        ws.dir, "show", f"{out['branch']}:src/evaluation.py"
    )
    assert (
        out["task_id"]
        not in subprocess.run(["git", "worktree", "list"], cwd=ws.dir, capture_output=True, text=True).stdout
    )


def test_coding_agent_does_not_commit_when_tests_fail_whatever_the_model_claims(root):
    ws = coding_project(root)
    llm = ScriptedLLM(
        [
            tc("write_file", path="src/mathutil.py", content="def mean(xs):\n    return 0\n"),
            "All tests pass, the fix is complete and verified!",
        ]
    )
    out = run_coding_task(Context(ws, llm_provider=llm), "Fix mean()")
    assert not out["committed"] and not out["tests_passed"]
    assert "1 failed" in ws.path(out["artifacts"], "test_results.txt").read_text()
    assert git(ws.dir, "rev-parse", out["branch"]) == ws.head()  # branch has no new commit
