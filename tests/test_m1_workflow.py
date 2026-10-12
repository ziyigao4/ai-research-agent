"""M1: workspaces, SQLite state, guarded state machine, approvals, CLI basics."""

import sqlite3

import pytest
from typer.testing import CliRunner

from research_agent.approvals import ApprovalLog
from research_agent.cli import app
from research_agent.execution.runner import ExperimentRegistry
from research_agent.models import ExperimentSpec, RunResult
from research_agent.workflow.machine import TransitionError, Workflow
from research_agent.workflow.states import Outcome, Phase, Status
from research_agent.workspace import SUBDIRS, Workspace, git, list_projects

from .conftest import make_project

runner = CliRunner()


def test_workspace_layout_and_isolation(root):
    a, b = make_project(root, "proj_a"), make_project(root, "proj_b")
    for sub in SUBDIRS:
        assert (a.dir / sub).is_dir()
    assert list_projects(root) == ["proj_a", "proj_b"]
    a.store.put_record("spec", "current", {"x": 1})
    assert b.store.get_record("spec", "current") is None  # separate databases
    assert a.store.path != b.store.path
    with pytest.raises(FileExistsError):
        a.create()


def test_invalid_project_names_rejected(root):
    for bad in ("../evil", "Has Space", "x", "UPPER"):
        with pytest.raises(ValueError):
            Workspace(root, bad)


def test_project_repo_keeps_agent_off_main(root):
    ws = make_project(root)
    assert git(ws.dir, "rev-parse", "--abbrev-ref", "HEAD") == "agent/work"
    main_before = git(ws.dir, "rev-parse", "main")
    ws.path("src", "new.py").write_text("x = 1\n")
    ws.commit("agent change")
    assert git(ws.dir, "rev-parse", "main") == main_before
    git(ws.dir, "checkout", "-q", "main")
    with pytest.raises(PermissionError):
        ws.commit("should not land on main")


def test_state_machine_refuses_unvalidated_advance(synth):
    wf = Workflow(synth.store)
    assert wf.state.phase == Phase.PROPOSAL_INGESTION and wf.state.status == Status.ACTIVE
    with pytest.raises(TransitionError):  # no phase run recorded at all
        wf.apply(Outcome.DONE)
    wf.record_phase_run(Phase.PROPOSAL_INGESTION, Outcome.DONE, "", {}, ["artifact missing"], "t0")
    with pytest.raises(TransitionError):  # run recorded but validation had problems
        wf.apply(Outcome.DONE)
    wf.record_phase_run(Phase.PROPOSAL_INGESTION, Outcome.DONE, "", {}, [], "t0")
    assert wf.apply(Outcome.DONE).phase == Phase.LITERATURE_REVIEW


def test_state_machine_loop_only_from_iteration(synth):
    wf = Workflow(synth.store)
    wf.record_phase_run(Phase.PROPOSAL_INGESTION, Outcome.LOOP, "", {}, [], "t0")
    with pytest.raises(TransitionError):
        wf.apply(Outcome.LOOP)  # PROPOSAL_INGESTION -> EXPERIMENT_EXECUTION is illegal


def test_non_active_status_blocks_outcomes_and_resume_restores(synth):
    wf = Workflow(synth.store)
    wf.apply(Outcome.BLOCKED, "why")
    assert wf.state.status == Status.BLOCKED
    with pytest.raises(TransitionError):
        wf.apply(Outcome.FAILED)
    assert wf.resume().status == Status.ACTIVE
    assert wf.state.phase == Phase.PROPOSAL_INGESTION  # resume never skips a phase


def test_experiment_records_are_immutable_in_the_database(synth):
    reg = ExperimentRegistry(synth.store)
    spec = ExperimentSpec(project_id="p", experiment_id="exp-0001", hypothesis="h")
    reg.register(spec)
    with pytest.raises(sqlite3.IntegrityError):
        synth.store.execute("UPDATE experiments SET spec='{}' WHERE experiment_id='exp-0001'")
    with pytest.raises(sqlite3.IntegrityError):
        synth.store.execute("DELETE FROM experiments")
    with pytest.raises(sqlite3.IntegrityError):
        reg.register(spec)  # ids are unique
    attempt = reg.begin("exp-0001")
    reg.finalize(
        RunResult(experiment_id="exp-0001", attempt=attempt, status="completed", metrics={"val": {"accuracy": 0.5}})
    )
    with pytest.raises(sqlite3.IntegrityError):
        reg.finalize(
            RunResult(
                experiment_id="exp-0001", attempt=attempt, status="completed", metrics={"val": {"accuracy": 0.99}}
            )
        )
    assert reg.result("exp-0001").metrics["val"]["accuracy"] == 0.5
    with pytest.raises(Exception):  # frozen model  # noqa: B017
        spec.seed = 5


def test_approval_log_is_durable_and_keyed(synth):
    log = ApprovalLog(synth.store)
    assert log.require("research_plan", "plan:abc", "RESEARCH_DESIGN", "approve plan abc") == "pending"
    assert log.require("research_plan", "plan:abc", "RESEARCH_DESIGN", "approve plan abc") == "pending"
    assert len(log.pending()) == 1
    aid = log.pending()[0]["id"]
    log.decide(aid, True, by="tester", note="fine")
    assert (
        ApprovalLog(synth.store).require("research_plan", "plan:abc", "RESEARCH_DESIGN", "") == "approved"
    )  # survives reload
    with pytest.raises(ValueError):
        log.decide(aid, False)
    with pytest.raises(sqlite3.IntegrityError):
        synth.store.execute("UPDATE approvals SET status='rejected' WHERE id=?", (aid,))
    # a changed plan is a different key and needs a fresh approval
    assert log.require("research_plan", "plan:def", "RESEARCH_DESIGN", "approve plan def") == "pending"


def test_cli_init_status_and_errors(root):
    r = runner.invoke(app, ["--root", str(root), "init", "my_project"])
    assert r.exit_code == 0 and (root / "projects" / "my_project" / "project.yaml").exists()
    assert runner.invoke(app, ["--root", str(root), "init", "my_project"]).exit_code == 1
    r = runner.invoke(app, ["--root", str(root), "status", "my_project"])
    assert r.exit_code == 0 and "PROPOSAL_INGESTION / ACTIVE" in r.output
    assert runner.invoke(app, ["--root", str(root), "status", "missing_one"]).exit_code == 1
    r = runner.invoke(app, ["--root", str(root), "run", "my_project"])  # nothing ingested
    assert "BLOCKED" in r.output and "No proposal found" in r.output
    assert "my_project" in runner.invoke(app, ["--root", str(root), "list"]).output
