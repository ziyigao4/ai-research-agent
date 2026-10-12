"""M5: sandboxed execution, experiment records, MLflow tracking. Uses real subprocesses on the synthetic fixture."""

import json
import os
import time

import numpy as np
import pytest

from research_agent.execution.executor import DockerExecutor, LocalExecutor, WorkerJob
from research_agent.execution.runner import ExperimentRegistry, ExperimentRunner
from research_agent.models import ExperimentSpec, ResourceLimits
from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.phases.design import register_config
from research_agent.workflow.states import Phase, Status

from .conftest import approve_all, make_project

BASE = {"model": "centroid", "shrink": 0.5, "noise": 0.5}  # not one of the registered baselines


@pytest.fixture
def ready(root):
    """A project advanced to the point where baseline runs are registered but not executed."""
    ws = make_project(root)
    ctx = Context(ws)
    Orchestrator(ctx).run(until=Phase.RESEARCH_DESIGN)
    approve_all(ctx)
    Orchestrator(ctx).run(until=Phase.BASELINE_IMPLEMENTATION)
    assert ctx.workflow.state.phase == Phase.EXPERIMENT_EXECUTION, ctx.workflow.state
    return ctx


def local_runner(ctx, timeout=60) -> ExperimentRunner:
    ctx.cfg.execution.timeout_s = timeout
    return ExperimentRunner(ctx.ws.dir, ctx.cfg.adapter, ctx.store, LocalExecutor(), ctx.tracker)


def one(ctx, **extra) -> ExperimentSpec:
    return register_config(
        ctx,
        "t-" + "-".join(map(str, extra.values())) or "t",
        {**BASE, **extra},
        "candidate",
        "model_selection",
        "test",
        "test",
    )[0]


def test_real_subprocess_run_produces_authentic_metrics_and_artifacts(ready, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "also-secret")
    spec = one(ready, mode="dump_env")
    res = local_runner(ready).run(spec)
    assert res.status == "completed", res.error
    assert (
        0.5 < res.metrics["val"]["accuracy"] <= 1.0 and "test" not in res.metrics
    )  # test split untouched in model selection
    assert res.runtime_s > 0 and res.max_rss_mb > 1
    run_dir = ready.ws.path("experiments", "runs", spec.experiment_id, "attempt-1")
    for f in ("job.json", "result.json", "stdout.log", "predictions.npz", "checkpoints/seen.json"):
        assert (run_dir / f).exists(), f
    # the metric is recomputable from saved predictions and the gold labels the adapter never received
    ds = ready.dataset()
    preds = np.load(run_dir / "predictions.npz")
    idx = np.array([int(i) for i in preds["val_ids"]])
    assert np.mean(ds.y[idx] == preds["val_pred"]) == pytest.approx(res.metrics["val"]["accuracy"])
    seen = json.loads((run_dir / "checkpoints/seen.json").read_text())
    assert seen["n"] == res.info["n_train"] < len(ds.X)  # training code saw training rows only
    env = json.loads((run_dir / "checkpoints/env.json").read_text())
    assert "OPENAI_API_KEY" not in env and "AWS_SECRET_ACCESS_KEY" not in env  # host credentials are not inherited
    assert not any("KEY" in k or "TOKEN" in k or "SECRET" in k for k in env)


def test_mlflow_roundtrip_matches_run_record(ready):
    spec = one(ready)
    res = local_runner(ready).run(spec)
    tracked = ready.tracker.metrics_for(spec.experiment_id)
    assert tracked["run_id"] == res.mlflow_run_id
    assert tracked["metrics"]["val_accuracy"] == res.metrics["val"]["accuracy"]
    assert tracked["params"]["shrink"] == "0.5" and tracked["params"]["seed"] == str(spec.seed)
    t = tracked["tags"]
    assert (
        t["git_commit"] == spec.git_commit != ""
        and t["dataset_fingerprint"] == spec.dataset_fingerprint
        and t["config_hash"] == spec.config_hash
    )
    assert "system_runtime_s" in tracked["metrics"]
    arts = {a.path for a in ready.tracker.client.list_artifacts(res.mlflow_run_id)}
    assert {"result.json", "stdout.log", "predictions.npz", "checkpoints"} <= arts


def test_crash_is_captured_as_failed_run(ready):
    res = local_runner(ready).run(one(ready, mode="crash"))
    assert res.status == "failed" and "intentional crash" in res.error and res.metrics == {}
    assert ExperimentRegistry(ready.store).status(res.experiment_id) == "failed"
    assert any(e.get("tool") == "experiment_runner" for e in ready.store.events("tool_failure"))


def test_timeout_kills_the_process(ready):
    t0 = time.monotonic()
    res = local_runner(ready, timeout=2).run(one(ready, mode="sleep"))
    assert res.status == "timeout" and time.monotonic() - t0 < 15


def test_cancellation(ready):
    t0 = time.monotonic()
    res = local_runner(ready).run(one(ready, mode="sleep"), should_cancel=lambda: time.monotonic() - t0 > 1.5)
    assert res.status == "cancelled" and time.monotonic() - t0 < 15
    assert res.experiment_id in [
        s.experiment_id for s in ExperimentRegistry(ready.store).runnable(1)
    ]  # will be re-run on resume


def test_dataset_change_after_audit_fails_the_run(ready):
    spec = one(ready)
    ready.ws.path("src", "settings.json").write_text(json.dumps({"n": 310}))
    res = local_runner(ready).run(spec)
    assert res.status == "failed" and "fingerprint" in res.error and "re-run data-audit" in res.error


def test_confirmatory_protocol_is_the_only_one_that_scores_test(ready):
    spec = register_config(ready, "conf", BASE, "confirmatory", "confirmatory", "h", "plan")[0]
    res = local_runner(ready).run(spec)
    assert set(res.metrics) == {"val", "test"} and res.info["test_evaluated"] is True


def test_docker_command_is_locked_down(tmp_path):
    ex = DockerExecutor("my-image:1")
    cmd = ex.build_command(WorkerJob(tmp_path / "proj", tmp_path / "run", ResourceLimits(memory_mb=2048)), "c1")
    joined = " ".join(cmd)
    assert (
        "--network none" in joined
        and "--read-only" in joined
        and "--cap-drop ALL" in joined
        and "--memory 2048m" in joined
    )
    assert f"{tmp_path / 'proj'}:/workspace/project:ro" in joined and f"{tmp_path / 'run'}:/workspace/run:rw" in joined
    assert not any(a.startswith("-e") and "KEY" in a for a in cmd) and "--privileged" not in cmd
    assert cmd[cmd.index("my-image:1") + 1 :][:3] == ["python", "-m", "research_agent.execution.worker"]
    if not ex.available():
        with pytest.raises(RuntimeError, match="docker"):
            ex.run(WorkerJob(tmp_path, tmp_path, ResourceLimits()))


def test_flaky_run_is_retried_and_recovered(ready):
    one(ready, mode="flaky")
    state = Orchestrator(ready).run(until=Phase.EXPERIMENT_EXECUTION)
    assert state.phase == Phase.EXPERIMENT_ANALYSIS and state.status == Status.ACTIVE
    reg = ExperimentRegistry(ready.store)
    flaky = next(s for s in reg.specs() if s.model_cfg.get("mode") == "flaky")
    assert [a["status"] for a in reg.attempts(flaky.experiment_id)] == ["failed", "completed"]
    assert ready.store.events("recovery_success")


def test_persistently_failing_config_is_contained(ready):
    specs = register_config(ready, "bad", {**BASE, "mode": "crash"}, "candidate", "model_selection", "h", "test")
    Orchestrator(ready).run(until=Phase.EXPERIMENT_EXECUTION)
    reg = ExperimentRegistry(ready.store)
    statuses = [reg.status(s.experiment_id) for s in specs]
    assert statuses == ["failed", "skipped", "skipped"]  # one seed proves it cannot run; the rest are not wasted
    assert len(reg.attempts(specs[0].experiment_id)) == 2  # retried once (execution.max_retries)
    assert ready.workflow.state.phase == Phase.EXPERIMENT_ANALYSIS  # the good baselines still completed


def test_env_has_no_key_in_test_process():
    assert "OPENAI_API_KEY" not in os.environ and "ANTHROPIC_API_KEY" not in os.environ
