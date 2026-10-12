"""PyTorch adapter template, run end to end. Skipped when torch is not installed."""

import pytest

pytest.importorskip("torch")

from research_agent.execution.runner import ExperimentRegistry  # noqa: E402
from research_agent.workflow.states import Status  # noqa: E402

from .conftest import EXAMPLES, make_project, run_to_end  # noqa: E402


def test_torch_template_completes_with_checkpoints(root):
    ws = make_project(root, "torchy", template=EXAMPLES / "torch_template")
    cfg = ws.config
    cfg.execution.executor = "inprocess"
    cfg.budget.max_experiments = 9
    cfg.save(ws.dir / "project.yaml")
    ctx = run_to_end(ws)
    assert ctx.workflow.state.status == Status.COMPLETED, ctx.workflow.state
    reg = ExperimentRegistry(ctx.store)
    specs = reg.specs()
    assert all(reg.status(s.experiment_id) == "completed" for s in specs)
    first = specs[0]
    assert first.training_cfg == {"lr": 0.05, "epochs": 60} and first.model_cfg == {
        "hidden": 0
    }  # model vs training config split
    assert (ws.path("experiments", "runs", first.experiment_id, "attempt-1", "checkpoints", "model.pt")).exists()
    analysis = ctx.store.get_record("analysis", "current")
    by = {c["name"]: c["mean"] for c in analysis["configs"]}
    assert (
        0.3 < by["logistic_regression"] < 0.8 < max(by.values())
    )  # a spiral is not linearly separable; an MLP fits it
    # same config + seed re-run for the confirmatory stage reproduces its validation metric exactly
    from research_agent.reporting.report import system_metrics

    assert system_metrics(ctx)["reproducibility_rate"] == 1.0
