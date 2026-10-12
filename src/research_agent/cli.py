"""Command-line interface. Run `research-agent --help`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer

from .ingestion.loaders import IngestionError, summarize_repo
from .models import Epistemic
from .orchestrator import Orchestrator
from .phases import HANDLERS, Context
from .phases.final import write_reports
from .phases.proposal import DOC_SUFFIXES, REPO_SUMMARY
from .reporting.report import system_metrics
from .workflow.machine import TransitionError
from .workflow.states import PHASE_ORDER, Phase, Status
from .workspace import ARTIFACTS, Workspace, find_root, list_projects

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Personal AI research operating system.")
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_state: dict[str, Path | None] = {"root": None}

Project = Annotated[str, typer.Argument(help="Project name (projects/<name>)")]


@app.callback()
def _main(
    root: Annotated[
        Path | None,
        typer.Option("--root", help="Platform root containing projects/ (default: $RESEARCH_AGENT_HOME or cwd)"),
    ] = None,
) -> None:
    _state["root"] = root


def _ws(name: str, must_exist: bool = True) -> Workspace:
    try:
        ws = Workspace(find_root(_state["root"]), name)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    if must_exist and not ws.exists():
        typer.secho(
            f"Project '{name}' not found under {ws.root / 'projects'}. Create it with: research-agent init {name}",
            fg="red",
        )
        raise typer.Exit(1)
    return ws


def _ctx(name: str, **kw) -> Context:
    return Context(_ws(name), **kw)


def _print_state(ctx: Context) -> None:
    s = ctx.workflow.state
    color = {"COMPLETED": "green", "ACTIVE": "cyan", "FAILED": "red", "BLOCKED": "red"}.get(s.status.value, "yellow")
    typer.secho(f"[{ctx.ws.name}] {s.phase.value} / {s.status.value}", fg=color, bold=True)
    if s.detail:
        typer.echo(f"  {s.detail}")
    pending = ctx.approvals.pending()
    for a in pending:
        typer.secho(f"  approval needed  {a['id']}  [{a['kind']}] {a['summary']}", fg="yellow")
    if pending:
        typer.echo(
            f"  -> research-agent approve {ctx.ws.name} <ID>   (or: reject)   then: research-agent resume {ctx.ws.name}"
        )
    elif s.status in (Status.BLOCKED, Status.FAILED, Status.PAUSED, Status.BUDGET_EXHAUSTED):
        typer.echo(f"  -> fix the cause, then: research-agent resume {ctx.ws.name}")


def _advance(ctx: Context, until: Phase | None) -> None:
    Orchestrator(ctx).run(until)
    _print_state(ctx)


# --------------------------------------------------------------------------- project lifecycle


@app.command()
def init(
    name: Project,
    template: Annotated[
        str | None, typer.Option(help="Example name under examples/ or a directory to copy src/ and project.yaml from")
    ] = None,
) -> None:
    """Create an isolated project workspace (own directories, database and git repo)."""
    ws = _ws(name, must_exist=False)
    tpl = None
    if template:
        tpl = Path(template) if Path(template).is_dir() else EXAMPLES / template
        if not tpl.is_dir():
            raise typer.BadParameter(f"template '{template}' not found (looked in {EXAMPLES})")
    try:
        ws.create(tpl)
    except FileExistsError as e:
        typer.secho(str(e), fg="red")
        raise typer.Exit(1) from e
    typer.secho(f"Created {ws.dir}", fg="green")
    typer.echo(f"Next: research-agent ingest {name} path/to/proposal.md")


@app.command("list")
def list_cmd() -> None:
    """List projects and their workflow state."""
    root = find_root(_state["root"])
    for name in list_projects(root):
        s = Context(Workspace(root, name)).workflow.state
        typer.echo(f"{name:30s} {s.phase.value:28s} {s.status.value}")


@app.command()
def ingest(
    name: Project,
    source: Annotated[
        Path, typer.Argument(help="Proposal file (.md/.txt/.pdf) or an existing git repository directory")
    ],
) -> None:
    """Ingest a proposal and extract the structured research specification."""
    ctx = _ctx(name)
    if ctx.workflow.state.phase != Phase.PROPOSAL_INGESTION:
        typer.secho(
            "This project is already past proposal ingestion. Create a new project for a new proposal.", fg="red"
        )
        raise typer.Exit(1)
    if not source.exists():
        raise typer.BadParameter(f"{source} does not exist")
    dest = ctx.ws.path("proposal")
    if source.is_dir():
        try:
            (dest / REPO_SUMMARY).write_text(summarize_repo(source))
        except IngestionError as e:
            raise typer.BadParameter(str(e)) from e
        typer.echo(f"Summarised repository {source} -> proposal/{REPO_SUMMARY}")
    elif source.suffix.lower() in DOC_SUFFIXES:
        shutil.copy2(source, dest / source.name)
    else:
        raise typer.BadParameter(f"unsupported format {source.suffix}; use .md, .txt, .pdf or a repository directory")
    if ctx.workflow.state.status != Status.ACTIVE:
        ctx.workflow.resume()
    _advance(ctx, Phase.PROPOSAL_INGESTION)
    typer.echo(f"Specification: {ctx.ws.artifact('research_spec')}")


def _rerun_standalone(ctx: Context, phases: list[Phase]) -> None:
    """Refresh the artifacts of already-completed phases without touching workflow state."""
    for p in phases:
        r = HANDLERS[p].run(ctx)
        ctx.store.log_event("standalone_rerun", phase=p.value, outcome=r.outcome.value)
        typer.echo(f"  re-ran {p.value}: {r.outcome.value} - {r.message}")


@app.command()
def literature(name: Project) -> None:
    """Run (or refresh) the literature review."""
    ctx = _ctx(name)
    if PHASE_ORDER.index(ctx.workflow.state.phase) > PHASE_ORDER.index(Phase.LITERATURE_REVIEW):
        _rerun_standalone(ctx, [Phase.LITERATURE_REVIEW])
    else:
        _advance(ctx, Phase.LITERATURE_REVIEW)
    typer.echo(f"Review: {ctx.ws.artifact('literature_review')}")


@app.command("data-audit")
def data_audit(name: Project) -> None:
    """Discover datasets, inspect what is loadable, run leakage checks and decide feasibility."""
    ctx = _ctx(name)
    if PHASE_ORDER.index(ctx.workflow.state.phase) > PHASE_ORDER.index(Phase.DATA_FEASIBILITY_REVIEW):
        before = (ctx.store.get_record("dataset_profile", "current") or {}).get("fingerprint")
        _rerun_standalone(ctx, [Phase.DATA_DISCOVERY, Phase.DATA_FEASIBILITY_REVIEW])
        after = (ctx.store.get_record("dataset_profile", "current") or {}).get("fingerprint")
        if before != after:
            typer.secho(
                "WARNING: the dataset changed since it was last audited. Experiments already run used the old data and are not comparable with new ones.",
                fg="red",
            )
    else:
        _advance(ctx, Phase.DATA_FEASIBILITY_REVIEW)
    typer.echo(f"Report: {ctx.ws.artifact('data_feasibility')}")


@app.command()
def plan(name: Project) -> None:
    """Advance through literature, data audit and research design; stops for plan approval."""
    ctx = _ctx(name)
    _advance(ctx, Phase.RESEARCH_DESIGN)
    if ctx.ws.artifact("research_plan").exists():
        typer.echo(f"Plan: {ctx.ws.artifact('research_plan')}")


@app.command()
def run(name: Project,
        max_experiments: Annotated[int | None, typer.Option("--max-experiments", help="Cap on exploratory/model-selection runs for this invocation")] = None,
        until: Annotated[str | None, typer.Option(help="Stop after this phase, e.g. EXPERIMENT_ANALYSIS")] = None) -> None:  # fmt: skip
    """Run the workflow from its current state until it completes or must stop."""
    ctx = _ctx(name)
    if max_experiments is not None:
        ctx.cfg.budget.max_experiments = max_experiments
    _advance(ctx, Phase(until) if until else None)


@app.command()
def resume(name: Project, max_experiments: Annotated[int | None, typer.Option("--max-experiments")] = None) -> None:
    """Resume a paused, failed, blocked or interrupted project from its last valid checkpoint."""
    ctx = _ctx(name)
    if max_experiments is not None:
        ctx.cfg.budget.max_experiments = max_experiments
    if ctx.approvals.pending():
        _print_state(ctx)
        raise typer.Exit(1)
    try:
        ctx.workflow.resume()
    except TransitionError as e:
        typer.secho(str(e), fg="yellow")
        raise typer.Exit(0) from e
    _advance(ctx, None)


@app.command()
def pause(name: Project) -> None:
    """Ask a running workflow to stop at the next safe point (between experiments, or by cancelling the current run)."""
    ctx = _ctx(name)
    ctx.workflow.request_pause()
    typer.echo(
        "Pause requested. A running workflow stops at its next check; an idle one pauses on its next `run`. Continue with `resume`."
    )


# --------------------------------------------------------------------------- approvals


@app.command()
def approvals(
    name: Project, all_: Annotated[bool, typer.Option("--all", help="Include decided approvals")] = False
) -> None:
    """Show the approval log."""
    ctx = _ctx(name)
    rows = ctx.approvals.all() if all_ else ctx.approvals.pending()
    for a in rows:
        typer.echo(f"{a['id']}  {a['status']:9s} [{a['kind']}] {a['summary']}")
        if all_ and a["decided_at"]:
            typer.echo(f"             decided by {a['decided_by']} at {a['decided_at']} {a['note']}")
    if not rows:
        typer.echo("No pending approvals." if not all_ else "No approvals recorded.")


def _decide(name: str, approval_id: str, ok: bool, note: str) -> None:
    ctx = _ctx(name)
    try:
        ctx.approvals.decide(approval_id, ok, by="user", note=note)
    except (KeyError, ValueError) as e:
        typer.secho(str(e), fg="red")
        raise typer.Exit(1) from e
    typer.secho(f"{approval_id} {'approved' if ok else 'rejected'}.", fg="green" if ok else "yellow")
    typer.echo(f"Continue with: research-agent resume {name}")


@app.command()
def approve(name: Project, approval_id: str, note: Annotated[str, typer.Option()] = "") -> None:
    """Approve a pending request (recorded permanently in the approval log)."""
    _decide(name, approval_id, True, note)


@app.command()
def reject(name: Project, approval_id: str, note: Annotated[str, typer.Option()] = "") -> None:
    """Reject a pending request."""
    _decide(name, approval_id, False, note)


# --------------------------------------------------------------------------- inspection


@app.command()
def status(name: Project) -> None:
    """Workflow state, pending approvals, budget use and which artifacts exist."""
    ctx = _ctx(name)
    _print_state(ctx)
    u, b = ctx.budget.usage(), ctx.cfg.budget
    typer.echo(f"  reasoning mode: {ctx.reasoner.mode}; executor: {ctx.executor.name}")
    typer.echo(
        f"  experiments {u.experiments}/{b.max_experiments} (+{u.confirmatory} confirmatory); runs ok/failed {u.runs_completed}/{u.runs_failed}; compute {u.compute_seconds:.1f}/{b.max_compute_seconds:.0f}s; LLM tokens {u.llm_tokens}/{b.max_llm_tokens}"
    )
    for p in PHASE_ORDER:
        last = ctx.workflow.last_run(p)
        mark = "done" if ctx.workflow.phase_validated(p) else (last["outcome"].lower() if last else "-")
        typer.echo(f"  {p.value:26s} {mark}")
    for _key, rel in ARTIFACTS.items():
        typer.echo(f"  {'[x]' if (ctx.ws.dir / rel).exists() else '[ ]'} {rel}")


@app.command()
def costs(name: Project) -> None:
    """LLM, compute and agent-system metrics, all derived from recorded events."""
    ctx = _ctx(name)
    rows = ctx.store.query(
        "SELECT task, COUNT(*) n, SUM(input_tokens) i, SUM(output_tokens) o, SUM(cost_usd) c FROM llm_usage GROUP BY task ORDER BY task"
    )
    typer.secho("LLM usage by task", bold=True)
    for r in rows:
        typer.echo(
            f"  {r['task']:24s} calls={r['n']:<4d} in={r['i']:<8d} out={r['o']:<8d} cost={'${:.4f}'.format(r['c']) if r['c'] is not None else 'n/a (no price configured)'}"
        )
    if not rows:
        typer.echo("  none (heuristic mode or no calls yet)")
    typer.secho("System metrics", bold=True)
    for k, v in system_metrics(ctx).items():
        typer.echo(f"  {k:44s} {v if v is not None else 'n/a'}")


@app.command()
def memory(name: Project, category: Annotated[str | None, typer.Option(help="project|literature|dataset|experiment|system")] = None,
           status_: Annotated[str | None, typer.Option("--status", help="verified_observation|hypothesis|rejected_hypothesis|unverified_claim|decision|assumption")] = None) -> None:  # fmt: skip
    """Print research memory with its epistemic status tags."""
    ctx = _ctx(name)
    for item in ctx.memory.items(category, Epistemic(status_) if status_ else None):
        typer.echo(f"#{item.id:<4d} {item.category:10s} {item.render()}")


@app.command()
def experiments(name: Project) -> None:
    """List experiment records and their status."""
    from .execution.runner import ExperimentRegistry

    ctx = _ctx(name)
    reg = ExperimentRegistry(ctx.store)
    for s in reg.specs():
        r = reg.result(s.experiment_id)
        metrics = json.dumps(r.metrics) if r else ""
        typer.echo(
            f"{s.experiment_id} {reg.status(s.experiment_id):11s} {s.evaluation_protocol:15s} {s.config_name:22s} seed={s.seed} {metrics}"
        )


@app.command()
def report(name: Project) -> None:
    """Write the research report. Before completion this is an explicit partial report."""
    ctx = _ctx(name)
    s = ctx.workflow.state
    if s.phase == Phase.FINAL_REPORT and s.status == Status.ACTIVE:
        Orchestrator(ctx).run()
    else:
        write_reports(ctx)
    _print_state(ctx)
    typer.echo(f"Report: {ctx.ws.artifact('final_report')}")


# --------------------------------------------------------------------------- extras


@app.command()
def benchmark(name: Project, budget: Annotated[int, typer.Option(help="Configurations each strategy may try")] = 4,
              repeats: Annotated[int, typer.Option(help="Independent repetitions per strategy")] = 2) -> None:  # fmt: skip
    """Compare experiment-selection strategies (agent vs random vs fixed order vs Optuna) under equal budgets."""
    from .benchmarking.compare import render_benchmark, run_benchmark

    ctx = _ctx(name)
    result = run_benchmark(ctx, budget, repeats)
    out = ctx.ws.path("reports", "selection_benchmark.md")
    out.write_text(render_benchmark(result))
    typer.echo(out.read_text())


@app.command()
def code(name: Project, task: Annotated[str, typer.Argument(help="What to implement or fix")],
         max_turns: Annotated[int, typer.Option()] = 15) -> None:  # fmt: skip
    """Run the coding agent on the project repo in an isolated git worktree (requires an LLM provider)."""
    from .coding.agent import run_coding_task

    ctx = _ctx(name)
    if ctx.llm is None:
        typer.secho(
            "The coding agent needs an LLM. Set llm.provider in project.yaml (see docs/GETTING_STARTED.md).", fg="red"
        )
        raise typer.Exit(1)
    outcome = run_coding_task(ctx, task, max_turns=max_turns)
    typer.echo(json.dumps(outcome, indent=2))


@app.command()
def demo(name: Annotated[str, typer.Option(help="Project name to create")] = "digits_demo",
         auto_approve: Annotated[bool, typer.Option("--auto-approve", help="Approve every gate automatically (logged as 'demo-auto-approve')")] = False,
         max_experiments: Annotated[int, typer.Option("--max-experiments")] = 12) -> None:  # fmt: skip
    """End-to-end demonstration on scikit-learn's bundled digits dataset with 70% of labels withheld."""
    ws = _ws(name, must_exist=False)
    if not ws.exists():
        ws.create(EXAMPLES / "digits_demo")
        shutil.copy2(EXAMPLES / "digits_demo" / "proposal.md", ws.path("proposal", "proposal.md"))
        typer.secho(f"Created {ws.dir}", fg="green")
    ctx = Context(ws, auto_approve_by="demo-auto-approve" if auto_approve else None)
    ctx.cfg.budget.max_experiments = max_experiments
    if ctx.workflow.state.status == Status.WAITING_FOR_APPROVAL and not ctx.approvals.pending():
        ctx.workflow.resume()
    _advance(ctx, None)
    if ctx.workflow.state.status == Status.COMPLETED:
        typer.echo(f"Report: {ws.artifact('final_report')}")


if __name__ == "__main__":
    app()
