"""FINAL_REPORT."""

from __future__ import annotations

from ..reporting.report import render_final_report, render_research_log
from ..workflow.states import Outcome, Phase
from .base import Context, PhaseHandler, PhaseResult
from .experiments import write_history


def write_reports(ctx: Context) -> None:
    """Usable at any workflow state: produces an honest partial report when the workflow has not finished."""
    if ctx.store.query("SELECT 1 FROM experiments LIMIT 1"):
        write_history(ctx)
    ctx.ws.artifact("research_log").write_text(render_research_log(ctx))
    ctx.ws.artifact("final_report").write_text(render_final_report(ctx))


class FinalReport(PhaseHandler):
    phase = Phase.FINAL_REPORT
    inputs = "All stored records and artifacts"
    outputs = ("final_report", "research_log")
    completion = "final_report.md and research_log.md written; workflow becomes COMPLETED"

    def run(self, ctx: Context) -> PhaseResult:
        write_reports(ctx)
        return PhaseResult(Outcome.DONE, "Final report written to reports/final_report.md.")
