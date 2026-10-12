"""The single orchestrator: drives phase handlers through the guarded state machine.

Control flow is ordinary code. The LLM is called *inside* some phases to produce
proposals; it has no way to choose the next phase, skip validation, or mark anything done.
"""

from __future__ import annotations

import traceback

from .budget import BudgetExceeded
from .models import utcnow
from .phases import HANDLERS, Context, PhaseResult
from .phases.final import write_reports
from .workflow.machine import WorkflowState
from .workflow.states import PHASE_ORDER, Outcome, Phase, Status


class Orchestrator:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.wf = ctx.workflow

    def run(self, until: Phase | None = None) -> WorkflowState:
        """Advance until `until` has completed, or the workflow stops for any reason."""
        s = self.wf.state
        if s.status == Status.WAITING_FOR_APPROVAL and not self.ctx.approvals.pending():
            self.wf.resume()  # every request was decided; the phase re-runs and reads the decisions
        while True:
            s = self.wf.state
            if s.status != Status.ACTIVE:
                return s
            if until is not None and PHASE_ORDER.index(s.phase) > PHASE_ORDER.index(until):
                return s
            if s.pause_requested:
                self.wf.pause_now()
                return self.wf.state
            if self.wf.count_step() > self.ctx.cfg.budget.max_workflow_steps:
                self.wf.apply(
                    Outcome.BUDGET_EXHAUSTED, f"workflow step limit ({self.ctx.cfg.budget.max_workflow_steps}) reached"
                )
                return self.wf.state
            self.step()
            if self.wf.state.status == Status.COMPLETED:
                write_reports(self.ctx)  # re-render so the report shows the final, completed state

    def step(self) -> PhaseResult:
        """Run the current phase once (with its retry policy), validate, record, transition."""
        phase = self.wf.state.phase
        handler = HANDLERS[phase]
        result = PhaseResult(Outcome.FAILED, "not run")
        for attempt in range(1, handler.max_attempts + 1):
            started = utcnow()
            problems: list[str] = []
            missing = handler.check_inputs(self.ctx)
            if missing:
                result = PhaseResult(Outcome.BLOCKED, "missing inputs: " + "; ".join(missing))
            else:
                try:
                    result = handler.run(self.ctx)
                except BudgetExceeded as e:
                    result = PhaseResult(Outcome.BUDGET_EXHAUSTED, str(e))
                except Exception as e:  # noqa: BLE001 - any phase crash becomes a recorded FAILED outcome
                    self.ctx.store.log_event(
                        "tool_failure",
                        tool=f"phase:{phase.value}",
                        error=f"{type(e).__name__}: {e}",
                        trace=traceback.format_exc()[-1500:],
                    )
                    result = PhaseResult(Outcome.FAILED, f"{type(e).__name__}: {e}")
            if result.outcome in (Outcome.DONE, Outcome.LOOP):
                problems = handler.validate(self.ctx, result)
                if problems:
                    result = PhaseResult(Outcome.FAILED, "validation failed: " + "; ".join(problems), result.outputs)
            self.wf.record_phase_run(phase, result.outcome, result.message, result.outputs, problems, started)
            if result.outcome != Outcome.FAILED:
                break
            if attempt < handler.max_attempts:
                self.ctx.store.log_event(
                    "recovery_attempt", tool=f"phase:{phase.value}", reason=f"retry after: {result.message[:200]}"
                )
        self.wf.apply(result.outcome, result.message)
        return result
