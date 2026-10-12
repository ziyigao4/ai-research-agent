"""Persistent workflow state machine with guards.

No LLM-facing tool can call into this module. Phase handlers return an Outcome;
only `Workflow.apply` converts that into a transition, and it refuses anything
not allowed by `ALLOWED_PHASE_MOVES` or not backed by a validated phase run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..models import utcnow
from ..storage import Store
from .states import ALLOWED_PHASE_MOVES, RESUMABLE, Outcome, Phase, Status, next_phase


class TransitionError(RuntimeError):
    pass


@dataclass
class WorkflowState:
    phase: Phase
    status: Status
    detail: str
    steps: int
    pause_requested: bool
    updated_at: str


class Workflow:
    def __init__(self, store: Store):
        self.store = store
        if not store.query("SELECT 1 FROM workflow WHERE id=1"):
            store.execute(
                "INSERT INTO workflow(id,phase,status,updated_at) VALUES(1,?,?,?)",
                (Phase.PROPOSAL_INGESTION, Status.ACTIVE, utcnow()),
            )

    @property
    def state(self) -> WorkflowState:
        r = self.store.query("SELECT * FROM workflow WHERE id=1")[0]
        return WorkflowState(
            Phase(r["phase"]), Status(r["status"]), r["detail"], r["steps"], bool(r["pause_requested"]), r["updated_at"]
        )

    def _set(self, phase: Phase, status: Status, detail: str = "") -> None:
        old = self.state
        self.store.execute(
            "UPDATE workflow SET phase=?, status=?, detail=?, updated_at=? WHERE id=1",
            (phase, status, detail, utcnow()),
        )
        self.store.log_event(
            "transition", from_phase=old.phase, from_status=old.status, to_phase=phase, to_status=status, detail=detail
        )

    def count_step(self) -> int:
        self.store.execute("UPDATE workflow SET steps = steps + 1 WHERE id=1")
        return self.state.steps

    # ---- phase run log (the checkpoint trail)
    def record_phase_run(
        self, phase: Phase, outcome: Outcome, message: str, outputs: dict, problems: list[str], started_at: str
    ) -> None:
        attempt = self.attempts(phase) + 1
        self.store.execute(
            "INSERT INTO phase_runs(phase,attempt,outcome,message,outputs,problems,started_at,finished_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                phase,
                attempt,
                outcome,
                message,
                json.dumps(outputs, default=str),
                json.dumps(problems),
                started_at,
                utcnow(),
            ),
        )

    def attempts(self, phase: Phase) -> int:
        return self.store.query("SELECT COUNT(*) AS n FROM phase_runs WHERE phase=?", (phase,))[0]["n"]

    def last_run(self, phase: Phase) -> dict | None:
        rows = self.store.query("SELECT * FROM phase_runs WHERE phase=? ORDER BY id DESC LIMIT 1", (phase,))
        return dict(rows[0]) if rows else None

    def phase_validated(self, phase: Phase) -> bool:
        run = self.last_run(phase)
        return bool(run) and run["outcome"] in (Outcome.DONE, Outcome.LOOP) and json.loads(run["problems"]) == []

    # ---- transitions
    def apply(self, outcome: Outcome, message: str = "") -> WorkflowState:
        """Translate a recorded, validated phase outcome into a state transition."""
        s = self.state
        if s.status != Status.ACTIVE:
            raise TransitionError(f"cannot apply an outcome while status is {s.status}")
        if outcome in (Outcome.DONE, Outcome.LOOP):
            if not self.phase_validated(s.phase):
                raise TransitionError(f"{s.phase} has no validated run; refusing to advance")
            if outcome == Outcome.LOOP:
                target = Phase.EXPERIMENT_EXECUTION
            else:
                target = next_phase(s.phase)
            if target is None:
                self._set(s.phase, Status.COMPLETED, message)
                return self.state
            if target not in ALLOWED_PHASE_MOVES.get(s.phase, set()):
                raise TransitionError(f"illegal phase move {s.phase} -> {target}")
            self._set(target, Status.ACTIVE, message)
        else:
            status = {
                Outcome.NEEDS_APPROVAL: Status.WAITING_FOR_APPROVAL,
                Outcome.BLOCKED: Status.BLOCKED,
                Outcome.FAILED: Status.FAILED,
                Outcome.BUDGET_EXHAUSTED: Status.BUDGET_EXHAUSTED,
                Outcome.PAUSED: Status.PAUSED,
            }[outcome]
            self._set(s.phase, status, message)
        return self.state

    def request_pause(self) -> None:
        self.store.execute("UPDATE workflow SET pause_requested=1 WHERE id=1")
        self.store.log_event("human_intervention", action="pause_requested")

    def clear_pause(self) -> None:
        self.store.execute("UPDATE workflow SET pause_requested=0 WHERE id=1")

    def pause_now(self, reason: str = "paused by user") -> None:
        s = self.state
        if s.status == Status.ACTIVE:
            self._set(s.phase, Status.PAUSED, reason)
        self.clear_pause()

    def resume(self) -> WorkflowState:
        s = self.state
        if s.status == Status.COMPLETED:
            raise TransitionError("project is COMPLETED")
        if s.status in RESUMABLE:
            self._set(s.phase, Status.ACTIVE, f"resumed from {s.status}")
            self.store.log_event("human_intervention", action="resume", from_status=s.status)
        self.clear_pause()
        return self.state
