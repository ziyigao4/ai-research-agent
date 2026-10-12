"""Workflow phases, statuses and the legal transitions between them."""

from __future__ import annotations

from enum import StrEnum


class Phase(StrEnum):
    PROPOSAL_INGESTION = "PROPOSAL_INGESTION"
    LITERATURE_REVIEW = "LITERATURE_REVIEW"
    DATA_DISCOVERY = "DATA_DISCOVERY"
    DATA_FEASIBILITY_REVIEW = "DATA_FEASIBILITY_REVIEW"
    RESEARCH_DESIGN = "RESEARCH_DESIGN"
    BASELINE_IMPLEMENTATION = "BASELINE_IMPLEMENTATION"
    EXPERIMENT_EXECUTION = "EXPERIMENT_EXECUTION"
    EXPERIMENT_ANALYSIS = "EXPERIMENT_ANALYSIS"
    RESEARCH_ITERATION = "RESEARCH_ITERATION"
    FINAL_REPORT = "FINAL_REPORT"


PHASE_ORDER = list(Phase)


class Status(StrEnum):
    ACTIVE = "ACTIVE"  # the current phase is ready to run (or was interrupted mid-run)
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class Outcome(StrEnum):
    """What a phase handler reports back. The state machine, not the handler, decides the transition."""

    DONE = "DONE"
    LOOP = "LOOP"  # RESEARCH_ITERATION only: go back to EXPERIMENT_EXECUTION
    NEEDS_APPROVAL = "NEEDS_APPROVAL"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    PAUSED = "PAUSED"


def next_phase(phase: Phase) -> Phase | None:
    i = PHASE_ORDER.index(phase)
    return PHASE_ORDER[i + 1] if i + 1 < len(PHASE_ORDER) else None


# The only phase changes that can ever happen.
ALLOWED_PHASE_MOVES: dict[Phase, set[Phase]] = {p: {n} for p in PHASE_ORDER if (n := next_phase(p))}
ALLOWED_PHASE_MOVES[Phase.RESEARCH_ITERATION].add(Phase.EXPERIMENT_EXECUTION)

# Statuses a human-driven `resume` may reactivate.
RESUMABLE = {Status.PAUSED, Status.FAILED, Status.BLOCKED, Status.BUDGET_EXHAUSTED, Status.WAITING_FOR_APPROVAL}
