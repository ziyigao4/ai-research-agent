"""Phase handler registry: exactly one handler per workflow phase."""

from ..workflow.states import Phase
from .base import Context, PhaseHandler, PhaseResult
from .data import DataDiscovery, DataFeasibility
from .design import BaselineImplementation, ResearchDesign
from .experiments import ExperimentAnalysis, ExperimentExecution, ResearchIteration
from .final import FinalReport
from .proposal import LiteratureReview, ProposalIngestion

HANDLERS: dict[Phase, PhaseHandler] = {
    h.phase: h
    for h in (
        ProposalIngestion(),
        LiteratureReview(),
        DataDiscovery(),
        DataFeasibility(),
        ResearchDesign(),
        BaselineImplementation(),
        ExperimentExecution(),
        ExperimentAnalysis(),
        ResearchIteration(),
        FinalReport(),
    )  # fmt: skip
}

__all__ = ["HANDLERS", "Context", "PhaseHandler", "PhaseResult"]
