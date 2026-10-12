"""Shared phase machinery: the run context and the PhaseHandler contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..adapters.base import DatasetBundle, ProjectAdapter, load_adapter
from ..approvals import ApprovalLog
from ..budget import Budget
from ..execution.executor import Executor, build_executor
from ..literature.sources import HttpClient, _urllib_fetch
from ..llm.base import LLMProvider, MeteredLLM
from ..llm.providers import build_provider
from ..memory.store import MemoryStore
from ..models import ResearchSpecification
from ..reasoner import HeuristicReasoner, LLMReasoner, Reasoner
from ..workflow.machine import Workflow
from ..workflow.states import Outcome, Phase
from ..workspace import Workspace


@dataclass
class PhaseResult:
    outcome: Outcome
    message: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)


class Context:
    """Everything a phase may touch. Built once per CLI invocation; all state lives in the project store."""

    def __init__(
        self,
        ws: Workspace,
        llm_provider: LLMProvider | None = None,
        http_fetch: Callable[[str], bytes] | None = None,
        executor: Executor | None = None,
        hooks: dict[str, Callable[..., None]] | None = None,
        auto_approve_by: str | None = None,
    ):
        self.ws = ws
        self.cfg = ws.config
        self.store = ws.store
        self.workflow = Workflow(self.store)
        self.approvals = ApprovalLog(self.store)
        self.budget = Budget(self.store, self.cfg.budget)
        self.memory = MemoryStore(self.store)
        provider = llm_provider or build_provider(self.cfg.llm)
        self.llm = MeteredLLM(provider, self.store, self.budget, self.cfg.llm) if provider else None
        self.reasoner: Reasoner = LLMReasoner(self.llm) if self.llm else HeuristicReasoner()
        self.http = HttpClient(
            ws.path("literature", "cache"), self.cfg.network.request_interval_s, http_fetch or _urllib_fetch
        )
        self.executor = executor or build_executor(
            self.cfg.execution.executor, self.cfg.execution.docker_image, self.cfg.execution.python
        )
        self.hooks = hooks or {}
        self.auto_approve_by = auto_approve_by
        self._adapter: ProjectAdapter | None = None
        self._dataset: DatasetBundle | None = None
        self._tracker = None

    # ---- lazy, cached project objects
    def adapter(self) -> ProjectAdapter:
        if self._adapter is None:
            self._adapter = load_adapter(self.ws.dir, self.cfg.adapter)
        return self._adapter

    def has_adapter(self) -> bool:
        return (self.ws.dir / self.cfg.adapter.partition(":")[0]).exists()

    def dataset(self) -> DatasetBundle:
        if self._dataset is None:
            self._dataset = self.adapter().load_dataset()
        return self._dataset

    @property
    def tracker(self):
        if self._tracker is None:
            from ..execution.tracking import MlflowTracker

            self._tracker = MlflowTracker(self.ws.path("artifacts"), self.ws.name)
        return self._tracker

    def spec(self) -> ResearchSpecification | None:
        data = self.store.get_record("spec", "current")
        return ResearchSpecification.model_validate(data) if data else None

    def require_approval(self, kind: str, key: str, phase: Phase, summary: str, details: dict | None = None) -> str:
        status = self.approvals.require(kind, key, phase.value, summary, details)
        if status == "pending" and self.auto_approve_by:
            pending = next(a for a in self.approvals.pending() if a["key"] == key)
            self.approvals.decide(
                pending["id"], True, by=self.auto_approve_by, note="auto-approved by explicit CLI flag"
            )
            status = "approved"
        return status


class PhaseHandler(ABC):
    phase: Phase
    inputs: str = ""
    outputs: tuple[str, ...] = ()  # artifact keys that must exist afterwards
    completion: str = ""
    approval: str = "none"
    failure_states: str = "FAILED on exception or failed validation"
    max_attempts: int = 2  # retry policy: automatic re-runs after FAILED

    def check_inputs(self, ctx: Context) -> list[str]:
        return []

    @abstractmethod
    def run(self, ctx: Context) -> PhaseResult: ...

    def validate(self, ctx: Context, result: PhaseResult) -> list[str]:
        problems = []
        for key in self.outputs:
            path = ctx.ws.artifact(key)
            if not path.exists() or path.stat().st_size == 0:
                problems.append(f"required artifact missing or empty: {path.relative_to(ctx.ws.dir)}")
        return problems
