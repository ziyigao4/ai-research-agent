"""Per-project configuration (project.yaml). Every knob that affects cost or safety lives here."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: Literal["none", "openai", "anthropic"] = "none"  # "none" = heuristic mode, no API calls
    model: str = ""
    max_output_tokens: int = 4096
    # USD per million tokens. Left empty on purpose: prices change, so you set them. Unknown => cost "n/a".
    price_per_mtok_input: float | None = None
    price_per_mtok_output: float | None = None


class BudgetConfig(BaseModel):
    max_experiments: int = 12  # exploratory + model-selection runs (confirmatory runs are planned separately)
    max_compute_seconds: float = 3600.0
    max_gpu_hours: float = 0.0
    max_llm_tokens: int = 500_000
    max_llm_cost_usd: float = 5.0
    max_consecutive_failures: int = 3
    patience: int = 3  # configurations without improvement before "no meaningful progress"
    min_delta: float = 0.002
    max_workflow_steps: int = 200  # hard bound on orchestrator iterations


class ApprovalConfig(BaseModel):
    experiment_seconds_threshold: float = 300.0  # single run estimated above this needs approval
    download_mb_threshold: float = 200.0
    require_plan_approval: bool = True


class ExecutionConfig(BaseModel):
    executor: Literal["local", "docker", "inprocess"] = "local"
    docker_image: str = "research-agent-worker"  # build it from docker/Dockerfile
    python: str = ""  # interpreter for the local executor (e.g. an env that has torch); default: the platform's own
    timeout_s: int = 600
    memory_mb: int = 4096
    max_retries: int = 1
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])


class NetworkConfig(BaseModel):
    # Explicit opt-in list. A source not listed here is never contacted.
    allowed_sources: list[str] = Field(default_factory=list)  # arxiv, semantic_scholar, crossref, huggingface
    local_paper_dirs: list[str] = Field(default_factory=list)
    max_results_per_query: int = 8
    request_interval_s: float = 3.0


class CodePolicy(BaseModel):
    allowed_globs: list[str] = Field(default_factory=lambda: ["src/**", "configs/**", "tests/**"])
    protected_globs: list[str] = Field(
        default_factory=lambda: ["src/evaluation.py", "src/adapter.py", "datasets/raw/**"]
    )


class ProjectConfig(BaseModel):
    name: str
    adapter: str = "src/adapter.py:Adapter"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    approvals: ApprovalConfig = Field(default_factory=ApprovalConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    code: CodePolicy = Field(default_factory=CodePolicy)
    min_eval_examples: int = 50  # gold-labelled examples needed per evaluation split
    extra: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> ProjectConfig:
        return cls.model_validate(yaml.safe_load(path.read_text()) or {})

    def save(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
