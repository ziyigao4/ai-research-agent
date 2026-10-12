"""Structured schemas shared across the platform.

Every interface between the LLM, deterministic code and storage is one of these
Pydantic models. LLM output is only ever accepted after validating against them.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def stable_hash(obj: Any, length: int = 12) -> str:
    """Deterministic hash of any JSON-serialisable object."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:length]


# --------------------------------------------------------------------------- epistemics


class Epistemic(StrEnum):
    """How much we are entitled to believe a statement. Never upgraded implicitly."""

    VERIFIED = "verified_observation"
    HYPOTHESIS = "hypothesis"
    REJECTED = "rejected_hypothesis"
    UNVERIFIED = "unverified_claim"
    DECISION = "decision"
    ASSUMPTION = "assumption"


class Evidence(BaseModel):
    kind: Literal["url", "file", "experiment", "artifact", "computed", "user"]
    ref: str
    excerpt: str = ""
    retrieved_at: str = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- proposal


class ProvisionalAssumption(BaseModel):
    text: str
    rationale: str = ""
    needs_approval: bool = False


class ResearchSpecification(BaseModel):
    title: str = ""
    research_question: str = ""
    motivation: str = ""
    hypotheses: list[str] = Field(default_factory=list)
    contributions: list[str] = Field(default_factory=list)
    domain: str = ""
    candidate_datasets: list[str] = Field(default_factory=list)
    candidate_models: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    compute_requirements: str = ""
    deliverables: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    provisional_assumptions: list[ProvisionalAssumption] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    # provenance (filled by deterministic code, never by the LLM)
    source_files: list[str] = Field(default_factory=list)
    extraction_mode: str = ""
    extracted_at: str = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- literature


class Paper(BaseModel):
    key: str  # canonical dedup key: doi:..., arxiv:..., or title-hash
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    url: str = ""
    venue: str = ""
    sources: list[str] = Field(default_factory=list)  # which retrievers returned it
    queries: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=utcnow)


class PaperAnalysis(BaseModel):
    """LLM reading of a paper's *abstract/metadata*. Always an interpretation, not a verified finding."""

    research_question: str = ""
    methodology: str = ""
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    limitations: str = ""
    candidate_baselines: list[str] = Field(default_factory=list)
    relevance: str = ""


class ResearchGap(BaseModel):
    statement: str
    supporting_paper_keys: list[str] = Field(default_factory=list)
    status: Epistemic = Epistemic.HYPOTHESIS  # gaps are hypotheses, never proven novelty


class ResearchGaps(BaseModel):
    gaps: list[ResearchGap] = Field(default_factory=list)


class Queries(BaseModel):
    queries: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- datasets


class LabelProvenance(StrEnum):
    GOLD = "gold"  # independently verified ground truth
    WEAK = "weak"
    PSEUDO = "pseudo"
    SYNTHETIC = "synthetic"
    NONE = "none"


class DatasetCandidate(BaseModel):
    name: str
    source: str  # which discovery source produced it
    source_url: str = ""
    version: str = ""
    modality: str = ""
    num_examples: int | None = None
    label_availability: str = "unknown"
    annotation_granularity: str = "unknown"
    metadata_available: list[str] = Field(default_factory=list)
    geographic_coverage: str = "unknown"
    temporal_coverage: str = "unknown"
    access_restrictions: str = "unknown"
    license: str = "unknown"
    download_requirements: str = "unknown"
    download_size_mb: float | None = None
    known_limitations: list[str] = Field(default_factory=list)
    verified_fields: list[str] = Field(default_factory=list)  # fields backed by inspection
    evidence: list[Evidence] = Field(default_factory=list)
    accessible: bool = False  # data actually loaded and inspected by this system


class LeakageFinding(BaseModel):
    check: str
    severity: Literal["ok", "info", "warning", "critical", "not_applicable"]
    detail: str
    count: int = 0


class DatasetProfile(BaseModel):
    name: str
    version: str
    fingerprint: str
    num_examples: int
    num_features: int
    num_labeled: int
    label_coverage: float
    num_gold: int
    provenance_counts: dict[str, int] = Field(default_factory=dict)
    class_counts: dict[str, int] = Field(default_factory=dict)
    exact_duplicates: int = 0
    near_duplicates: int = 0
    has_groups: bool = False
    has_timestamps: bool = False
    has_coords: bool = False
    metadata_columns: list[str] = Field(default_factory=list)
    storage_mb: float = 0.0
    notes: list[str] = Field(default_factory=list)


class FeasibilityDecision(StrEnum):
    FEASIBLE = "FEASIBLE"
    FEASIBLE_WITH_MODIFICATIONS = "FEASIBLE_WITH_MODIFICATIONS"
    NEEDS_ANNOTATION = "NEEDS_ANNOTATION"
    BLOCKED = "BLOCKED"


class StrategyAssessment(BaseModel):
    family: str
    strategy: str
    applicable: bool
    applicability_reason: str
    scientific_validity: str
    label_noise: str
    bias: str
    fp_fn_risk: str
    compute_cost: str
    implementation_difficulty: str
    evaluation_feasibility: str
    leakage_risk: str
    recommended_rank: int | None = None


class FeasibilityQuestion(BaseModel):
    question: str
    answer: str
    evidence: str


class FeasibilityReport(BaseModel):
    decision: FeasibilityDecision
    reasoning: list[str]
    next_steps: list[str]
    performance_claims_allowed: bool
    questions: list[FeasibilityQuestion] = Field(default_factory=list)
    strategies: list[StrategyAssessment] = Field(default_factory=list)
    leakage: list[LeakageFinding] = Field(default_factory=list)
    dataset: str = ""
    dataset_fingerprint: str = ""
    recommend_changing_question: bool = False


# --------------------------------------------------------------------------- methodology


class Risk(BaseModel):
    risk: str
    likelihood: Literal["low", "medium", "high"] = "medium"
    impact: Literal["low", "medium", "high"] = "medium"
    mitigation: str = ""


class PlannedConfig(BaseModel):
    name: str
    params: dict[str, Any]
    purpose: Literal["baseline", "candidate", "ablation"] = "candidate"
    rationale: str = ""


class PlanNarrative(BaseModel):
    """The parts of a research plan an LLM may write. Everything else is deterministic."""

    hypotheses: list[str] = Field(default_factory=list)
    methodology: str = ""
    architecture_choices: str = ""
    training_objectives: str = ""
    ablations: list[str] = Field(default_factory=list)
    robustness_checks: list[str] = Field(default_factory=list)
    risks: list[Risk] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    hypotheses: list[str]
    dataset_plan: str
    baselines: list[PlannedConfig]
    methodology: str
    architecture_choices: str
    training_objectives: str
    primary_metric: str
    higher_is_better: bool
    metrics: list[str]
    ablations: list[str]
    robustness_checks: list[str]
    statistical_plan: str
    seeds: list[int]
    split: dict[str, Any]
    search_space: dict[str, list[Any]]
    stages: dict[str, str]  # exploratory / model_selection / confirmatory definitions
    budget: dict[str, Any]
    risks: list[Risk]
    scientific_constraints: list[str]
    performance_claims_allowed: bool
    generated_by: str
    plan_hash: str = ""


# --------------------------------------------------------------------------- experiments


class ResourceLimits(BaseModel):
    timeout_s: int = 600
    memory_mb: int = 4096
    cpu_s: int | None = None
    gpu: bool = False


class ResourceEstimate(BaseModel):
    wall_seconds: float = 60.0
    gpu_hours: float = 0.0
    memory_mb: int = 1024
    storage_mb: float = 10.0


class ExperimentSpec(BaseModel):
    """Immutable description of one run. Stored once; never updated."""

    model_config = ConfigDict(frozen=True)

    project_id: str
    experiment_id: str
    hypothesis: str
    parent_experiment: str | None = None
    git_commit: str = ""
    code_fingerprint: str = ""
    dataset_version: str = ""
    dataset_fingerprint: str = ""
    config_name: str = ""
    model_cfg: dict[str, Any] = Field(default_factory=dict)
    training_cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    split: dict[str, Any] = Field(default_factory=dict)
    evaluation_protocol: Literal["exploratory", "model_selection", "confirmatory"] = "model_selection"
    purpose: Literal["baseline", "candidate", "ablation", "confirmatory"] = "candidate"
    proposed_by: str = "plan"
    resource_limits: ResourceLimits = Field(default_factory=ResourceLimits)
    expected_artifacts: list[str] = Field(default_factory=lambda: ["result.json", "stdout.log"])

    @property
    def config_hash(self) -> str:
        return stable_hash({"m": self.model_cfg, "t": self.training_cfg})


class RunResult(BaseModel):
    experiment_id: str
    attempt: int
    status: Literal["completed", "failed", "timeout", "cancelled", "interrupted", "skipped"]
    metrics: dict[str, dict[str, float]] = Field(default_factory=dict)  # split -> metric -> value
    error: str = ""
    runtime_s: float = 0.0
    cpu_s: float = 0.0
    max_rss_mb: float = 0.0
    mlflow_run_id: str = ""
    artifact_dir: str = ""
    dataset_fingerprint: str = ""
    split_fingerprint: str = ""
    info: dict[str, Any] = Field(default_factory=dict)


class ExperimentProposal(BaseModel):
    params: dict[str, Any]
    hypothesis: str = ""
    rationale: str = ""


class Interpretation(BaseModel):
    """LLM commentary on verified numbers. Stored as hypotheses only."""

    likely_explanations: list[str] = Field(default_factory=list)
    missing_controls: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
