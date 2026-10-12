"""DATA_DISCOVERY and DATA_FEASIBILITY_REVIEW."""

from __future__ import annotations

import json

from ..data.discovery import HuggingFaceSource, declared_candidates, local_candidate
from ..data.feasibility import decide, render_markdown
from ..data.profile import leakage_checks, profile_dataset
from ..data.splits import make_split
from ..models import (
    DatasetCandidate,
    DatasetProfile,
    Epistemic,
    Evidence,
    FeasibilityDecision,
    stable_hash,
    utcnow,
)
from ..workflow.states import Outcome, Phase
from .base import Context, PhaseHandler, PhaseResult


class DataDiscovery(PhaseHandler):
    phase = Phase.DATA_DISCOVERY
    inputs = "Research specification; project adapter (if present); allowed discovery sources"
    outputs = ("dataset_candidates",)
    completion = "dataset_candidates.json lists every candidate with verified vs. claimed fields and evidence"
    failure_states = "Never fabricates a candidate. A missing adapter is recorded, and the next phase blocks."

    def run(self, ctx: Context) -> PhaseResult:
        spec = ctx.spec()
        candidates: list[DatasetCandidate] = []
        notes: list[str] = []
        profile: DatasetProfile | None = None
        if ctx.has_adapter():
            ds = ctx.dataset()
            profile = profile_dataset(ds)
            candidates.append(local_candidate(ds, profile))
            ctx.store.put_record("dataset_profile", "current", profile.model_dump(mode="json"))
            ctx.memory.add_once(
                "dataset", Epistemic.VERIFIED,
                f"Dataset '{profile.name}' ({profile.version}): {profile.num_examples} rows, {profile.num_labeled} labelled "
                f"({profile.label_coverage:.1%}), {profile.num_gold} gold, {profile.exact_duplicates} exact duplicates.",
                evidence=[Evidence(kind="computed", ref=f"fingerprint:{profile.fingerprint}")], source="data_discovery",
            )  # fmt: skip
        else:
            notes.append(f"No project adapter at {ctx.cfg.adapter}: no dataset could be loaded or inspected.")
        candidates += declared_candidates(spec, {c.name for c in candidates})

        if "huggingface" in ctx.cfg.network.allowed_sources:
            hf = HuggingFaceSource(ctx.http)
            for name in spec.candidate_datasets[:3]:
                try:
                    candidates += hf.search(name[:80], limit=3)
                    ctx.store.log_event("tool_call", tool="datasets:huggingface", ok=True, query=name[:80])
                except Exception as e:  # noqa: BLE001
                    notes.append(f"Hugging Face search failed for '{name[:60]}': {type(e).__name__}: {e}")
                    ctx.store.log_event("tool_failure", tool="datasets:huggingface", error=str(e)[:300])
        else:
            notes.append(
                "Hugging Face search not enabled (add 'huggingface' to network.allowed_sources). Kaggle and Papers with Code connectors are not implemented."
            )

        for c in candidates:
            ctx.store.put_record("dataset_candidate", f"{c.source}:{c.name}", c.model_dump(mode="json"))
        ctx.ws.artifact("dataset_candidates").write_text(json.dumps(
            {"generated_at": utcnow(), "notes": notes, "inspected_profile": profile.model_dump(mode="json") if profile else None,
             "candidates": [c.model_dump(mode="json") for c in candidates]}, indent=2))  # fmt: skip
        ctx.store.put_record("discovery_notes", "current", notes)
        inspected = sum(c.accessible for c in candidates)
        return PhaseResult(
            Outcome.DONE,
            f"{len(candidates)} candidate(s), {inspected} loaded and inspected.",
            {"candidates": len(candidates), "inspected": inspected},
        )


class DataFeasibility(PhaseHandler):
    phase = Phase.DATA_FEASIBILITY_REVIEW
    inputs = "Dataset candidates and the verified profile; the split the adapter plans to use"
    outputs = ("data_feasibility",)
    completion = (
        "A decision (FEASIBLE / FEASIBLE_WITH_MODIFICATIONS / NEEDS_ANNOTATION / BLOCKED) with reasoning and next steps"
    )
    approval = "FEASIBLE_WITH_MODIFICATIONS requires approval before design continues"
    failure_states = "BLOCKED on BLOCKED or NEEDS_ANNOTATION; the workflow cannot be forced past it"

    def run(self, ctx: Context) -> PhaseResult:
        candidates = [DatasetCandidate.model_validate(c) for c in ctx.store.list_records("dataset_candidate").values()]
        prof = ctx.store.get_record("dataset_profile", "current")
        profile = DatasetProfile.model_validate(prof) if prof else None
        leakage, n_val, n_test = [], 0, 0
        if profile is not None:
            ds, spec = ctx.dataset(), ctx.adapter().split_spec()
            split = make_split(ds, spec)
            n_val, n_test = len(split.val), len(split.test)
            leakage = leakage_checks(ds, split, spec)
        report = decide(profile, candidates, leakage, n_val, n_test, ctx.cfg.min_eval_examples)
        ctx.store.put_record("feasibility", "current", report.model_dump(mode="json"))
        ctx.ws.artifact("data_feasibility").write_text(render_markdown(report, candidates, ctx.reasoner.mode))
        ev = [Evidence(kind="artifact", ref="datasets/data_feasibility.md")]
        ctx.memory.add_once(
            "dataset",
            Epistemic.VERIFIED,
            f"Feasibility decision {report.decision.value}; performance claims {'permitted' if report.performance_claims_allowed else 'blocked'}. "
            + " ".join(report.reasoning[:2]),
            evidence=ev,
            source="data_feasibility",
        )
        for f in leakage:
            if f.severity in ("critical", "warning"):
                ctx.memory.add_once(
                    "dataset",
                    Epistemic.VERIFIED,
                    f"Leakage check {f.check}: {f.severity} - {f.detail}",
                    evidence=ev,
                    source="data_feasibility",
                )

        D = FeasibilityDecision
        if report.decision in (D.BLOCKED, D.NEEDS_ANNOTATION):
            return PhaseResult(
                Outcome.BLOCKED,
                f"Data feasibility: {report.decision.value}. See datasets/data_feasibility.md for the plan; fix the data (or the question), then `resume`.",
            )
        if report.decision == D.FEASIBLE_WITH_MODIFICATIONS:
            key = f"feasibility:{stable_hash([report.dataset_fingerprint, report.reasoning])}"
            status = ctx.require_approval(
                "data_modifications",
                key,
                self.phase,
                "Data is feasible only with modifications: " + report.reasoning[0],
                {"reasoning": report.reasoning, "next_steps": report.next_steps},
            )
            if status == "pending":
                return PhaseResult(
                    Outcome.NEEDS_APPROVAL, "Feasible with modifications - approval required to proceed on these terms."
                )
            if status == "rejected":
                return PhaseResult(
                    Outcome.BLOCKED,
                    "Data modifications were rejected. Change the data or the research question, then resume.",
                )
            ctx.memory.add_once(
                "dataset",
                Epistemic.DECISION,
                "User accepted proceeding with the data modifications in data_feasibility.md.",
                source="approval",
            )
        return PhaseResult(
            Outcome.DONE, f"Data feasibility: {report.decision.value}.", {"decision": report.decision.value}
        )
