"""PROPOSAL_INGESTION and LITERATURE_REVIEW."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from ..ingestion.loaders import IngestionError, load_document
from ..literature.sources import build_sources, merge_papers
from ..models import Epistemic, Evidence, Paper, PaperAnalysis, ResearchGap, stable_hash
from ..workflow.states import Outcome, Phase
from .base import Context, PhaseHandler, PhaseResult

DOC_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".pdf"}
REPO_SUMMARY = "repo_summary.txt"
MAX_ANALYSED_PAPERS = 15


class ProposalIngestion(PhaseHandler):
    phase = Phase.PROPOSAL_INGESTION
    inputs = "Proposal documents in proposal/ (Markdown, text, PDF) and/or a repository summary"
    outputs = ("research_spec",)
    completion = "research_spec.yaml exists and contains a research question"
    approval = "only if the specification contains provisional assumptions marked needs_approval"
    failure_states = "BLOCKED if no proposal or no identifiable research question; FAILED on unreadable input"

    def _documents(self, ctx: Context) -> list[Path]:
        d = ctx.ws.path("proposal")
        return sorted(f for f in d.iterdir() if f.suffix.lower() in DOC_SUFFIXES and f.name != REPO_SUMMARY)

    def run(self, ctx: Context) -> PhaseResult:
        docs = self._documents(ctx)
        repo_file = ctx.ws.path("proposal", REPO_SUMMARY)
        repo_summary = repo_file.read_text() if repo_file.exists() else ""
        if not docs and not repo_summary:
            return PhaseResult(
                Outcome.BLOCKED, "No proposal found. Run: research-agent ingest PROJECT path/to/proposal.(md|txt|pdf)"
            )
        try:
            text = "\n\n".join(load_document(f) for f in docs) or repo_summary
        except IngestionError as e:
            return PhaseResult(Outcome.BLOCKED, str(e))

        spec = ctx.reasoner.extract_spec(text, repo_summary)
        spec.source_files = [f.name for f in docs] + ([REPO_SUMMARY] if repo_summary else [])
        spec.extraction_mode = ctx.reasoner.mode
        ctx.store.put_record("spec", "current", spec.model_dump(mode="json"))
        header = (
            "# Research specification. Extracted from the proposal; uncertain items are listed under\n"
            "# ambiguities / unresolved_questions / provisional_assumptions - they are NOT established facts.\n"
        )
        ctx.ws.artifact("research_spec").write_text(
            header + yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
        )

        if not spec.research_question.strip():
            return PhaseResult(
                Outcome.BLOCKED,
                "No research question could be identified. Add a 'Research Question' section to the proposal and re-run ingest.",
            )

        ev = [Evidence(kind="file", ref=f"proposal/{n}") for n in spec.source_files]
        ctx.memory.add_once(
            "project",
            Epistemic.DECISION,
            f"Research question (from proposal): {spec.research_question}",
            evidence=ev,
            source="proposal",
        )
        for h in spec.hypotheses:
            ctx.memory.add_once("project", Epistemic.HYPOTHESIS, h, source="proposal")
        for a in spec.provisional_assumptions:
            ctx.memory.add_once(
                "project", Epistemic.ASSUMPTION, f"{a.text} (rationale: {a.rationale})", source=spec.extraction_mode
            )

        gated = [a for a in spec.provisional_assumptions if a.needs_approval]
        if gated:
            status = ctx.require_approval(
                "assumptions", f"assumptions:{stable_hash([a.text for a in gated])}", self.phase,
                f"{len(gated)} provisional assumption(s) need your decision", {"assumptions": [a.model_dump() for a in gated]},
            )  # fmt: skip
            if status == "pending":
                return PhaseResult(Outcome.NEEDS_APPROVAL, "Provisional assumptions await approval.")
            if status == "rejected":
                return PhaseResult(
                    Outcome.BLOCKED, "Provisional assumptions were rejected. Clarify the proposal and re-run ingest."
                )
            ctx.memory.add_once(
                "project",
                Epistemic.DECISION,
                "User approved the provisional assumptions in research_spec.yaml.",
                source="approval",
            )
        msg = f"Specification extracted ({spec.extraction_mode}); {len(spec.unresolved_questions)} unresolved question(s)."
        return PhaseResult(Outcome.DONE, msg, {"unresolved": len(spec.unresolved_questions)})

    def validate(self, ctx: Context, result: PhaseResult) -> list[str]:
        problems = super().validate(ctx, result)
        spec = ctx.spec()
        if not spec or not spec.research_question.strip():
            problems.append("specification has no research question")
        return problems


class LiteratureReview(PhaseHandler):
    phase = Phase.LITERATURE_REVIEW
    inputs = "Research specification; network.allowed_sources and network.local_paper_dirs from project.yaml"
    outputs = ("literature_review", "literature_matrix")
    completion = (
        "Review and matrix written. With no retrieval source configured this is stated explicitly, with zero papers."
    )
    failure_states = "Individual source failures are logged and reported; the phase fails only if writing outputs fails"

    def run(self, ctx: Context) -> PhaseResult:
        spec = ctx.spec()
        net = ctx.cfg.network
        local_dirs = [(ctx.ws.dir / d) if not Path(d).is_absolute() else Path(d) for d in net.local_paper_dirs]
        sources, notes = build_sources(net.allowed_sources, local_dirs, ctx.http)
        queries: list[str] = []
        found: list[Paper] = []
        failures: list[str] = []
        if sources:
            queries = ctx.reasoner.literature_queries(spec)
            for src in sources:
                for q in queries:
                    try:
                        found += src.search(q, net.max_results_per_query)
                        ctx.store.log_event("tool_call", tool=f"literature:{src.name}", ok=True, query=q)
                    except Exception as e:  # noqa: BLE001 - one source failing must not sink the review
                        failures.append(f"{src.name} / '{q}': {type(e).__name__}: {e}")
                        ctx.store.log_event("tool_failure", tool=f"literature:{src.name}", query=q, error=str(e)[:300])
        papers = sorted(merge_papers(found), key=lambda p: (-(p.year or 0), p.title))
        analyses: dict[str, PaperAnalysis] = {}
        for p in papers:
            ctx.store.put_record("paper", p.key, p.model_dump(mode="json"))
        for p in papers[:MAX_ANALYSED_PAPERS]:
            cached = ctx.store.get_record("paper_analysis", p.key)
            a = PaperAnalysis.model_validate(cached) if cached else ctx.reasoner.analyze_paper(spec, p)
            if a:
                analyses[p.key] = a
                ctx.store.put_record("paper_analysis", p.key, a.model_dump(mode="json"))
        gaps = ctx.reasoner.research_gaps(spec, papers)
        ctx.store.put_record("gaps", "current", [g.model_dump(mode="json") for g in gaps])

        self._write_matrix(ctx, papers, analyses)
        ctx.ws.artifact("literature_review").write_text(
            self._render(ctx, [s.name for s in sources], queries, papers, analyses, gaps, failures + notes)
        )
        if papers:
            ctx.memory.add_once(
                "literature", Epistemic.VERIFIED,
                f"Retrieved {len(papers)} unique papers from {sorted({s for p in papers for s in p.sources})} using {len(queries)} queries.",
                evidence=[Evidence(kind="artifact", ref="literature/literature_matrix.csv")], source="literature_review",
            )  # fmt: skip
        for g in gaps:
            ctx.memory.add_once(
                "literature",
                Epistemic.HYPOTHESIS,
                f"Possible research gap: {g.statement} (papers: {', '.join(g.supporting_paper_keys) or 'none cited'})",
                source=ctx.reasoner.mode,
            )
        if not sources:
            return PhaseResult(
                Outcome.DONE,
                "No literature retrieval source is configured; review records that explicitly (0 papers).",
                {"papers": 0},
            )
        return PhaseResult(
            Outcome.DONE,
            f"{len(papers)} papers from {len(sources)} source(s); {len(failures)} retrieval failure(s).",
            {"papers": len(papers)},
        )

    @staticmethod
    def _write_matrix(ctx: Context, papers: list[Paper], analyses: dict[str, PaperAnalysis]) -> None:
        cols = ["key", "title", "authors", "year", "venue", "doi", "arxiv_id", "url", "retrieved_from", "retrieved_at",
                "research_question", "methodology", "datasets", "metrics", "limitations", "interpretation_source"]  # fmt: skip
        with ctx.ws.artifact("literature_matrix").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for p in papers:
                a = analyses.get(p.key)
                interp = (
                    [
                        a.research_question,
                        a.methodology,
                        "; ".join(a.datasets),
                        "; ".join(a.metrics),
                        a.limitations,
                        f"LLM reading of abstract ({ctx.reasoner.mode}); unverified",
                    ]
                    if a
                    else ["", "", "", "", "", "not analysed"]
                )
                w.writerow(
                    [
                        p.key,
                        p.title,
                        "; ".join(p.authors[:8]),
                        p.year or "",
                        p.venue,
                        p.doi or "",
                        p.arxiv_id or "",
                        p.url,
                        "; ".join(p.sources),
                        p.retrieved_at,
                        *interp,
                    ]
                )

    @staticmethod
    def _render(
        ctx: Context,
        sources: list[str],
        queries: list[str],
        papers: list[Paper],
        analyses: dict[str, PaperAnalysis],
        gaps: list[ResearchGap],
        problems: list[str],
    ) -> str:
        L = ["# Literature Review", ""]
        if not sources:
            L += [
                "**No literature retrieval source is configured for this project, so no papers were retrieved.**", "",
                "This review deliberately contains no references: none were looked up, and none are invented.", "",
                "To enable retrieval, edit `project.yaml`:", "",
                "```yaml", "network:", "  allowed_sources: [arxiv, semantic_scholar, crossref]   # each is an explicit opt-in",
                "  local_paper_dirs: [literature/papers]                 # your own PDFs", "```", "",
                "then run `research-agent literature PROJECT`.", "",
            ]  # fmt: skip
            return "\n".join(L)
        L += ["## Retrieval", f"- Sources queried: {', '.join(sources)}", "- Queries: " + "; ".join(f"`{q}`" for q in queries),
              f"- Unique papers after deduplication (DOI / arXiv id / title): {len(papers)}",
              f"- HTTP: {ctx.http.network_calls} network call(s), {ctx.http.cache_hits} served from cache"]  # fmt: skip
        L += [f"- Problem: {p}" for p in problems]
        L += ["", "## Retrieved papers (verified metadata from the sources above)", ""]
        L += [
            f"- **{p.title}** ({p.year or 'n.d.'}) - {', '.join(p.authors[:4])}{' et al.' if len(p.authors) > 4 else ''}. `{p.key}` {p.url} [via {', '.join(p.sources)}]"
            for p in papers
        ] or ["- none"]
        L += ["", "## Interpretations", ""]
        if analyses:
            L += [
                f"_Generated by {ctx.reasoner.mode} from titles and abstracts only. These are interpretations, not verified findings; check the full text before relying on them._",
                "",
            ]
            for p in papers:
                if a := analyses.get(p.key):
                    L += [f"### {p.title}", f"- Question: {a.research_question or 'not stated in abstract'}", f"- Method: {a.methodology or 'not stated in abstract'}",
                          f"- Datasets: {', '.join(a.datasets) or 'not stated in abstract'}", f"- Metrics: {', '.join(a.metrics) or 'not stated in abstract'}",
                          f"- Limitations: {a.limitations or 'not stated in abstract'}", f"- Candidate baselines: {', '.join(a.candidate_baselines) or 'none identified'}", ""]  # fmt: skip
        else:
            L += [
                "No interpretation was generated (no LLM configured, or no abstracts available). See `literature_matrix.csv` for metadata.",
                "",
            ]
        L += ["## Candidate research gaps (hypotheses - not established novelty)", ""]
        L += [
            f"- {g.statement} _(based on: {', '.join(g.supporting_paper_keys) or 'no specific paper'})_" for g in gaps
        ] or ["- none generated"]
        L += [
            "",
            f"A gap here means 'not found among the {len(papers)} retrieved papers', which is weak evidence of absence.",
            "",
        ]
        return "\n".join(L)
