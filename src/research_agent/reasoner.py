"""The 'judgment' interface: every place the system asks for an opinion goes through here.

Two implementations:
  * LLMReasoner      - prompts an LLM, validates the reply against a Pydantic schema.
  * HeuristicReasoner - deterministic rules, used when no LLM is configured. It never
    invents content: where judgment is needed and no rule applies, it returns nothing
    and the calling phase reports "not available without an LLM".

Callers treat both identically and ALWAYS re-validate what comes back (see phases/).
"""

from __future__ import annotations

import itertools
import json
import re
from abc import ABC, abstractmethod
from typing import Any

from .llm.base import UNTRUSTED_NOTICE, LLMError, MeteredLLM, untrusted
from .models import (
    ExperimentProposal,
    Interpretation,
    Paper,
    PaperAnalysis,
    PlanNarrative,
    Queries,
    ResearchGap,
    ResearchGaps,
    ResearchSpecification,
    Risk,
    stable_hash,
)

HONESTY = (
    "You are part of a research system with strict integrity rules. Never invent datasets, citations, numbers, "
    "results or findings. If the provided material does not state something, leave the field empty and add an "
    "entry to unresolved_questions (where available). Do not present uncertain statements as established facts."
)


class Reasoner(ABC):
    mode: str = "abstract"

    @abstractmethod
    def extract_spec(self, text: str, repo_summary: str) -> ResearchSpecification: ...
    @abstractmethod
    def literature_queries(self, spec: ResearchSpecification) -> list[str]: ...
    @abstractmethod
    def analyze_paper(self, spec: ResearchSpecification, paper: Paper) -> PaperAnalysis | None: ...
    @abstractmethod
    def research_gaps(self, spec: ResearchSpecification, papers: list[Paper]) -> list[ResearchGap]: ...
    @abstractmethod
    def plan_narrative(self, spec: ResearchSpecification, facts: dict[str, Any]) -> PlanNarrative: ...
    @abstractmethod
    def propose_experiment(
        self,
        history: list[dict[str, Any]],
        search_space: dict[str, list[Any]],
        tried: set[str],
        canonicalize,
        context: str = "",
    ) -> ExperimentProposal | None: ...
    @abstractmethod
    def interpret(self, facts: dict[str, Any]) -> Interpretation: ...


# =========================================================================== heuristic

SECTION_MAP: list[tuple[str, str]] = [
    ("open question", "open_questions"),
    ("research question", "research_question"),
    ("question", "research_question"),
    ("motivation", "motivation"),
    ("background", "motivation"),
    ("problem", "motivation"),
    ("introduction", "motivation"),
    ("abstract", "motivation"),
    ("hypothes", "hypotheses"),
    ("contribution", "contributions"),
    ("domain", "domain"),
    ("baseline", "baselines"),
    ("dataset", "candidate_datasets"),
    ("data", "candidate_datasets"),
    ("model", "candidate_models"),
    ("method", "candidate_models"),
    ("approach", "candidate_models"),
    ("metric", "metrics"),
    ("evaluation", "metrics"),
    ("compute", "compute_requirements"),
    ("budget", "compute_requirements"),
    ("resource", "compute_requirements"),
    ("deliverable", "deliverables"),
]
SCALAR_FIELDS = {"research_question", "motivation", "domain", "compute_requirements"}
HEDGES = re.compile(
    r"\b(may|might|possibly|perhaps|we expect|we believe|presumably|tbd|to be decided|unclear|not sure|assum\w+)\b",
    re.I,
)
REQUIRED_FOR_PLANNING = {
    "research_question": "What exactly is the research question?",
    "hypotheses": "No testable hypotheses are stated.",
    "candidate_datasets": "No dataset is named.",
    "metrics": "No evaluation metric is specified.",
    "baselines": "No baseline is specified.",
}
STOPWORDS = set(
    "a an the of for to in on and or with without does do is are can we how what which whether be by from as at "
    "that this it its than then into over under using use used when where why our their there more less most "
    "improve improves improved compared versus vs only".split()
)


NUMBERED_HEADING = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+([A-Z][A-Za-z ,/&-]{2,60})$")
BARE_HEADING = re.compile(r"^(Abstract|Introduction|References|Bibliography|Acknowledge?ments?)$")
QUESTION_SENTENCE = re.compile(
    r"^(we|this (project|paper|work|study|proposal))\s+(will\s+)?(investigate|ask|study|examine|explore|test|evaluate)s?\s+(whether|if|how|to what extent)\b",
    re.I,
)
HYPOTHESIS_SENTENCE = re.compile(r"\bhypothes(is|es|ize|ise)\b", re.I)
BASELINE_SENTENCE = re.compile(r"\bcompare (against|to|with)\b|\bbaselines?\b", re.I)


def split_sections(text: str) -> tuple[str, dict[str, str]]:
    """Return (title, {heading_lower: body}).

    Understands Markdown headings, 'Heading: text' lines, and paper-style numbered headings
    ('3 Dataset', '2.1 Related Work') as produced by PDF text extraction.
    """
    title, sections, current = "", {}, None
    preamble: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            if len(m.group(1)) == 1 and not title:
                title = m.group(2).strip()
                current = None
            else:
                current = m.group(2).strip().lower()
                sections.setdefault(current, "")
            continue
        m3 = NUMBERED_HEADING.match(line) or BARE_HEADING.match(line.strip())
        if m3:
            current = m3.group(1).strip().lower()
            sections.setdefault(current, "")
            continue
        m2 = re.match(r"^([A-Z][A-Za-z /&-]{2,40}):\s*(.*)$", line)
        if m2 and not line.startswith(("-", "*")) and any(k in m2.group(1).lower() for k, _ in SECTION_MAP):
            current = m2.group(1).strip().lower()
            sections[current] = m2.group(2) + "\n"
            continue
        if current is not None:
            sections[current] += line + "\n"
        elif line.strip():
            preamble.append(line.strip())
    if not title and preamble:
        # No Markdown title: use the first line, plus the second when the first visibly continues.
        title = preamble[0]
        if len(preamble) > 1 and re.search(r"\b(from|of|for|in|on|and|with|to|the|a|an|via|using)$", title):
            title += " " + preamble[1]
    return title, sections


def sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if x.strip()]


def bullets(body: str) -> list[str]:
    items = [
        re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", ln).strip()
        for ln in body.splitlines()
        if re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", ln)
    ]
    if items:
        return [i for i in items if i]
    paragraph = " ".join(body.split())
    return [paragraph] if paragraph else []


def finalize_spec(spec: ResearchSpecification) -> ResearchSpecification:
    """Deterministic post-processing applied to every spec, whoever produced it."""
    for field_name, question in REQUIRED_FOR_PLANNING.items():
        if not getattr(spec, field_name) and question not in spec.unresolved_questions:
            spec.unresolved_questions.append(question)
    for q in spec.open_questions:
        if q not in spec.unresolved_questions:
            spec.unresolved_questions.append(q)
    return spec


class HeuristicReasoner(Reasoner):
    mode = "heuristic"

    def extract_spec(self, text: str, repo_summary: str) -> ResearchSpecification:
        title, sections = split_sections(text)
        data: dict[str, Any] = {"title": title}
        for heading, body in sections.items():
            field_name = next((f for key, f in SECTION_MAP if key in heading), None)
            if not field_name or not body.strip():
                continue
            if field_name in SCALAR_FIELDS:
                data.setdefault(field_name, " ".join(body.split()))
            else:
                data.setdefault(field_name, [])
                data[field_name] += [b for b in bullets(body) if b not in data[field_name]]
        spec = ResearchSpecification(**data)
        # Papers rarely have a "Research Question" heading. Fall back to sentences that state one
        # explicitly; these are quoted verbatim, never paraphrased. If none exists we do not guess.
        all_sentences = [x for x in sentences(text) if len(x) < 600]
        if not spec.research_question:
            stated = [x for x in all_sentences if QUESTION_SENTENCE.match(x)]
            stated += [x for x in sentences(spec.motivation) if x.endswith("?")]
            if stated:
                spec.research_question = stated[0]
        if not spec.hypotheses:
            spec.hypotheses = [x for x in all_sentences if HYPOTHESIS_SENTENCE.search(x)][:5]
        if not spec.baselines:
            spec.baselines = [x for x in all_sentences if BASELINE_SENTENCE.search(x)][:5]
        # Hedged sentences are surfaced as ambiguities instead of being absorbed as facts.
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
            if HEDGES.search(sentence) and len(sentence) < 400:
                spec.ambiguities.append(sentence.strip())
        spec.ambiguities = spec.ambiguities[:20]
        return finalize_spec(spec)

    def literature_queries(self, spec: ResearchSpecification) -> list[str]:
        def keywords(s: str, n: int = 8) -> str:
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]+", s) if w.lower() not in STOPWORDS]
            return " ".join(words[:n])

        queries = [keywords(spec.research_question), keywords(spec.title)]
        for item in (spec.candidate_models + spec.baselines)[:2]:
            queries.append(keywords(f"{item} {spec.domain}", 6))
        seen, out = set(), []
        for q in queries:
            if q and q.lower() not in seen:
                seen.add(q.lower())
                out.append(q)
        return out[:4]

    def analyze_paper(self, spec, paper) -> PaperAnalysis | None:
        return None  # reading a paper needs judgment; without an LLM we do not pretend

    def research_gaps(self, spec, papers) -> list[ResearchGap]:
        return []

    def plan_narrative(self, spec: ResearchSpecification, facts: dict[str, Any]) -> PlanNarrative:
        space = facts.get("search_space", {})
        risks = [
            Risk(risk=f, likelihood="medium", impact="high", mitigation="See data_feasibility.md next steps.")
            for f in facts.get("data_warnings", [])
        ]
        risks.append(
            Risk(
                risk="Single-seed differences mistaken for effects",
                likelihood="high",
                impact="high",
                mitigation="Repeat seeds; report paired confidence intervals; confirmatory test evaluated once.",
            )
        )
        return PlanNarrative(
            hypotheses=list(spec.hypotheses),
            methodology=(
                "Run the simple baseline(s) first, then explore the declared search space one change at a time "
                "starting from the best configuration so far. Select on validation data only; evaluate the selected "
                "configuration and the baseline once on the held-out test split."
            ),
            architecture_choices="Limited to the options the project adapter declares in its search space.",
            training_objectives="Defined by the project adapter for each configuration.",
            ablations=[
                f"Vary '{k}' over {v} holding other parameters at the best configuration."
                for k, v in space.items()
                if len(v) > 1
            ],
            robustness_checks=[
                f"Repeat every configuration over seeds {facts.get('seeds', [])}.",
                "Re-check leakage findings on the exact split used.",
            ],
            risks=risks,
        )

    def propose_experiment(self, history, search_space, tried, canonicalize, context="") -> ExperimentProposal | None:
        """Coordinate search from the best configuration.

        Parameters are tried in the adapter's declared order (first = most relevant to the research
        question), least-explored first, so every factor gets varied before any factor is refined.
        """
        done = [h for h in history if h.get("mean") is not None]
        keys = list(search_space)
        if done:
            best = max(done, key=lambda h: h["mean"] if h["higher_is_better"] else -h["mean"])
            base = dict(best["params"])
            explored = {k: len({json.dumps(h["params"].get(k)) for h in history}) for k in keys}
            for key in sorted(keys, key=lambda k: explored[k]):
                for value in search_space[key]:
                    if base.get(key) == value:
                        continue
                    cand = canonicalize({**base, key: value})
                    if set(cand) <= set(search_space) | set(base) and stable_hash(cand) not in tried:
                        return ExperimentProposal(
                            params=cand,
                            hypothesis=f"Changing {key} from {base.get(key)!r} to {value!r} changes validation {best['metric']}.",
                            rationale=f"One-factor change from the current best configuration ({best['name']}).",
                        )
        for combo in itertools.product(*(search_space[k] for k in keys)):
            cand = canonicalize(dict(zip(keys, combo, strict=True)))
            if stable_hash(cand) not in tried:
                return ExperimentProposal(
                    params=cand,
                    hypothesis="Untried point of the declared search space.",
                    rationale="Exhaustive fallback.",
                )
        return None

    def interpret(self, facts: dict[str, Any]) -> Interpretation:
        return Interpretation(
            caveats=[
                "No LLM configured: no explanatory interpretation was generated. Numbers above are measured; causes are not established."
            ]
        )


# =========================================================================== LLM


class LLMReasoner(Reasoner):
    def __init__(self, llm: MeteredLLM):
        self.llm = llm
        self.mode = f"llm:{llm.provider.name}/{llm.provider.model}"
        self._fallback = HeuristicReasoner()

    def _sys(self, role: str) -> str:
        return f"{role}\n{HONESTY}\n{UNTRUSTED_NOTICE}"

    def extract_spec(self, text: str, repo_summary: str) -> ResearchSpecification:
        user = "Extract a research specification from this proposal.\n" + untrusted("proposal", text, 40000)
        if repo_summary:
            user += "\nExisting repository summary:\n" + untrusted("repository", repo_summary)
        user += (
            "\nRules: copy what the proposal states; list hedged or vague statements under 'ambiguities'; "
            "put anything needed but missing under 'unresolved_questions'; you may add clearly-labelled "
            "'provisional_assumptions' only where a safe default exists, with needs_approval=true if the "
            "assumption changes scope, data, metrics or cost. Leave source_files and extraction_mode empty."
        )
        spec = self.llm.structured(
            "extract_spec", self._sys("You extract structured research specifications."), user, ResearchSpecification
        )
        return finalize_spec(spec)

    def literature_queries(self, spec: ResearchSpecification) -> list[str]:
        user = f"Write 3-5 short literature search queries (keywords, no operators) for:\n{untrusted('spec', spec.model_dump_json(include={'title', 'research_question', 'domain', 'candidate_models', 'baselines'}))}"
        try:
            q = self.llm.structured(
                "literature_queries", self._sys("You write literature search queries."), user, Queries
            ).queries
        except LLMError:
            q = []
        return [s for s in q if s.strip()][:5] or self._fallback.literature_queries(spec)

    def analyze_paper(self, spec, paper: Paper) -> PaperAnalysis | None:
        if not paper.abstract:
            return None
        user = (
            f"Research question of our project: {spec.research_question}\n"
            f"Summarise this paper strictly from its abstract. Leave a field empty if the abstract does not say.\n"
            + untrusted(paper.key, f"Title: {paper.title}\nAbstract: {paper.abstract}", 6000)
        )
        try:
            return self.llm.structured(
                "analyze_paper", self._sys("You read paper abstracts carefully."), user, PaperAnalysis
            )
        except LLMError:
            return None

    def research_gaps(self, spec, papers: list[Paper]) -> list[ResearchGap]:
        if not papers:
            return []
        listing = "\n".join(f"[{p.key}] {p.title} ({p.year}): {p.abstract[:500]}" for p in papers[:25])
        user = (
            f"Project question: {spec.research_question}\nRetrieved papers:\n{untrusted('papers', listing, 20000)}\n"
            "List possible research gaps as HYPOTHESES. Each must cite supporting_paper_keys from the list above. "
            "A gap is only 'possibly open given these N retrieved papers' - never claim novelty."
        )
        try:
            gaps = self.llm.structured(
                "research_gaps", self._sys("You identify candidate research gaps."), user, ResearchGaps
            ).gaps
        except LLMError:
            return []
        known = {p.key for p in papers}
        for g in gaps:  # drop citations the model made up
            g.supporting_paper_keys = [k for k in g.supporting_paper_keys if k in known]
        return gaps

    def plan_narrative(self, spec, facts: dict[str, Any]) -> PlanNarrative:
        user = (
            "Write the narrative parts of an experimental plan. Fixed facts (do not contradict them; "
            "the baselines, search space, split, seeds and budget are decided by code):\n"
            f"{json.dumps(facts, default=str)[:8000]}\nSpecification:\n{untrusted('spec', spec.model_dump_json())}"
        )
        try:
            return self.llm.structured(
                "plan_narrative", self._sys("You design rigorous ML experiments."), user, PlanNarrative
            )
        except LLMError:
            return self._fallback.plan_narrative(spec, facts)

    def propose_experiment(self, history, search_space, tried, canonicalize, context="") -> ExperimentProposal | None:
        user = (
            f"Search space (choose every value from these lists):\n{json.dumps(search_space)}\n"
            f"Results so far (validation, mean over seeds):\n{json.dumps(history, default=str)}\n"
            f"Project memory:\n{context}\n"
            "Propose ONE untried configuration that is the most scientifically informative next step, "
            "with the hypothesis it tests."
        )
        try:
            return self.llm.structured(
                "propose_experiment", self._sys("You choose the next experiment."), user, ExperimentProposal
            )
        except LLMError:
            return None

    def interpret(self, facts: dict[str, Any]) -> Interpretation:
        user = (
            f"Measured results (computed by deterministic code):\n{json.dumps(facts, default=str)[:10000]}\n"
            "Offer likely explanations (as hypotheses), missing controls/ablations, and caveats. Do not restate "
            "numbers differently, do not claim causation, and do not call a difference real unless 'verdict' says supported."
        )
        try:
            return self.llm.structured(
                "interpret", self._sys("You critically review experimental results."), user, Interpretation
            )
        except LLMError:
            return self._fallback.interpret(facts)
