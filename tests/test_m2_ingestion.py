"""M2: proposal ingestion -> ResearchSpecification (heuristic and mocked-LLM paths)."""

import shutil
import subprocess

import pytest
import yaml
from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.ingestion.loaders import IngestionError, load_document, summarize_repo
from research_agent.llm.base import ScriptedLLM
from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.reasoner import HeuristicReasoner
from research_agent.workflow.states import Phase, Status

from .conftest import EXAMPLES, make_project

PROPOSAL = (EXAMPLES / "digits_demo" / "proposal.md").read_text()


def make_pdf(lines: list[str]) -> bytes:
    content = "BT /F1 12 Tf 72 720 Td 16 TL " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]  # fmt: skip
    out, offsets = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def test_heuristic_extraction_covers_required_fields():
    spec = HeuristicReasoner().extract_spec(PROPOSAL, "")
    assert spec.title.startswith("Does self-training help")
    assert "30%" in spec.research_question
    assert len(spec.hypotheses) == 3 and spec.hypotheses[0].startswith("H1")
    assert any("digits" in d for d in spec.candidate_datasets)
    assert spec.baselines and spec.metrics == ["Accuracy", "Macro F1"]
    assert "CPU" in spec.compute_requirements and spec.deliverables and spec.domain
    assert spec.open_questions and spec.open_questions[0] in spec.unresolved_questions


def test_hedged_statements_become_ambiguities_not_facts():
    spec = HeuristicReasoner().extract_spec(PROPOSAL, "")
    assert any("may be small" in a for a in spec.ambiguities)
    assert spec.provisional_assumptions == []  # heuristic mode never invents assumptions


def test_incomplete_proposal_lists_what_is_missing():
    spec = HeuristicReasoner().extract_spec("# Idea\n\n## Research Question\nIs X better than Y?\n", "")
    joined = " ".join(spec.unresolved_questions)
    assert "No dataset is named" in joined and "No evaluation metric" in joined and "No baseline" in joined
    assert spec.candidate_datasets == [] and spec.metrics == []  # nothing made up


def test_pdf_and_text_loading(tmp_path):
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(make_pdf(["Research Question: Does augmentation improve robustness?", "Metrics: accuracy"]))
    text = load_document(pdf)
    assert "Does augmentation improve robustness?" in text
    spec = HeuristicReasoner().extract_spec(text, "")
    assert "augmentation" in spec.research_question and spec.metrics == ["accuracy"]
    empty = tmp_path / "scan.pdf"
    empty.write_bytes(make_pdf([]))
    with pytest.raises(IngestionError, match="no extractable text"):
        load_document(empty)
    with pytest.raises(IngestionError, match="unsupported"):
        load_document(tmp_path / "x.docx")


def test_repo_summary_is_bounded_and_structural(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Cool project\nTrains things.")
    (repo / "train.py").write_text(
        "def train(cfg, data):\n    pass\n\nclass Model:\n    def forward(self, x):\n        pass\n"
    )
    (repo / "big.txt").write_text("x" * 100_000)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    summary = summarize_repo(repo)
    assert "def train(cfg, data)" in summary and "class Model: forward" in summary and "Cool project" in summary
    assert len(summary) <= 8000 and "xxxxxxxxxx" not in summary  # file contents are not dumped


def test_cli_ingest_writes_spec_yaml(root):
    make_project(root, "p1", ingest=False)
    r = CliRunner().invoke(app, ["--root", str(root), "ingest", "p1", str(EXAMPLES / "digits_demo" / "proposal.md")])
    assert r.exit_code == 0, r.output
    spec = yaml.safe_load((root / "projects/p1/proposal/research_spec.yaml").read_text())
    assert spec["extraction_mode"] == "heuristic" and spec["source_files"] == ["proposal.md"]
    assert "unresolved_questions" in spec


def test_proposal_without_research_question_blocks(root):
    ws = make_project(root, "p2", ingest=False)
    ws.path("proposal", "notes.md").write_text("# Notes\n\nSome thoughts about models.\n")
    ctx = Context(ws)
    state = Orchestrator(ctx).run()
    assert state.status == Status.BLOCKED and "research question" in state.detail.lower()
    assert state.phase == Phase.PROPOSAL_INGESTION


LLM_SPEC = {
    "title": "T", "research_question": "Does A beat B on dataset D?", "hypotheses": ["A beats B"], "candidate_datasets": ["D"],
    "metrics": ["accuracy"], "baselines": ["B"],
    "provisional_assumptions": [{"text": "Use an 80/10/10 split", "rationale": "not stated", "needs_approval": True}],
    "source_files": ["fabricated.pdf"], "extraction_mode": "trust me",
}  # fmt: skip


def test_llm_extraction_validates_retries_and_overwrites_provenance(root):
    ws = make_project(root, "p3")
    llm = ScriptedLLM(["this is not json", {"title": 5, "hypotheses": "not a list"}, LLM_SPEC])
    ctx = Context(ws, llm_provider=llm)
    state = Orchestrator(ctx).run(until=Phase.PROPOSAL_INGESTION)
    spec = ctx.spec()
    assert spec.research_question == "Does A beat B on dataset D?"
    assert (
        spec.source_files == ["proposal.md"] and spec.extraction_mode == "llm:scripted/scripted-1"
    )  # set by code, not the model
    assert len(llm.calls) == 3 and "invalid" in llm.calls[1][-1].content  # error fed back
    assert "<untrusted_data" in llm.calls[0][1].content  # proposal text is wrapped as data
    assert len(ctx.store.events("recovery_attempt")) == 2
    # the gated assumption stops the workflow until a human decides
    assert state.status == Status.WAITING_FOR_APPROVAL
    assert ctx.approvals.pending()[0]["kind"] == "assumptions"
    usage = ctx.budget.usage()
    assert usage.llm_calls == 3 and usage.llm_tokens > 0


def test_llm_that_never_returns_valid_output_fails_the_phase(root):
    ws = make_project(root, "p4")
    ctx = Context(ws, llm_provider=ScriptedLLM(["nope"] * 20))
    state = Orchestrator(ctx).run()
    assert state.status == Status.FAILED and state.phase == Phase.PROPOSAL_INGESTION
    assert ctx.workflow.attempts(Phase.PROPOSAL_INGESTION) == 2  # retry policy: one automatic retry


def test_reingest_after_ingestion_is_refused(root):
    make_project(root, "p5", ingest=False)
    cli = CliRunner()
    src = EXAMPLES / "digits_demo" / "proposal.md"
    assert cli.invoke(app, ["--root", str(root), "ingest", "p5", str(src)]).exit_code == 0
    assert cli.invoke(app, ["--root", str(root), "ingest", "p5", str(src)]).exit_code == 1
    assert shutil.which("git")


PAPER_STYLE = """Detecting Drift in Sensor Streams from
Low-Cost Hardware
(Time Series)
A. Author
author@example.org
1 Problem Description
Cheap sensors drift over time. We investigate whether a small recurrent model can separate drift
from real signal changes in multi-year streams. This matters for field deployments.
2 Dataset
We plan to use a public multi-year sensor archive.
3 Learning Method
A GRU encoder over daily windows. Our key hypothesis is that drift is smooth while real changes are abrupt.
We will compare against a moving-average detector and a linear trend filter.
4 Evaluation
Our main metrics will be macro F1 and detection delay.
References
[1] Someone. A paper about evaluation metrics and baselines. 2020.
"""


def test_paper_style_numbered_sections_are_understood():
    spec = HeuristicReasoner().extract_spec(PAPER_STYLE, "")
    assert spec.title == "Detecting Drift in Sensor Streams from Low-Cost Hardware"
    assert spec.research_question.startswith("We investigate whether a small recurrent model")  # quoted verbatim
    assert "Cheap sensors drift" in spec.motivation
    assert spec.candidate_datasets == ["We plan to use a public multi-year sensor archive."]
    assert spec.hypotheses == ["Our key hypothesis is that drift is smooth while real changes are abrupt."]
    assert spec.baselines[0].startswith("We will compare against a moving-average detector")
    assert spec.metrics == ["Our main metrics will be macro F1 and detection delay."]
    assert not any("Someone" in m for m in spec.metrics)  # the reference list is not swallowed by the last section
    assert "We plan to use a public multi-year sensor archive." in spec.ambiguities or spec.ambiguities == []


def test_no_stated_question_is_still_not_guessed():
    spec = HeuristicReasoner().extract_spec(
        "1 Problem Description\nSensors drift. This is bad.\n2 Dataset\nSome archive.\n", ""
    )
    assert spec.research_question == "" and "What exactly is the research question?" in spec.unresolved_questions
