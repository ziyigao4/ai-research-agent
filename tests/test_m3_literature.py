"""M3a: literature retrieval. All network access is mocked; fixture papers are obviously fake."""

import csv
import json
from urllib.parse import unquote_plus

from research_agent.literature.sources import (
    ArxivSource,
    CrossrefSource,
    HttpClient,
    SemanticScholarSource,
    merge_papers,
)
from research_agent.llm.base import ScriptedLLM
from research_agent.models import Epistemic
from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.workflow.states import Phase

from .conftest import make_project

ARXIV_XML = b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <published>2024-01-01T00:00:00Z</published>
    <title>FIXTURE: Shrinking  Centroids
      for Testing</title>
    <summary>A fake abstract used only in unit tests.</summary>
    <author><name>Test Author</name></author><author><name>Second Author</name></author>
    <arxiv:doi>10.0000/fixture.1</arxiv:doi>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2402.00002v1</id>
    <published>2024-02-01T00:00:00Z</published>
    <title>FIXTURE: Another Paper</title><summary>Second fake abstract.</summary>
    <author><name>Third Author</name></author>
  </entry>
</feed>"""
S2_JSON = json.dumps({"data": [
    {"title": "FIXTURE: Another Paper", "abstract": None, "year": 2024, "authors": [{"name": "Third Author"}], "externalIds": {"ArXiv": "2402.00002"}, "venue": "FakeConf", "url": "https://example.org/s2/2"},
    {"title": "FIXTURE: Only On S2", "abstract": "Third fake abstract.", "year": 2023, "authors": [], "externalIds": {}, "venue": "", "url": "https://example.org/s2/3"},
]}).encode()  # fmt: skip
CROSSREF_JSON = json.dumps({"message": {"items": [
    {"DOI": "10.0000/FIXTURE.1", "title": ["FIXTURE: Shrinking Centroids for Testing"], "author": [{"given": "Test", "family": "Author"}],
     "issued": {"date-parts": [[2024, 1]]}, "container-title": ["Journal of Fixtures"], "abstract": "<jats:p>JATS abstract</jats:p>", "URL": "https://doi.org/10.0000/fixture.1"},
]}}).encode()  # fmt: skip


class FakeWeb:
    def __init__(self, fail_hosts=()):
        self.urls: list[str] = []
        self.fail_hosts = fail_hosts

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if any(h in url for h in self.fail_hosts):
            raise TimeoutError("simulated outage")
        if "arxiv.org" in url:
            return ARXIV_XML
        if "semanticscholar" in url:
            return S2_JSON
        if "crossref" in url:
            return CROSSREF_JSON
        raise AssertionError(f"unexpected URL {url}")


def test_parsers_and_cross_source_dedup(tmp_path):
    http = HttpClient(tmp_path / "cache", 0, FakeWeb())
    arxiv = ArxivSource(http).search("centroids", 5)
    assert arxiv[0].arxiv_id == "2401.00001" and arxiv[0].year == 2024 and arxiv[0].key == "doi:10.0000/fixture.1"
    assert arxiv[0].title == "FIXTURE: Shrinking Centroids for Testing"  # whitespace normalised
    s2 = SemanticScholarSource(http).search("centroids", 5)
    cr = CrossrefSource(http).search("centroids", 5)
    assert cr[0].abstract == "JATS abstract" and cr[0].authors == ["Test Author"]
    merged = merge_papers(arxiv + s2 + cr)
    assert len(merged) == 3  # 5 records -> 3 papers (DOI match across case, arXiv-id match)
    by_title = {p.title: p for p in merged}
    first = by_title["FIXTURE: Shrinking Centroids for Testing"]
    assert first.sources == ["arxiv", "crossref"] and first.venue == "Journal of Fixtures"
    assert by_title["FIXTURE: Another Paper"].sources == ["arxiv", "semantic_scholar"]


def test_http_cache_avoids_repeat_calls(tmp_path):
    web = FakeWeb()
    http = HttpClient(tmp_path / "cache", 0, web)
    ArxivSource(http).search("same query", 5)
    ArxivSource(http).search("same query", 5)
    assert len(web.urls) == 1 and http.cache_hits == 1
    http2 = HttpClient(tmp_path / "cache", 0, web)  # cache is on disk, survives a new process
    ArxivSource(http2).search("same query", 5)
    assert len(web.urls) == 1


def test_no_source_configured_is_reported_not_invented(root):
    ws = make_project(root)
    web = FakeWeb()
    ctx = Context(ws, http_fetch=web)
    Orchestrator(ctx).run(until=Phase.LITERATURE_REVIEW)
    review = ws.artifact("literature_review").read_text()
    assert "No literature retrieval source is configured" in review and "none are invented" in review
    assert web.urls == []  # nothing was contacted without opt-in
    rows = list(csv.reader(ws.artifact("literature_matrix").open()))
    assert len(rows) == 1  # header only
    assert ctx.store.list_records("paper") == {}


def _enable(ws, sources):
    cfg = ws.config
    cfg.network.allowed_sources = sources
    cfg.network.request_interval_s = 0
    cfg.save(ws.dir / "project.yaml")


def test_review_with_sources_failure_isolated_and_provenance_kept(root):
    ws = make_project(root)
    _enable(ws, ["arxiv", "semantic_scholar", "crossref"])
    web = FakeWeb(fail_hosts=("semanticscholar",))
    ctx = Context(ws, http_fetch=web)
    Orchestrator(ctx).run(until=Phase.LITERATURE_REVIEW)
    assert ctx.workflow.phase_validated(Phase.LITERATURE_REVIEW)
    review = ws.artifact("literature_review").read_text()
    assert "semantic_scholar" in review and "simulated outage" in review  # failure is visible in the review
    assert "No interpretation was generated" in review  # heuristic mode does not pretend to have read papers
    assert any(e["tool"] == "literature:semantic_scholar" for e in ctx.store.events("tool_failure"))
    rows = list(csv.DictReader(ws.artifact("literature_matrix").open()))
    assert {r["key"] for r in rows} == {"doi:10.0000/fixture.1", "arxiv:2402.00002"}
    assert all(r["retrieved_from"] and r["url"] for r in rows) and rows[0]["interpretation_source"] == "not analysed"
    assert web.urls and "centroids" in unquote_plus(web.urls[0]).lower()  # queries derive from the proposal


def test_llm_interpretations_are_labelled_and_fake_citations_dropped(root):
    ws = make_project(root)
    _enable(ws, ["arxiv"])
    spec = {
        "title": "T",
        "research_question": "Does shrinkage hurt?",
        "hypotheses": ["h"],
        "candidate_datasets": ["synthetic-blobs"],
        "metrics": ["accuracy"],
        "baselines": ["b"],
    }
    analysis = {
        "research_question": "fixture q",
        "methodology": "fixture m",
        "datasets": ["D"],
        "metrics": ["acc"],
        "limitations": "",
    }
    gaps = {
        "gaps": [
            {
                "statement": "Nobody studied shrinkage on blobs",
                "supporting_paper_keys": ["doi:10.0000/fixture.1", "doi:10.9999/hallucinated"],
                "status": "verified_observation",
            }
        ]
    }
    llm = ScriptedLLM([spec, {"queries": ["centroid shrinkage"]}, analysis, analysis, gaps])
    ctx = Context(ws, llm_provider=llm, http_fetch=FakeWeb())
    Orchestrator(ctx).run(until=Phase.LITERATURE_REVIEW)
    review = ws.artifact("literature_review").read_text()
    assert "interpretations, not verified findings" in review
    assert "hypotheses - not established novelty" in review
    stored = ctx.store.get_record("gaps", "current")
    assert stored[0]["supporting_paper_keys"] == ["doi:10.0000/fixture.1"]  # invented citation removed
    hyp = ctx.memory.items("literature", Epistemic.HYPOTHESIS)
    assert (
        len(hyp) == 1 and "Possible research gap" in hyp[0].content
    )  # stored as hypothesis whatever the model claimed
    assert not any("Nobody studied" in i.content for i in ctx.memory.items(status=Epistemic.VERIFIED))
    rows = list(csv.DictReader(ws.artifact("literature_matrix").open()))
    assert "unverified" in rows[0]["interpretation_source"]
