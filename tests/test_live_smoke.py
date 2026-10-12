"""Opt-in live integration smoke tests. Never run in CI: they need network and (for LLMs) a paid key.

RESEARCH_AGENT_LIVE=1 pytest tests/test_live_smoke.py -k arxiv
RESEARCH_AGENT_LIVE=1 OPENAI_API_KEY=... RESEARCH_AGENT_OPENAI_MODEL=<model> pytest tests/test_live_smoke.py -k openai
RESEARCH_AGENT_LIVE=1 ANTHROPIC_API_KEY=... pytest tests/test_live_smoke.py -k anthropic
"""

import os

import pytest

LIVE = os.environ.get("RESEARCH_AGENT_LIVE") == "1"
# conftest strips API keys from the environment for every test; these tests read them at import time instead.
OPENAI_KEY, ANTHROPIC_KEY = os.environ.get("OPENAI_API_KEY"), os.environ.get("ANTHROPIC_API_KEY")
pytestmark = pytest.mark.skipif(not LIVE, reason="live smoke tests are opt-in (RESEARCH_AGENT_LIVE=1)")


def test_arxiv_live(tmp_path):
    from research_agent.literature.sources import ArxivSource, HttpClient

    papers = ArxivSource(HttpClient(tmp_path, 0)).search("self-training semi-supervised learning", 3)
    assert papers and all(p.title and p.arxiv_id and p.url.startswith("http") for p in papers)


def test_crossref_live(tmp_path):
    from research_agent.literature.sources import CrossrefSource, HttpClient

    papers = CrossrefSource(HttpClient(tmp_path, 0)).search("self-training semi-supervised learning", 3)
    assert papers and all(p.title and p.doi and p.key.startswith("doi:") for p in papers)


def test_semantic_scholar_live(tmp_path):
    """Unauthenticated Semantic Scholar is heavily rate limited; a 429 here is an API limit, not a parser bug."""
    from research_agent.literature.sources import HttpClient, SemanticScholarSource

    papers = SemanticScholarSource(HttpClient(tmp_path, 0)).search("self-training semi-supervised learning", 3)
    assert papers and all(p.title for p in papers)


def test_huggingface_live(tmp_path):
    from research_agent.data.discovery import HuggingFaceSource
    from research_agent.literature.sources import HttpClient

    cands = HuggingFaceSource(HttpClient(tmp_path, 0)).search("mnist", 3)
    assert cands and all(
        c.name and c.source_url.startswith("https://huggingface.co/datasets/") and not c.accessible for c in cands
    )


@pytest.mark.skipif(
    not (OPENAI_KEY and os.environ.get("RESEARCH_AGENT_OPENAI_MODEL")),
    reason="needs OPENAI_API_KEY and RESEARCH_AGENT_OPENAI_MODEL",
)
def test_openai_live(monkeypatch):
    from research_agent.llm.base import Message
    from research_agent.llm.providers import OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    r = OpenAIProvider(os.environ["RESEARCH_AGENT_OPENAI_MODEL"]).complete(
        [Message("user", 'Reply with the JSON object {"ok": true}')], json_mode=True, max_tokens=200
    )
    assert "ok" in r.text and r.input_tokens > 0 and r.output_tokens > 0


@pytest.mark.skipif(not ANTHROPIC_KEY, reason="needs ANTHROPIC_API_KEY")
def test_anthropic_live(monkeypatch):
    from research_agent.llm.base import Message
    from research_agent.llm.providers import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    r = AnthropicProvider().complete([Message("user", "Reply with the single word: ok")])
    assert "ok" in r.text.lower() and r.input_tokens > 0
