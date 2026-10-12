from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.workspace import Workspace

FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch):
    """CI must never be able to make a paid call."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path


def make_project(root: Path, name: str = "synth", template: Path | None = None, settings: dict | None = None,
                 ingest: bool = True, with_adapter: bool = True) -> Workspace:  # fmt: skip
    template = template or FIXTURES / "synth"
    ws = Workspace(root, name)
    ws.create(template)
    if settings:
        ws.path("src", "settings.json").write_text(json.dumps(settings))
    if not with_adapter:
        shutil.rmtree(ws.path("src"))
        ws.path("src").mkdir()
    if ingest:
        shutil.copy2(template / "proposal.md", ws.path("proposal", "proposal.md"))
    return ws


def approve_all(ctx: Context) -> int:
    pending = ctx.approvals.pending()
    for a in pending:
        ctx.approvals.decide(a["id"], True, by="test")
    return len(pending)


def run_to_end(ws: Workspace, max_rounds: int = 8, **ctx_kw) -> Context:
    """Drive a project like a user would: run, approve whatever is asked, run again."""
    ctx = Context(ws, **ctx_kw)
    for _ in range(max_rounds):
        Orchestrator(ctx).run()
        if not approve_all(ctx):
            break
    return ctx


@pytest.fixture
def synth(root: Path) -> Workspace:
    return make_project(root)
