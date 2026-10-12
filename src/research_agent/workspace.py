"""Project workspaces: one isolated directory tree + database + git repo per research project."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from .config import ProjectConfig
from .storage import Store

SUBDIRS = [
    "proposal", "literature", "datasets", "methodology", "src", "experiments",
    "reports", "memory", "artifacts",
]  # fmt: skip

# Canonical location of every output artifact, relative to the workspace.
ARTIFACTS = {
    "research_spec": "proposal/research_spec.yaml",
    "literature_review": "literature/literature_review.md",
    "literature_matrix": "literature/literature_matrix.csv",
    "dataset_candidates": "datasets/dataset_candidates.json",
    "data_feasibility": "datasets/data_feasibility.md",
    "research_plan": "methodology/research_plan.md",
    "experiment_plan": "methodology/experiment_plan.yaml",
    "experiment_history": "experiments/experiment_history.csv",
    "research_log": "reports/research_log.md",
    "results_summary": "reports/results_summary.md",
    "final_report": "reports/final_report.md",
}

PROJECT_GITIGNORE = "artifacts/\ndatasets/raw/\nmemory/*.db*\nexperiments/runs/\n__pycache__/\n*.pyc\n"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")


def find_root(explicit: Path | None = None) -> Path:
    if explicit:
        return explicit.resolve()
    env = os.environ.get("RESEARCH_AGENT_HOME")
    return Path(env).resolve() if env else Path.cwd().resolve()


def git(cwd: Path, *args: str, check: bool = True) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


class Workspace:
    def __init__(self, root: Path, name: str):
        if not NAME_RE.match(name):
            raise ValueError("project name must be lowercase snake_case (a-z, 0-9, _), 2-49 chars")
        self.root = root
        self.name = name
        self.dir = root / "projects" / name

    # ---- lifecycle
    def exists(self) -> bool:
        return (self.dir / "project.yaml").exists()

    def create(self, template: Path | None = None) -> None:
        if self.exists():
            raise FileExistsError(f"project '{self.name}' already exists at {self.dir}")
        for sub in SUBDIRS:
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        cfg = ProjectConfig(name=self.name)
        if template:
            for item in template.iterdir():
                dest = self.dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                elif item.name == "project.yaml":
                    cfg = ProjectConfig.model_validate({**ProjectConfig.load(item).model_dump(), "name": self.name})
                elif item.name != "proposal.md":
                    shutil.copy2(item, dest)
        cfg.save(self.dir / "project.yaml")
        (self.dir / ".gitignore").write_text(PROJECT_GITIGNORE)
        self.store  # noqa: B018 - creates the database
        self._init_git()

    def _init_git(self) -> None:
        """Each project is its own repo. Scaffold lands on `main`; the agent only ever commits to `agent/work`."""
        git(self.dir, "init", "-q", "-b", "main")
        git(self.dir, "add", "-A")
        self.commit("Initialise research workspace", allow_main=True)
        git(self.dir, "checkout", "-q", "-b", "agent/work")

    def commit(self, message: str, allow_main: bool = False) -> str:
        branch = git(self.dir, "rev-parse", "--abbrev-ref", "HEAD", check=False)
        if branch == "main" and not allow_main:
            raise PermissionError("refusing to commit to main; agent work goes to a dedicated branch")
        git(self.dir, "add", "-A")
        if git(self.dir, "status", "--porcelain"):
            git(
                self.dir, "-c", "user.name=research-agent", "-c", "user.email=research-agent@localhost",
                "commit", "-q", "-m", message,
            )  # fmt: skip
        return self.head()

    def head(self) -> str:
        return git(self.dir, "rev-parse", "HEAD", check=False)

    # ---- accessors
    @property
    def config(self) -> ProjectConfig:
        return ProjectConfig.load(self.dir / "project.yaml")

    @property
    def store(self) -> Store:
        return Store(self.dir / "memory" / "research.db")

    def artifact(self, key: str) -> Path:
        return self.dir / ARTIFACTS[key]

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)


def list_projects(root: Path) -> list[str]:
    base = root / "projects"
    return sorted(p.name for p in base.iterdir() if (p / "project.yaml").exists()) if base.exists() else []
