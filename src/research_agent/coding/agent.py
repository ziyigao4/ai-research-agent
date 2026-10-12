"""Coding agent: an LLM edits project code through a small set of guarded tools.

Safety properties (all enforced here, none by prompt):
  * works in a dedicated git worktree on its own branch - never on main, never in your checkout;
  * can write only to allowlisted paths; protected files (evaluation code, adapter, raw data) are refused;
  * has no shell tool: the only thing it can execute is the project's test suite, in a scrubbed environment;
  * reads files in bounded slices and searches by pattern - the repo is never dumped into a prompt;
  * "tests pass" is decided by a final test run performed by this module, not by what the model says;
  * commits happen only after that run passes; diff, test log and decision log are always saved.

Limitation: tests run as a local subprocess (scrubbed env, timeout), not in a container. Use the Docker
executor for experiment runs of agent-written code, and review the diff before merging the branch.
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..config import CodePolicy
from ..execution.executor import scrubbed_env
from ..llm.base import ToolSpec
from ..llm.tool_loop import Tool, run_tool_loop
from ..models import stable_hash, utcnow
from ..workspace import git

MAX_READ_LINES = 250
MAX_WRITE_BYTES = 200_000


class PathPolicy:
    def __init__(self, policy: CodePolicy):
        self.allowed, self.protected = policy.allowed_globs, policy.protected_globs

    def resolve(self, root: Path, rel: str) -> Path:
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()) or ".git" in Path(rel).parts:
            raise PermissionError(f"path escapes the workspace: {rel}")
        return path

    def check_write(self, rel: str) -> None:
        rel = Path(rel).as_posix()
        if any(fnmatch.fnmatch(rel, g) for g in self.protected):
            raise PermissionError(
                f"'{rel}' is protected (evaluation code / data / adapter). Changing it requires human approval."
            )
        if not any(fnmatch.fnmatch(rel, g) for g in self.allowed):
            raise PermissionError(f"'{rel}' is outside the allowlisted paths {self.allowed}")


class RepoTools:
    def __init__(self, root: Path, policy: PathPolicy, test_timeout_s: int = 300):
        self.root, self.policy, self.test_timeout_s = root, policy, test_timeout_s
        self.test_runs: list[dict[str, Any]] = []

    def _files(self) -> list[str]:
        return [f for f in git(self.root, "ls-files", "--cached", "--others", "--exclude-standard").splitlines() if f]

    def list_files(self, pattern: str = "*") -> str:
        files = [f for f in self._files() if fnmatch.fnmatch(f, pattern)]
        return (
            "\n".join(files[:300]) + (f"\n... {len(files) - 300} more" if len(files) > 300 else "")
            or "(no files match)"
        )

    def read_file(self, path: str, start_line: int = 1) -> str:
        p = self.policy.resolve(self.root, path)
        lines = p.read_text(errors="replace").splitlines()
        chunk = lines[start_line - 1 : start_line - 1 + MAX_READ_LINES]
        more = (
            f"\n... ({len(lines) - start_line + 1 - len(chunk)} more lines; call again with start_line={start_line + len(chunk)})"
            if start_line - 1 + len(chunk) < len(lines)
            else ""
        )
        return "\n".join(f"{i}: {ln}" for i, ln in enumerate(chunk, start_line)) + more

    def search(self, pattern: str) -> str:
        rx = re.compile(pattern)
        hits = []
        for f in self._files():
            try:
                for i, ln in enumerate((self.root / f).read_text(errors="replace").splitlines(), 1):
                    if rx.search(ln):
                        hits.append(f"{f}:{i}: {ln.strip()[:160]}")
            except (OSError, UnicodeDecodeError):
                continue
            if len(hits) >= 60:
                break
        return "\n".join(hits) or "(no matches)"

    def write_file(self, path: str, content: str) -> str:
        self.policy.check_write(path)
        p = self.policy.resolve(self.root, path)
        if len(content.encode()) > MAX_WRITE_BYTES:
            raise ValueError("file too large")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {path} ({len(content.splitlines())} lines)"

    def run_tests(self) -> str:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=self.root, capture_output=True,
                           text=True, timeout=self.test_timeout_s, env=scrubbed_env(self.root))  # fmt: skip
        out = (r.stdout + r.stderr)[-4000:]
        self.test_runs.append({"returncode": r.returncode, "output": out, "at": utcnow()})
        return f"exit code {r.returncode}\n{out}"

    def tools(self) -> list[Tool]:
        def spec(name, desc, props, required):
            return ToolSpec(
                name, desc, {"type": "object", "properties": props, "required": required, "additionalProperties": False}
            )

        s = {"type": "string"}
        return [
            Tool(
                spec("list_files", "List tracked files matching a glob pattern.", {"pattern": s}, []), self.list_files
            ),
            Tool(
                spec(
                    "read_file",
                    f"Read up to {MAX_READ_LINES} lines of a file starting at start_line.",
                    {"path": s, "start_line": {"type": "integer"}},
                    ["path"],
                ),
                self.read_file,
            ),
            Tool(
                spec(
                    "search",
                    "Regex search across tracked files; returns file:line matches.",
                    {"pattern": s},
                    ["pattern"],
                ),
                self.search,
            ),
            Tool(
                spec(
                    "write_file",
                    "Create or replace a file (allowlisted paths only).",
                    {"path": s, "content": s},
                    ["path", "content"],
                ),
                self.write_file,
            ),
            Tool(spec("run_tests", "Run the project's pytest suite and return the output.", {}, []), self.run_tests),
        ]


SYSTEM = (
    "You are a careful research software engineer working in a git worktree. Use the tools to inspect only the files "
    "you need, make the smallest change that completes the task, add or update tests, and run the tests. "
    "You cannot modify protected evaluation code, data or the adapter; if the task seems to require it, stop and say so. "
    "Never claim success: the system runs the tests itself after you finish."
)


def run_coding_task(ctx, task: str, max_turns: int = 15) -> dict[str, Any]:
    repo = ctx.ws.dir
    task_id = f"task-{stable_hash([task, utcnow()], 8)}"
    branch = f"agent/{task_id}"
    out_dir = ctx.ws.path("artifacts", "coding", task_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    worktree = ctx.ws.path("artifacts", "worktrees", task_id)
    worktree.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "-b", branch, str(worktree), "HEAD")
    policy = PathPolicy(ctx.cfg.code)
    tools = RepoTools(worktree, policy)
    outcome: dict[str, Any] = {
        "task_id": task_id,
        "branch": branch,
        "task": task,
        "committed": False,
        "tests_passed": False,
    }
    try:
        loop = run_tool_loop(
            ctx.llm,
            "coding_agent",
            SYSTEM,
            f"Task: {task}\nStart by listing files.",
            tools.tools(),
            max_turns=max_turns,
        )
        git(worktree, "add", "-A")
        diff = git(worktree, "diff", "--cached", "HEAD")
        changed = [f for f in git(worktree, "diff", "--cached", "--name-only", "HEAD").splitlines() if f]
        violations = []
        for f in changed:
            try:
                policy.check_write(f)
            except PermissionError as e:
                violations.append(str(e))
        final = tools.run_tests() if changed else "no changes were made"
        passed = bool(changed) and tools.test_runs[-1]["returncode"] == 0
        (out_dir / "diff.patch").write_text(diff)
        (out_dir / "test_results.txt").write_text(final)
        (out_dir / "decision_log.json").write_text(json.dumps(
            {"task": task, "model_summary": loop.final_text, "stopped": loop.stopped, "turns": loop.turns, "tool_calls": loop.tool_calls,
             "test_runs": tools.test_runs, "violations": violations, "at": utcnow()}, indent=2))  # fmt: skip
        outcome.update(
            files_changed=changed,
            tests_passed=passed,
            violations=violations,
            stopped=loop.stopped,
            turns=loop.turns,
            artifacts=str(out_dir.relative_to(repo)),
        )
        if passed and not violations:
            git(
                worktree,
                "-c",
                "user.name=research-agent",
                "-c",
                "user.email=research-agent@localhost",
                "commit",
                "-q",
                "-m",
                f"[agent] {task[:60]}\n\nVerified by test run; see {out_dir.relative_to(repo)}",
            )
            outcome.update(committed=True, commit=git(worktree, "rev-parse", "HEAD"))
            outcome["next"] = f"Review artifacts/coding/{task_id}/diff.patch, then merge yourself: git merge {branch}"
        else:
            outcome["next"] = (
                "Nothing was committed (tests failed, no changes, or a policy violation). See the saved diff and test results."
            )
        ctx.store.log_event("coding_task", **{k: v for k, v in outcome.items() if k != "task"})
    finally:
        git(repo, "worktree", "remove", "--force", str(worktree), check=False)
    return outcome
