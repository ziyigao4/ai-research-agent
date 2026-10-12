"""Turn proposal inputs (Markdown, text, PDF, git repo) into plain text. No interpretation happens here."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}


class IngestionError(ValueError):
    pass


def load_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return path.read_text(errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages).strip()
        if len(text) < 40:
            raise IngestionError(
                f"{path.name}: PDF has no extractable text (scanned?). OCR it or provide Markdown/text."
            )
        return text
    raise IngestionError(f"unsupported proposal format '{suffix}' (supported: .md, .txt, .pdf, or a git repository)")


def summarize_repo(repo: Path, max_files: int = 200, max_chars: int = 8000) -> str:
    """Bounded structural summary of a repository: README excerpt, file tree, Python signatures.

    This is the 'targeted retrieval' entry point: the LLM sees this summary, never the whole repo.
    """
    if not repo.is_dir():
        raise IngestionError(f"{repo} is not a directory")
    tracked = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True)
    if tracked.returncode == 0 and tracked.stdout.strip():
        files = [repo / f for f in tracked.stdout.splitlines()]
    else:
        files = [p for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts]
    files = sorted(files)[:max_files]
    parts = [f"Repository: {repo.name} ({len(files)} files listed)"]
    for readme in ("README.md", "README.rst", "README.txt", "README"):
        if (repo / readme).exists():
            parts.append("README excerpt:\n" + (repo / readme).read_text(errors="replace")[:2000])
            break
    parts.append("Files:\n" + "\n".join(str(f.relative_to(repo)) for f in files))
    sigs = []
    for f in files:
        if f.suffix == ".py":
            sigs.extend(f"{f.relative_to(repo)}: {s}" for s in python_signatures(f))
    if sigs:
        parts.append("Python definitions:\n" + "\n".join(sigs[:150]))
    return "\n\n".join(parts)[:max_chars]


def python_signatures(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_text(errors="replace"))
    except SyntaxError:
        return ["<unparseable>"]
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            out.append(f"def {node.name}({', '.join(a.arg for a in node.args.args)})")
        elif isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
            out.append(f"class {node.name}: {', '.join(methods)}")
    return out
