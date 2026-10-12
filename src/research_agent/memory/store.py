"""Persistent research memory with enforced epistemic status.

Rules implemented in code (not left to prompts):
  * a VERIFIED observation must carry evidence (experiment id, artifact, URL, computed check);
  * memory is append-only; changing your mind writes a new item that supersedes the old one;
  * a hypothesis becomes verified only through `promote(..., evidence)`;
  * context rendering never rewrites items, it only selects and truncates them, each
    prefixed with its status tag - so summarisation cannot turn speculation into fact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..models import Epistemic, Evidence, utcnow
from ..storage import Store

CATEGORIES = ("project", "literature", "dataset", "experiment", "system")


@dataclass
class MemoryItem:
    id: int
    category: str
    status: Epistemic
    content: str
    evidence: list[Evidence]
    source: str
    supersedes: int | None
    created_at: str

    def render(self) -> str:
        ev = f" [evidence: {', '.join(e.ref for e in self.evidence)}]" if self.evidence else ""
        return f"[{self.status.value}] {self.content}{ev}"


class MemoryStore:
    def __init__(self, store: Store):
        self.store = store

    def add(
        self,
        category: str,
        status: Epistemic,
        content: str,
        evidence: list[Evidence] | None = None,
        source: str = "",
        supersedes: int | None = None,
    ) -> int:
        if category not in CATEGORIES:
            raise ValueError(f"unknown memory category {category!r}")
        evidence = evidence or []
        if status == Epistemic.VERIFIED and not evidence:
            raise ValueError("a verified observation requires evidence; store it as a hypothesis or unverified claim")
        with self.store.tx() as c:
            cur = c.execute(
                "INSERT INTO memory(category,status,content,evidence,source,supersedes,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    category,
                    status.value,
                    content,
                    json.dumps([e.model_dump() for e in evidence]),
                    source,
                    supersedes,
                    utcnow(),
                ),
            )
            return int(cur.lastrowid)

    def add_once(self, category: str, status: Epistemic, content: str, **kw) -> int | None:
        """Idempotent add - lets phases re-run after a crash without duplicating memory."""
        dup = self.store.query(
            "SELECT id FROM memory WHERE category=? AND status=? AND content=?", (category, status.value, content)
        )
        return None if dup else self.add(category, status, content, **kw)

    def get(self, item_id: int) -> MemoryItem:
        rows = self.store.query("SELECT * FROM memory WHERE id=?", (item_id,))
        if not rows:
            raise KeyError(item_id)
        return self._row(rows[0])

    def promote(self, item_id: int, evidence: list[Evidence], source: str = "") -> int:
        old = self.get(item_id)
        return self.add(old.category, Epistemic.VERIFIED, old.content, evidence, source, supersedes=item_id)

    def reject(self, item_id: int, reason: str, evidence: list[Evidence] | None = None) -> int:
        old = self.get(item_id)
        return self.add(
            old.category, Epistemic.REJECTED, f"{old.content} (rejected: {reason})", evidence, supersedes=item_id
        )

    def items(
        self, category: str | None = None, status: Epistemic | None = None, current_only: bool = True
    ) -> list[MemoryItem]:
        sql, params = "SELECT * FROM memory WHERE 1=1", []
        if category:
            sql += " AND category=?"
            params.append(category)
        if status:
            sql += " AND status=?"
            params.append(status.value)
        if current_only:
            sql += " AND id NOT IN (SELECT supersedes FROM memory WHERE supersedes IS NOT NULL)"
        return [self._row(r) for r in self.store.query(sql + " ORDER BY id", tuple(params))]

    def context(self, categories: tuple[str, ...] = CATEGORIES, max_chars: int = 4000) -> str:
        """Select memory for an LLM prompt: newest-first within a character budget, statuses preserved."""
        lines: list[str] = []
        used = 0
        per_cat = max_chars // max(1, len(categories))
        for cat in categories:
            block, size = [], 0
            for item in reversed(self.items(cat)):
                line = "- " + item.render()[:600]
                if size + len(line) > per_cat:
                    block.append(f"- (older {cat} items omitted for length)")
                    break
                block.append(line)
                size += len(line)
            if block:
                lines.append(f"## {cat} memory")
                lines.extend(reversed(block))
                used += size
        return "\n".join(lines)

    @staticmethod
    def _row(r) -> MemoryItem:
        return MemoryItem(
            r["id"], r["category"], Epistemic(r["status"]), r["content"],
            [Evidence(**e) for e in json.loads(r["evidence"])], r["source"], r["supersedes"], r["created_at"],
        )  # fmt: skip
