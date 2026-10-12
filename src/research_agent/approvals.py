"""Human approval gate with a durable, append-only log.

Approvals are keyed by *what* is being approved (e.g. a hash of the research
plan). If the thing changes, the key changes and a fresh approval is required.
"""

from __future__ import annotations

import json
from typing import Any

from .models import stable_hash, utcnow
from .storage import Store


class ApprovalLog:
    def __init__(self, store: Store):
        self.store = store

    def require(self, kind: str, key: str, phase: str, summary: str, details: dict[str, Any] | None = None) -> str:
        """Return 'approved' | 'rejected' | 'pending'. Creates the request on first call."""
        rows = self.store.query("SELECT status FROM approvals WHERE key=?", (key,))
        if rows:
            return rows[0]["status"]
        approval_id = f"apr-{stable_hash(key, 8)}"
        self.store.execute(
            "INSERT INTO approvals(id,key,kind,phase,summary,details,requested_at) VALUES(?,?,?,?,?,?,?)",
            (approval_id, key, kind, phase, summary, json.dumps(details or {}, default=str), utcnow()),
        )
        self.store.log_event("approval_requested", id=approval_id, kind=kind, summary=summary)
        return "pending"

    def decide(self, approval_id: str, approve: bool, by: str = "user", note: str = "") -> None:
        rows = self.store.query("SELECT status FROM approvals WHERE id=?", (approval_id,))
        if not rows:
            raise KeyError(f"no approval with id {approval_id}")
        if rows[0]["status"] != "pending":
            raise ValueError(f"approval {approval_id} was already {rows[0]['status']}")
        status = "approved" if approve else "rejected"
        self.store.execute(
            "UPDATE approvals SET status=?, decided_at=?, decided_by=?, note=? WHERE id=?",
            (status, utcnow(), by, note, approval_id),
        )
        self.store.log_event("human_intervention", action=status, approval=approval_id, by=by)

    def all(self, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM approvals" + (" WHERE status=?" if status else "") + " ORDER BY requested_at, id"
        return [dict(r) for r in self.store.query(sql, (status,) if status else ())]

    def pending(self) -> list[dict[str, Any]]:
        return self.all("pending")
