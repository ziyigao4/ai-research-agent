"""SQLite store. One database per project => projects can never mix state.

Immutability is enforced in the schema with triggers, not by convention:
experiment specs cannot be updated or deleted, finalized runs cannot be changed,
and decided approvals cannot be re-decided.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    phase TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    steps INTEGER NOT NULL DEFAULT 0,
    pause_requested INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS phase_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phase TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    outputs TEXT NOT NULL DEFAULT '{}',
    problems TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    phase TEXT NOT NULL,
    summary TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    requested_at TEXT NOT NULL,
    decided_at TEXT,
    decided_by TEXT,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TRIGGER IF NOT EXISTS approvals_decided_immutable BEFORE UPDATE ON approvals
WHEN OLD.status != 'pending' BEGIN SELECT RAISE(ABORT, 'approval already decided'); END;
CREATE TRIGGER IF NOT EXISTS approvals_no_delete BEFORE DELETE ON approvals
BEGIN SELECT RAISE(ABORT, 'approval log is append-only'); END;

CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    status TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT '',
    supersedes INTEGER,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS memory_append_only BEFORE UPDATE ON memory
BEGIN SELECT RAISE(ABORT, 'memory is append-only; write a superseding item'); END;

CREATE TABLE IF NOT EXISTS records (
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (kind, key)
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    config_hash TEXT NOT NULL,
    spec TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS experiments_immutable BEFORE UPDATE ON experiments
BEGIN SELECT RAISE(ABORT, 'experiment specs are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiments_no_delete BEFORE DELETE ON experiments
BEGIN SELECT RAISE(ABORT, 'experiment specs are immutable'); END;

CREATE TABLE IF NOT EXISTS experiment_runs (
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT '{}',
    finalized INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    PRIMARY KEY (experiment_id, attempt)
);
CREATE TRIGGER IF NOT EXISTS runs_finalized_immutable BEFORE UPDATE ON experiment_runs
WHEN OLD.finalized = 1 BEGIN SELECT RAISE(ABORT, 'finalized run is immutable'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON experiment_runs
BEGIN SELECT RAISE(ABORT, 'run records are append-only'); END;

CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    task TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}'
);
"""


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.tx() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.tx() as c:
            return c.execute(sql, params).fetchall()

    def execute(self, sql: str, params: tuple = ()) -> None:
        with self.tx() as c:
            c.execute(sql, params)

    # ---- generic keyed JSON records (papers, dataset candidates, plan, analysis ...)
    def put_record(self, kind: str, key: str, data: Any) -> None:
        self.execute(
            "INSERT INTO records(kind,key,data,updated_at) VALUES(?,?,?,?) "
            "ON CONFLICT(kind,key) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
            (kind, key, json.dumps(data, default=str), utcnow()),
        )

    def get_record(self, kind: str, key: str) -> Any | None:
        rows = self.query("SELECT data FROM records WHERE kind=? AND key=?", (kind, key))
        return json.loads(rows[0]["data"]) if rows else None

    def list_records(self, kind: str) -> dict[str, Any]:
        rows = self.query("SELECT key,data FROM records WHERE kind=? ORDER BY key", (kind,))
        return {r["key"]: json.loads(r["data"]) for r in rows}

    # ---- events: tool failures, recoveries, transitions, human interventions
    def log_event(self, type_: str, **payload: Any) -> None:
        self.execute(
            "INSERT INTO events(ts,type,payload) VALUES(?,?,?)",
            (utcnow(), type_, json.dumps(payload, default=str)),
        )

    def events(self, type_: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT ts,type,payload FROM events" + (" WHERE type=?" if type_ else "") + " ORDER BY id"
        rows = self.query(sql, (type_,) if type_ else ())
        return [{"ts": r["ts"], "type": r["type"], **json.loads(r["payload"])} for r in rows]
