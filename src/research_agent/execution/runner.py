"""Experiment registry (immutable records) and the ExperimentRunner."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..models import ExperimentSpec, RunResult, utcnow
from ..storage import Store
from .executor import Executor, WorkerJob
from .tracking import MlflowTracker


def code_fingerprint(project_dir: Path, subdir: str = "src") -> str:
    h = hashlib.sha256()
    for f in sorted((project_dir / subdir).rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
            h.update(str(f.relative_to(project_dir)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


class ExperimentRegistry:
    def __init__(self, store: Store):
        self.store = store

    def next_id(self) -> str:
        n = self.store.query("SELECT COUNT(*) n FROM experiments")[0]["n"]
        return f"exp-{n + 1:04d}"

    def register(self, spec: ExperimentSpec) -> None:
        self.store.execute(
            "INSERT INTO experiments(experiment_id,config_hash,spec,created_at) VALUES(?,?,?,?)",
            (spec.experiment_id, spec.config_hash, spec.model_dump_json(), utcnow()),
        )

    def specs(self) -> list[ExperimentSpec]:
        return [
            ExperimentSpec.model_validate_json(r["spec"])
            for r in self.store.query("SELECT spec FROM experiments ORDER BY experiment_id")
        ]

    def attempts(self, experiment_id: str) -> list[dict[str, Any]]:
        rows = self.store.query(
            "SELECT * FROM experiment_runs WHERE experiment_id=? ORDER BY attempt", (experiment_id,)
        )
        return [{**dict(r), "result": json.loads(r["result"])} for r in rows]

    def status(self, experiment_id: str) -> str:
        att = self.attempts(experiment_id)
        if not att:
            return "planned"
        if any(a["status"] == "completed" for a in att):
            return "completed"
        return att[-1]["status"]

    def result(self, experiment_id: str) -> RunResult | None:
        for a in reversed(self.attempts(experiment_id)):
            if a["status"] == "completed":
                return RunResult.model_validate(a["result"])
        return None

    def runnable(self, max_retries: int) -> list[ExperimentSpec]:
        """Experiments still owed a run: never run, interrupted, or failed with retries left."""
        out = []
        for spec in self.specs():
            att = self.attempts(spec.experiment_id)
            st = self.status(spec.experiment_id)
            failures = sum(a["status"] == "failed" for a in att)
            if st in ("planned", "interrupted", "cancelled") or (st == "failed" and failures <= max_retries):
                out.append(spec)
        return out

    def begin(self, experiment_id: str) -> int:
        attempt = len(self.attempts(experiment_id)) + 1
        self.store.execute(
            "INSERT INTO experiment_runs(experiment_id,attempt,status,started_at) VALUES(?,?,?,?)",
            (experiment_id, attempt, "running", utcnow()),
        )
        return attempt

    def finalize(self, result: RunResult) -> None:
        self.store.execute(
            "UPDATE experiment_runs SET status=?, result=?, finalized=1, finished_at=? WHERE experiment_id=? AND attempt=?",
            (result.status, result.model_dump_json(), utcnow(), result.experiment_id, result.attempt),
        )

    def mark_interrupted(self) -> int:
        """Called on resume: attempts left 'running' by a crash become immutable 'interrupted' records."""
        rows = self.store.query("SELECT experiment_id, attempt FROM experiment_runs WHERE finalized=0")
        for r in rows:
            res = RunResult(
                experiment_id=r["experiment_id"],
                attempt=r["attempt"],
                status="interrupted",
                error="process ended before the run finished",
            )
            self.finalize(res)
        if rows:
            self.store.log_event(
                "recovery_attempt", tool="experiment_runner", reason="interrupted runs detected", count=len(rows)
            )
        return len(rows)

    def consecutive_failures(self) -> int:
        rows = self.store.query(
            "SELECT status FROM experiment_runs WHERE finalized=1 ORDER BY finished_at DESC, rowid DESC"
        )
        n = 0
        for r in rows:
            if r["status"] in ("failed", "timeout"):
                n += 1
            else:
                break
        return n


class ExperimentRunner:
    """Runs one immutable ExperimentSpec through an Executor and records the outcome everywhere it belongs."""

    def __init__(self, project_dir: Path, adapter_ref: str, store: Store, executor: Executor, tracker: MlflowTracker | None,
                 runs_dir: Path | None = None):  # fmt: skip
        self.project_dir, self.adapter_ref, self.store = project_dir, adapter_ref, store
        self.runs_dir = runs_dir or project_dir / "experiments" / "runs"
        self.executor, self.tracker = executor, tracker
        self.registry = ExperimentRegistry(store)

    def run(self, spec: ExperimentSpec, should_cancel: Callable[[], bool] = lambda: False) -> RunResult:
        attempt = self.registry.begin(spec.experiment_id)
        run_dir = self.runs_dir / spec.experiment_id / f"attempt-{attempt}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "job.json").write_text(
            json.dumps({"spec": spec.model_dump(mode="json"), "adapter": self.adapter_ref}, indent=2)
        )
        result = RunResult(
            experiment_id=spec.experiment_id, attempt=attempt, status="failed", artifact_dir=str(run_dir)
        )
        try:
            ex = self.executor.run(WorkerJob(self.project_dir, run_dir, spec.resource_limits), should_cancel)
            result.runtime_s, result.cpu_s, result.max_rss_mb = (
                round(ex.wall_s, 3),
                round(ex.cpu_s, 3),
                round(ex.max_rss_mb, 1),
            )
            out = run_dir / "result.json"
            if ex.timed_out:
                result.status, result.error = "timeout", f"exceeded {spec.resource_limits.timeout_s}s timeout"
            elif ex.cancelled:
                result.status, result.error = "cancelled", "cancelled on request"
            elif not out.exists():
                result.error = (
                    f"worker exited with code {ex.returncode} and wrote no result.json: {self._log_tail(run_dir)}"
                )
            else:
                payload = json.loads(out.read_text())
                result.metrics = payload.get("metrics", {})
                result.dataset_fingerprint = payload.get("dataset_fingerprint", "")
                result.split_fingerprint = payload.get("split_fingerprint", "")
                result.info = {
                    **payload.get("info", {}),
                    "gpu": spec.resource_limits.gpu,
                    "executor": self.executor.name,
                }
                if payload.get("status") == "completed" and ex.returncode == 0:
                    missing = [a for a in spec.expected_artifacts if not (run_dir / a).exists()]
                    if missing:
                        result.error = f"expected artifacts missing: {missing}"
                    elif not result.metrics.get("val"):
                        result.error = "worker reported success but produced no validation metrics"
                    else:
                        result.status = "completed"
                else:
                    result.error = payload.get("error") or f"worker exit code {ex.returncode}"
        except Exception as e:  # noqa: BLE001 - executor/infrastructure failure is a recorded failed run
            result.error = f"executor error: {type(e).__name__}: {e}"
        if self.tracker is not None:
            try:
                result.mlflow_run_id = self.tracker.log_run(spec, result, run_dir)
            except Exception as e:  # noqa: BLE001
                self.store.log_event(
                    "tool_failure", tool="mlflow", error=f"{type(e).__name__}: {e}", experiment=spec.experiment_id
                )
        self.registry.finalize(result)
        self.store.log_event("tool_call" if result.status == "completed" else "tool_failure", tool="experiment_runner",
                             experiment=spec.experiment_id, attempt=attempt, ok=result.status == "completed", error=result.error[:300])  # fmt: skip
        return result

    @staticmethod
    def _log_tail(run_dir: Path, n: int = 600) -> str:
        log = run_dir / "stdout.log"
        return log.read_text(errors="replace")[-n:] if log.exists() else "(no log)"
