"""MLflow tracking, one tracking store per project (SQLite backend + local artifact directory)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from ..models import ExperimentSpec, RunResult


class MlflowTracker:
    def __init__(self, artifacts_dir: Path, project: str):
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        for noisy in ("mlflow", "alembic"):
            logging.getLogger(noisy).setLevel(logging.ERROR)
        from mlflow.tracking import MlflowClient

        for noisy in ("mlflow", "alembic"):  # mlflow reconfigures logging on import
            logging.getLogger(noisy).setLevel(logging.ERROR)

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.uri = f"sqlite:///{artifacts_dir / 'mlflow.db'}"
        self.client = MlflowClient(tracking_uri=self.uri)
        exp = self.client.get_experiment_by_name(project)
        self.experiment_id = exp.experiment_id if exp else self.client.create_experiment(
            project, artifact_location=(artifacts_dir / "mlruns").resolve().as_uri()
        )  # fmt: skip

    def log_run(self, spec: ExperimentSpec, result: RunResult, run_dir: Path) -> str:
        c = self.client
        tags = {
            "experiment_id": spec.experiment_id, "attempt": str(result.attempt), "config_hash": spec.config_hash,
            "config_name": spec.config_name, "purpose": spec.purpose, "protocol": spec.evaluation_protocol,
            "git_commit": spec.git_commit, "code_fingerprint": spec.code_fingerprint,
            "dataset_version": spec.dataset_version, "dataset_fingerprint": result.dataset_fingerprint or spec.dataset_fingerprint,
            "split_fingerprint": result.split_fingerprint, "parent_experiment": spec.parent_experiment or "",
            "proposed_by": spec.proposed_by, "status": result.status, "hypothesis": spec.hypothesis[:400],
        }  # fmt: skip
        run = c.create_run(self.experiment_id, run_name=f"{spec.experiment_id}-a{result.attempt}", tags=tags)
        rid = run.info.run_id
        for k, v in {**spec.model_cfg, **spec.training_cfg}.items():
            c.log_param(rid, k, v)
        c.log_param(rid, "seed", spec.seed)
        for split, metrics in result.metrics.items():
            for k, v in metrics.items():
                c.log_metric(rid, f"{split}_{k}", v)
        for k in ("runtime_s", "cpu_s", "max_rss_mb"):
            c.log_metric(rid, f"system_{k}", float(getattr(result, k)))
        if run_dir.exists():
            c.log_artifacts(rid, str(run_dir))  # result.json, logs, predictions, checkpoints
        c.set_terminated(rid, "FINISHED" if result.status == "completed" else "FAILED")
        return rid

    def metrics_for(self, experiment_id: str) -> dict[str, Any] | None:
        """Read back the latest completed run for an experiment - the source analysis trusts."""
        runs = self.client.search_runs(
            [self.experiment_id], filter_string=f"tags.experiment_id = '{experiment_id}' and tags.status = 'completed'",
            order_by=["attributes.start_time DESC"], max_results=1,
        )  # fmt: skip
        if not runs:
            return None
        r = runs[0]
        return {
            "run_id": r.info.run_id,
            "metrics": dict(r.data.metrics),
            "params": dict(r.data.params),
            "tags": dict(r.data.tags),
        }
