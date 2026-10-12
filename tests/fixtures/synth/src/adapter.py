"""Deterministic synthetic fixture: Gaussian blobs + a noisy nearest-centroid classifier. Pure NumPy.

Behaviour is switched through src/settings.json so tests can create label gaps, leakage and failures.
"""

import json
import os
import time
from pathlib import Path

import evaluation
import numpy as np

from research_agent.adapters.base import DatasetBundle, ProjectAdapter, SplitSpec, TrainData
from research_agent.models import ResourceEstimate

HERE = Path(__file__).parent
SETTINGS = {"labeled_fraction": 1.0, "n": 300, "groups": False, "split": "random", "duplicates": 0, "est_seconds": 1.0}
if (HERE / "settings.json").exists():
    SETTINGS.update(json.loads((HERE / "settings.json").read_text()))


class Adapter(ProjectAdapter):
    name = "synth"

    def load_dataset(self) -> DatasetBundle:
        rng = np.random.default_rng(7)
        n = SETTINGS["n"]
        y = rng.integers(0, 3, n)
        centers = rng.normal(0, 2.0, (3, 6))
        X = centers[y] + rng.normal(0, 1.6, (n, 6))
        for i in range(SETTINGS["duplicates"]):
            X[n - 1 - i] = X[i]
            y[n - 1 - i] = y[i]
        labeled = rng.random(n) < SETTINGS["labeled_fraction"]
        return DatasetBundle(
            name="synthetic-blobs",
            X=X,
            y=np.where(labeled, y, -1),
            labeled=labeled,
            version="v1",
            license="synthetic (generated in code)",
            groups=(np.arange(n) // 10) if SETTINGS["groups"] else None,
        )

    def split_spec(self) -> SplitSpec:
        return SplitSpec(strategy=SETTINGS["split"], val_frac=0.25, test_frac=0.25, seed=3)

    def baseline_configs(self):
        return [
            {"name": "majority", "params": {"model": "majority", "shrink": 0.0, "noise": 0.0}},
            {"name": "centroid", "params": {"model": "centroid", "shrink": 0.0, "noise": 0.5}},
        ]

    def search_space(self):
        return {"model": ["centroid"], "shrink": [0.0, 0.5, 0.9], "noise": [0.5, 2.0]}

    def train(self, params, data: TrainData, seed: int, workdir: Path):
        if params.get("mode") == "crash":
            raise RuntimeError("intentional crash")
        if params.get("mode") == "flaky":  # fails the first time it is ever run, then succeeds
            marker = HERE.parent / "artifacts" / "flaky.marker"
            if not marker.exists():
                marker.parent.mkdir(exist_ok=True)
                marker.write_text("x")
                raise RuntimeError("transient failure")
        if params.get("mode") == "sleep":
            time.sleep(30)
        if params.get("mode") == "dump_env":
            (workdir / "env.json").write_text(json.dumps(dict(os.environ)))
        (workdir / "seen.json").write_text(json.dumps({"n": len(data.X), "labeled": int(data.labeled.sum())}))
        X, y = data.X[data.labeled], data.y[data.labeled]
        if params["model"] == "majority":
            vals, counts = np.unique(y, return_counts=True)
            return {"majority": int(vals[np.argmax(counts)])}
        rng = np.random.default_rng(seed)
        classes = np.unique(y)
        cents = np.stack([X[y == c].mean(axis=0) for c in classes])
        cents = (
            cents * (1 - params["shrink"])
            + X.mean(axis=0) * params["shrink"]
            + rng.normal(0, params["noise"], cents.shape)
        )
        return {"classes": classes, "centroids": cents}

    def predict(self, model, X):
        if "majority" in model:
            return np.full(len(X), model["majority"])
        d = ((X[:, None, :] - model["centroids"][None]) ** 2).sum(-1)
        return model["classes"][d.argmin(axis=1)]

    def compute_metrics(self, y_true, y_pred):
        return evaluation.metrics(y_true, y_pred)

    def estimate_resources(self, params):
        return ResourceEstimate(wall_seconds=SETTINGS["est_seconds"])
