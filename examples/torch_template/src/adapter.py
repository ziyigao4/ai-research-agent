"""PyTorch adapter template. Copy this project (`research-agent init NAME --template torch_template`) and edit.

Everything domain-specific is here: data, model, training loop. The platform supplies splitting,
sandboxing, seeds, tracking, statistics and reporting.
"""

from pathlib import Path
from typing import Any

import evaluation
import numpy as np
import torch
from torch import nn

from research_agent.adapters.base import DatasetBundle, ProjectAdapter, SplitSpec, TrainData
from research_agent.models import ResourceEstimate


def make_spiral(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = rng.uniform(0.3, 3.0, n)
    angle = t * 2.2 + y * np.pi
    X = np.stack([t * np.cos(angle), t * np.sin(angle)], axis=1) + rng.normal(0, 0.15, (n, 2))
    return X.astype(np.float32), y


class Adapter(ProjectAdapter):
    name = "torch_mlp_spiral"
    primary_metric = "accuracy"
    training_param_names = ("lr", "epochs")  # recorded as training configuration, the rest as model configuration

    def load_dataset(self) -> DatasetBundle:
        X, y = make_spiral()
        return DatasetBundle(
            name="synthetic-spiral",
            X=X,
            y=y,
            labeled=np.ones(len(y), dtype=bool),
            version="seed0-n600",
            license="synthetic (generated in code)",
        )

    def split_spec(self) -> SplitSpec:
        return SplitSpec(strategy="random", val_frac=0.2, test_frac=0.2, seed=1)

    def baseline_configs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "logistic_regression",
                "params": {"hidden": 0, "lr": 0.05, "epochs": 60},
                "rationale": "Linear model: simplest reference.",
            },
            {"name": "mlp_8", "params": {"hidden": 8, "lr": 0.05, "epochs": 60}},
        ]

    def search_space(self) -> dict[str, list[Any]]:
        return {"hidden": [8, 32], "lr": [0.01, 0.05], "epochs": [60]}

    def train(self, params: dict[str, Any], data: TrainData, seed: int, workdir: Path) -> Any:
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        X = torch.from_numpy(data.X[data.labeled])
        y = torch.from_numpy(data.y[data.labeled]).long()
        h = params["hidden"]
        model = nn.Linear(2, 2) if h == 0 else nn.Sequential(nn.Linear(2, h), nn.Tanh(), nn.Linear(h, 2))
        opt = torch.optim.Adam(model.parameters(), lr=params["lr"])
        for _ in range(params["epochs"]):
            opt.zero_grad()
            nn.functional.cross_entropy(model(X), y).backward()
            opt.step()
        torch.save(model.state_dict(), workdir / "model.pt")  # checkpoint: stored as an MLflow artifact
        return model

    def predict(self, model: Any, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(X)).argmax(dim=1).numpy()

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        return evaluation.metrics(y_true, y_pred)

    def estimate_resources(self, params: dict[str, Any]) -> ResourceEstimate:
        return ResourceEstimate(wall_seconds=10.0, gpu_hours=0.0, memory_mb=1024)

    def scientific_constraints(self) -> list[str]:
        return ["Synthetic data: results say nothing about real datasets."]
