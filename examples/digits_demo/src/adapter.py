"""Project adapter for the digits demo: the only project-specific glue the platform needs."""

from pathlib import Path
from typing import Any

import evaluation
import models
import numpy as np
import sklearn
from sklearn.datasets import load_digits

from research_agent.adapters.base import DatasetBundle, ProjectAdapter, SplitSpec, TrainData
from research_agent.models import ResourceEstimate

LABELED_FRACTION = 0.30
DEFAULTS = {"model": "logreg", "C": 1.0, "self_training": False, "threshold": 0.9}


class Adapter(ProjectAdapter):
    name = "digits_semi_supervised"
    primary_metric = "accuracy"
    higher_is_better = True

    def load_dataset(self) -> DatasetBundle:
        d = load_digits()
        keep = np.random.default_rng(20240101).random(len(d.target)) < LABELED_FRACTION
        return DatasetBundle(
            name="sklearn-digits-30pct-labels",
            X=d.data.astype(np.float64),
            y=np.where(keep, d.target, -1),  # withheld labels are removed, not just flagged
            labeled=keep,
            version=f"scikit-learn {sklearn.__version__} load_digits",
            source_url="https://scikit-learn.org/stable/datasets/toy_dataset.html#optical-recognition-of-handwritten-digits-dataset",
            license="CC BY 4.0 per the UCI ML Repository listing (declared here; not verified by this tool)",
            modality="image (8x8 grayscale, flattened)",
            notes=[
                f"{1 - LABELED_FRACTION:.0%} of labels are deliberately withheld by the adapter to simulate an incomplete label schema."
            ],
        )

    def split_spec(self) -> SplitSpec:
        return SplitSpec(strategy="random", val_frac=0.25, test_frac=0.25, seed=12345)

    def baseline_configs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "majority_class",
                "params": {**DEFAULTS, "model": "majority"},
                "rationale": "Simplest possible reference.",
            },
            {
                "name": "logreg_supervised",
                "params": dict(DEFAULTS),
                "rationale": "Supervised-only on the labelled subset.",
            },
        ]

    def search_space(self) -> dict[str, list[Any]]:
        # Declared in priority order: the factor the research question is about comes first.
        return {
            "self_training": [False, True],
            "threshold": [0.7, 0.9, 0.99],
            "model": ["logreg", "nearest_centroid"],
            "C": [0.1, 1.0, 10.0],
        }

    def canonicalize(self, params: dict[str, Any]) -> dict[str, Any]:
        p = {**DEFAULTS, **params}
        if p["model"] != "logreg":  # only the probabilistic model supports C and self-training
            p["C"], p["self_training"] = DEFAULTS["C"], False
        if not p["self_training"]:
            p["threshold"] = DEFAULTS["threshold"]
        return p

    def train(self, params: dict[str, Any], data: TrainData, seed: int, workdir: Path) -> Any:
        scaler, clf, info = models.fit(params, data.X, data.y, data.labeled, seed)
        (workdir / "training_info.txt").write_text(str(info))
        return scaler, clf

    def predict(self, model: Any, X: np.ndarray) -> np.ndarray:
        scaler, clf = model
        return clf.predict(scaler.transform(X))

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        return evaluation.classification_metrics(y_true, y_pred)

    def estimate_resources(self, params: dict[str, Any]) -> ResourceEstimate:
        return ResourceEstimate(wall_seconds=5.0, gpu_hours=0.0, memory_mb=512, storage_mb=1.0)

    def scientific_constraints(self) -> list[str]:
        return [
            "Pseudo-labels are used for training only; validation and test use the original gold labels.",
            "The labelled fraction is fixed at 30%; conclusions do not transfer to other fractions without re-running.",
        ]
