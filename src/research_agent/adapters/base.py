"""Project adapter: the ONLY place project-specific research logic lives.

The platform owns splitting, label hiding, metric bookkeeping and tracking.
The adapter owns: how to load data, how to train, how to predict, how to score.

Contract highlights (enforced by the worker, not by trust):
  * `train` only ever receives training rows. Validation/test labels are never passed to adapter code.
  * `predict` receives features only.
  * `compute_metrics` is called by the platform with (y_true, y_pred); put it in a protected file.
"""

from __future__ import annotations

import importlib.util
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..models import LabelProvenance, ResourceEstimate


@dataclass
class DatasetBundle:
    name: str
    X: np.ndarray  # (n, d) numeric features (or embeddings) - used for duplicate checks and training
    y: np.ndarray  # (n,) labels; value is ignored where labeled is False
    labeled: np.ndarray  # (n,) bool
    version: str = "unversioned"
    source_url: str = ""
    license: str = "unknown"
    modality: str = "tabular"
    ids: np.ndarray | None = None
    provenance: np.ndarray | None = None  # (n,) LabelProvenance values; default: gold where labeled
    groups: np.ndarray | None = None  # scene / entity / patient id ...
    timestamps: np.ndarray | None = None  # sortable
    coords: np.ndarray | None = None  # (n, 2) lat, lon
    metadata: dict[str, np.ndarray] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    teacher_train_ids: np.ndarray | None = None  # ids a pseudo-label teacher was trained on, if any

    def __post_init__(self) -> None:
        n = len(self.X)
        self.labeled = np.asarray(self.labeled, dtype=bool)
        if self.ids is None:
            self.ids = np.array([f"{i:08d}" for i in range(n)])
        if self.provenance is None:
            self.provenance = np.where(self.labeled, LabelProvenance.GOLD.value, LabelProvenance.NONE.value)
        for name in ("y", "labeled", "ids", "provenance", "groups", "timestamps", "coords"):
            arr = getattr(self, name)
            if arr is not None and len(arr) != n:
                raise ValueError(f"DatasetBundle.{name} has length {len(arr)}, expected {n}")

    @property
    def gold(self) -> np.ndarray:
        return self.labeled & (self.provenance == LabelProvenance.GOLD.value)


@dataclass
class SplitSpec:
    strategy: str = "random"  # random | group | temporal | geographic
    val_frac: float = 0.2
    test_frac: float = 0.2
    seed: int = 12345
    geo_cell_deg: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class TrainData:
    """What adapter training code is allowed to see."""

    X: np.ndarray
    y: np.ndarray
    labeled: np.ndarray
    provenance: np.ndarray
    ids: np.ndarray


class ProjectAdapter(ABC):
    name: str = "project"
    primary_metric: str = "accuracy"
    higher_is_better: bool = True

    # ---- dataset loading
    @abstractmethod
    def load_dataset(self) -> DatasetBundle: ...

    def split_spec(self) -> SplitSpec:
        return SplitSpec()

    # ---- experiment space
    @abstractmethod
    def baseline_configs(self) -> list[dict[str, Any]]:
        """Named baselines: [{'name': ..., 'params': {...}}]. The first should be the simplest feasible one."""

    @abstractmethod
    def search_space(self) -> dict[str, list[Any]]: ...

    def canonicalize(self, params: dict[str, Any]) -> dict[str, Any]:
        """Collapse configurations that are equivalent (e.g. drop parameters another setting disables)."""
        return params

    # ---- training / evaluation entrypoints
    @abstractmethod
    def train(self, params: dict[str, Any], data: TrainData, seed: int, workdir: Path) -> Any: ...

    @abstractmethod
    def predict(self, model: Any, X: np.ndarray) -> np.ndarray: ...

    # ---- metric extraction (protected evaluation code)
    @abstractmethod
    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]: ...

    # ---- resources and constraints
    def estimate_resources(self, params: dict[str, Any]) -> ResourceEstimate:
        return ResourceEstimate()

    def scientific_constraints(self) -> list[str]:
        return []


def load_adapter(project_dir: Path, ref: str) -> ProjectAdapter:
    """Load 'relative/file.py:ClassName' from a project workspace."""
    file_part, _, cls_name = ref.partition(":")
    path = (project_dir / file_part).resolve()
    if not path.is_relative_to(project_dir.resolve()):
        raise ValueError("adapter must live inside the project workspace")
    if not path.exists():
        raise FileNotFoundError(f"adapter file not found: {path}")
    mod_name = f"_ra_adapter_{abs(hash(str(path)))}"
    # Project files import each other by bare name (e.g. `import evaluation`). Drop same-named modules
    # cached from a different project so two projects in one process can never share code.
    for sibling in path.parent.glob("*.py"):
        cached = sys.modules.get(sibling.stem)
        if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve() != sibling.resolve():
            del sys.modules[sibling.stem]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    adapter = getattr(module, cls_name or "Adapter")()
    if not isinstance(adapter, ProjectAdapter):
        raise TypeError(f"{ref} is not a ProjectAdapter")
    return adapter
