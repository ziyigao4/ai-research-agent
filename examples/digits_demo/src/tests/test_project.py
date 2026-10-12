import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluation  # noqa: E402
from adapter import Adapter  # noqa: E402


def test_metrics_on_known_values():
    m = evaluation.classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert m["accuracy"] == 0.75
    assert abs(m["macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-12


def test_withheld_labels_are_removed():
    ds = Adapter().load_dataset()
    assert (ds.y[~ds.labeled] == -1).all()
    assert 0.25 < ds.labeled.mean() < 0.35


def test_canonicalize_collapses_equivalent_configs():
    a = Adapter()
    assert a.canonicalize(
        {"model": "nearest_centroid", "C": 10.0, "self_training": True, "threshold": 0.7}
    ) == a.canonicalize({"model": "nearest_centroid", "C": 0.1, "self_training": False, "threshold": 0.99})
