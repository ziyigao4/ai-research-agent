"""Deterministic train/val/test splitting owned by the platform.

Invariant: validation and test rows are drawn ONLY from gold-labelled examples.
Weak, pseudo and synthetic labels can be used for training but can never be scored against.
Unlabelled rows always go to train (available for self/semi-supervised objectives).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ..adapters.base import DatasetBundle, SplitSpec


@dataclass
class Split:
    train: np.ndarray  # index arrays
    val: np.ndarray
    test: np.ndarray

    def fingerprint(self, ids: np.ndarray) -> str:
        h = hashlib.sha256()
        for part in (self.train, self.val, self.test):
            h.update("|".join(sorted(map(str, ids[part]))).encode())
            h.update(b"#")
        return h.hexdigest()[:16]


def geo_cells(coords: np.ndarray, cell_deg: float) -> np.ndarray:
    cells = np.floor(np.asarray(coords, dtype=float) / cell_deg).astype(int)
    return np.array([f"{a}_{b}" for a, b in cells])


def _assign_units(
    units: np.ndarray, pool: np.ndarray, spec: SplitSpec, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Assign whole units (groups/cells) to val and test. Returns boolean masks over all rows."""
    uniq = np.unique(units[pool])
    rng.shuffle(uniq)
    n_test = max(1, round(len(uniq) * spec.test_frac)) if spec.test_frac > 0 else 0
    n_val = max(1, round(len(uniq) * spec.val_frac)) if spec.val_frac > 0 else 0
    if n_test + n_val >= len(uniq):
        raise ValueError(f"not enough distinct groups ({len(uniq)}) for a {spec.strategy} split")
    test_units, val_units = set(uniq[:n_test]), set(uniq[n_test : n_test + n_val])
    return np.isin(units, list(val_units)), np.isin(units, list(test_units))


def make_split(ds: DatasetBundle, spec: SplitSpec) -> Split:
    n = len(ds.X)
    rng = np.random.default_rng(spec.seed)
    gold = ds.gold
    pool = np.flatnonzero(gold)
    if len(pool) == 0:
        return Split(np.arange(n), np.array([], dtype=int), np.array([], dtype=int))

    if spec.strategy == "random":
        perm = rng.permutation(pool)
        n_test, n_val = int(round(len(pool) * spec.test_frac)), int(round(len(pool) * spec.val_frac))
        test, val = perm[:n_test], perm[n_test : n_test + n_val]
        held = np.zeros(n, dtype=bool)
        held[test] = held[val] = True
        return Split(np.flatnonzero(~held), np.sort(val), np.sort(test))

    if spec.strategy in ("group", "geographic"):
        if spec.strategy == "group":
            if ds.groups is None:
                raise ValueError("group split requested but the dataset has no groups")
            units = np.asarray(ds.groups).astype(str)
        else:
            if ds.coords is None:
                raise ValueError("geographic split requested but the dataset has no coordinates")
            units = geo_cells(ds.coords, spec.geo_cell_deg)
        val_mask, test_mask = _assign_units(units, pool, spec, rng)
        # Rows in a held-out unit never train - including unlabelled ones (same scene/entity/cell).
        train = np.flatnonzero(~val_mask & ~test_mask)
        return Split(train, np.flatnonzero(val_mask & gold), np.flatnonzero(test_mask & gold))

    if spec.strategy == "temporal":
        if ds.timestamps is None:
            raise ValueError("temporal split requested but the dataset has no timestamps")
        ts = np.asarray(ds.timestamps)
        order = pool[np.argsort(ts[pool], kind="stable")]
        n_test, n_val = int(round(len(pool) * spec.test_frac)), int(round(len(pool) * spec.val_frac))
        test = order[len(order) - n_test :]
        val = order[len(order) - n_test - n_val : len(order) - n_test]
        cutoff = ts[val].min() if len(val) else (ts[test].min() if len(test) else None)
        # Everything at or after the first held-out timestamp is excluded from training.
        train_mask = np.ones(n, dtype=bool) if cutoff is None else ts < cutoff
        return Split(np.flatnonzero(train_mask), np.sort(val), np.sort(test))

    raise ValueError(f"unknown split strategy '{spec.strategy}'")
