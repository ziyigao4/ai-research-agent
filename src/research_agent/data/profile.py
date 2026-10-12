"""Verified dataset inspection and leakage checks. Everything here is computed from the actual data."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np

from ..adapters.base import DatasetBundle, SplitSpec
from ..models import DatasetProfile, LabelProvenance, LeakageFinding
from .splits import Split, geo_cells

NEAR_DUP_MAX_ROWS = 20000
NEAR_DUP_REL = 0.05


def row_hashes(X: np.ndarray) -> np.ndarray:
    X = np.ascontiguousarray(np.asarray(X).reshape(len(X), -1))
    return np.array([hashlib.blake2b(row.tobytes(), digest_size=8).hexdigest() for row in X])


def fingerprint(ds: DatasetBundle) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ds.X).tobytes())
    h.update("|".join(map(str, np.where(ds.labeled, ds.y, "∅"))).encode())
    h.update("|".join(map(str, ds.provenance)).encode())
    return h.hexdigest()[:16]


def standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    std = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(std == 0, 1, std)


def near_duplicate_pairs(
    ZA: np.ndarray, ZB: np.ndarray | None = None, rel: float = NEAR_DUP_REL, chunk: int = 1024
) -> int:
    """Count rows of ZA that have a near-identical but not identical partner in ZB (or elsewhere in ZA).

    Inputs must be standardised with `standardize` over the whole dataset. Two independent rows are about
    sqrt(2d) apart in that space; a pair closer than `rel` times that (default 5%) is flagged.
    """
    same = ZB is None
    ZB = ZA if same else ZB
    if len(ZA) == 0 or len(ZB) == 0:
        return 0
    limit2 = (rel * np.sqrt(2 * ZA.shape[1])) ** 2
    nb = (ZB**2).sum(axis=1)
    hits = 0
    for start in range(0, len(ZA), chunk):
        a = ZA[start : start + chunk]
        d2 = np.maximum((a**2).sum(axis=1)[:, None] + nb[None, :] - 2 * a @ ZB.T, 0)
        d2[d2 < 1e-12] = np.inf  # identical rows (and self-matches) are counted by the exact-duplicate check
        hits += int((d2.min(axis=1) <= limit2).sum())
    return hits


def profile_dataset(ds: DatasetBundle) -> DatasetProfile:
    n = len(ds.X)
    hashes = row_hashes(ds.X)
    exact = n - len(set(hashes))
    notes = list(ds.notes)
    if n <= NEAR_DUP_MAX_ROWS:
        near = near_duplicate_pairs(standardize(ds.X))
    else:
        near = -1
        notes.append(f"near-duplicate scan skipped: {n} rows exceeds the {NEAR_DUP_MAX_ROWS}-row exhaustive limit")
    labels = ds.y[ds.labeled]
    return DatasetProfile(
        name=ds.name,
        version=ds.version,
        fingerprint=fingerprint(ds),
        num_examples=n,
        num_features=int(np.prod(ds.X.shape[1:])) if ds.X.ndim > 1 else 1,
        num_labeled=int(ds.labeled.sum()),
        label_coverage=float(ds.labeled.mean()) if n else 0.0,
        num_gold=int(ds.gold.sum()),
        provenance_counts={k: int(v) for k, v in Counter(map(str, ds.provenance)).items()},
        class_counts={str(k): int(v) for k, v in sorted(Counter(labels.tolist()).items(), key=lambda kv: str(kv[0]))}
        if len(labels) and len(set(labels.tolist())) <= 200
        else {},
        exact_duplicates=exact,
        near_duplicates=near,
        has_groups=ds.groups is not None,
        has_timestamps=ds.timestamps is not None,
        has_coords=ds.coords is not None,
        metadata_columns=sorted(ds.metadata),
        storage_mb=round(ds.X.nbytes / 1e6, 3),
        notes=notes,
    )


def _finding(check: str, count: int, bad: str, ok: str, critical: bool = True) -> LeakageFinding:
    if count > 0:
        return LeakageFinding(
            check=check, severity="critical" if critical else "warning", detail=bad.format(n=count), count=count
        )
    return LeakageFinding(check=check, severity="ok", detail=ok)


def leakage_checks(ds: DatasetBundle, split: Split, spec: SplitSpec) -> list[LeakageFinding]:
    """Run every leakage check on the exact split that experiments will use."""
    out: list[LeakageFinding] = []
    tr, va, te = split.train, split.val, split.test
    held = np.concatenate([va, te])
    NA = "not_applicable"

    if len(held) == 0:
        return [
            LeakageFinding(
                check="evaluation_split",
                severity="critical",
                detail="No gold-labelled rows: no validation/test split can be built.",
            )
        ]

    # 1. split contamination by id
    ids = ds.ids
    overlap = len(set(ids[tr]) & set(ids[held])) + len(set(ids[va]) & set(ids[te]))
    out.append(
        _finding(
            "split_contamination",
            overlap,
            "{n} ids appear in more than one split.",
            "No id appears in more than one split.",
        )
    )

    # 2. exact duplicates across splits
    hashes = row_hashes(ds.X)
    train_hashes = set(hashes[tr])
    dup = int(sum(h in train_hashes for h in hashes[held]))
    out.append(
        _finding(
            "exact_duplicates_across_splits",
            dup,
            "{n} held-out rows are byte-identical to a training row.",
            "No held-out row is identical to a training row.",
        )
    )

    # 3. near duplicates across splits
    if len(ds.X) <= NEAR_DUP_MAX_ROWS:
        Z = standardize(ds.X)
        near = near_duplicate_pairs(Z[held], Z[tr])
        out.append(
            _finding(
                "near_duplicates_across_splits",
                near,
                "{n} held-out rows have a near-identical (but not identical) training row.",
                "No near-duplicate pairs across train and held-out splits.",
                critical=False,
            )
        )
    else:
        out.append(
            LeakageFinding(
                check="near_duplicates_across_splits",
                severity="info",
                detail="Skipped: dataset too large for the exhaustive scan; sample or provide embeddings.",
            )
        )

    # 4. same-scene / same-entity contamination
    if ds.groups is not None:
        g = np.asarray(ds.groups).astype(str)
        shared = len(set(g[tr]) & set(g[held]))
        out.append(
            _finding(
                "group_overlap",
                shared,
                "{n} groups (scene/entity) appear in both train and held-out data. Use a group split.",
                "No group is shared between train and held-out data.",
            )
        )
    else:
        out.append(
            LeakageFinding(
                check="group_overlap",
                severity=NA,
                detail="Dataset declares no groups; same-entity contamination cannot be checked.",
            )
        )

    # 5. geographic overlap
    if ds.coords is not None:
        cells = geo_cells(ds.coords, spec.geo_cell_deg)
        shared = len(set(cells[tr]) & set(cells[held]))
        out.append(
            _finding(
                "geographic_overlap",
                shared,
                f"{{n}} {spec.geo_cell_deg}-degree cells contain both train and held-out rows.",
                "No geographic cell is shared.",
                critical=False,
            )
        )
    else:
        out.append(LeakageFinding(check="geographic_overlap", severity=NA, detail="Dataset has no coordinates."))

    # 6. temporal leakage
    if ds.timestamps is not None and len(tr):
        ts = np.asarray(ds.timestamps)
        late = int((ts[tr] >= ts[held].min()).sum())
        out.append(
            _finding(
                "temporal_leakage",
                late,
                "{n} training rows are dated at/after the earliest held-out row. Use a temporal split.",
                "All training rows precede the held-out period.",
            )
        )
    else:
        out.append(LeakageFinding(check="temporal_leakage", severity=NA, detail="Dataset has no timestamps."))

    # 7. metadata leakage: does a single metadata column predict the label far better than chance?
    gold_idx = np.flatnonzero(ds.gold)
    y = ds.y[gold_idx]
    leaky = []
    if len(gold_idx) and len(set(y.tolist())) > 1:
        majority = Counter(y.tolist()).most_common(1)[0][1] / len(y)
        for col, values in ds.metadata.items():
            v = np.asarray(values)[gold_idx].astype(str)
            if len(set(v)) > max(50, len(v) // 5):
                continue  # near-unique column (an id): memorisation, not a signal we can score this way
            correct = sum(Counter(y[v == u].tolist()).most_common(1)[0][1] for u in set(v))
            acc = correct / len(y)
            if acc >= 0.95 and acc - majority >= 0.2:
                leaky.append(f"{col} (predicts label with {acc:.0%} vs {majority:.0%} majority)")
        out.append(
            LeakageFinding(
                check="metadata_leakage",
                severity="warning",
                detail="Metadata nearly determines the label: " + "; ".join(leaky) + ". Exclude from model inputs.",
                count=len(leaky),
            )
            if leaky
            else LeakageFinding(
                check="metadata_leakage",
                severity="ok" if ds.metadata else NA,
                detail="No metadata column trivially predicts the label."
                if ds.metadata
                else "Dataset has no metadata columns.",
            )
        )
    else:
        out.append(
            LeakageFinding(check="metadata_leakage", severity=NA, detail="Needs at least two gold-labelled classes.")
        )

    # 8. pseudo-label contamination
    non_gold = int((ds.provenance[held] != LabelProvenance.GOLD.value).sum())
    teacher = (
        len(set(ds.teacher_train_ids.tolist()) & set(ids[held].tolist())) if ds.teacher_train_ids is not None else 0
    )
    detail_bad = []
    if non_gold:
        detail_bad.append(f"{non_gold} held-out rows carry non-gold labels")
    if teacher:
        detail_bad.append(f"{teacher} held-out rows were in the pseudo-label teacher's training set")
    out.append(
        LeakageFinding(
            check="pseudo_label_contamination",
            severity="critical",
            detail="; ".join(detail_bad) + ".",
            count=non_gold + teacher,
        )
        if detail_bad
        else LeakageFinding(
            check="pseudo_label_contamination",
            severity="ok",
            detail="Held-out splits contain only gold labels and no teacher-training rows.",
        )
    )
    return out
