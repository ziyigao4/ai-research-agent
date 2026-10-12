"""Experiment worker: the deterministic harness that runs inside the sandbox.

It, not the adapter and not an LLM, decides what data training code can see and computes the
metric bookkeeping:
  * the split is rebuilt from the immutable spec;
  * training code receives training rows only;
  * predictions for val (and test only under the confirmatory protocol) are scored against
    gold labels the adapter never received.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def run(project_dir: Path, run_dir: Path) -> int:
    from ..adapters.base import SplitSpec, TrainData, load_adapter
    from ..data.profile import fingerprint
    from ..data.splits import make_split

    result: dict = {"status": "failed", "metrics": {}, "error": "", "info": {}}
    t0 = time.monotonic()
    try:
        job = json.loads((run_dir / "job.json").read_text())
        spec = job["spec"]
        adapter = load_adapter(project_dir, job["adapter"])
        ds = adapter.load_dataset()
        fp = fingerprint(ds)
        result["dataset_fingerprint"] = fp
        if spec["dataset_fingerprint"] and spec["dataset_fingerprint"] != fp:
            raise RuntimeError(
                f"dataset fingerprint {fp} differs from the audited fingerprint {spec['dataset_fingerprint']}; re-run data-audit"
            )

        split = make_split(ds, SplitSpec(**spec["split"]))
        result["split_fingerprint"] = split.fingerprint(ds.ids)
        seed = int(spec["seed"])
        random.seed(seed)
        np.random.seed(seed)
        if "torch" in sys.modules:
            sys.modules["torch"].manual_seed(seed)

        tr = split.train
        data = TrainData(X=ds.X[tr], y=ds.y[tr], labeled=ds.labeled[tr], provenance=ds.provenance[tr], ids=ds.ids[tr])
        params = {**spec["model_cfg"], **spec["training_cfg"]}
        workdir = run_dir / "checkpoints"
        workdir.mkdir(exist_ok=True)
        model = adapter.train(params, data, seed, workdir)

        eval_splits = {"val": split.val}
        if spec["evaluation_protocol"] == "confirmatory":
            eval_splits["test"] = split.test
        preds = {}
        for name, idx in eval_splits.items():
            if len(idx) == 0:
                raise RuntimeError(f"empty {name} split: no gold labels to evaluate on")
            y_pred = np.asarray(adapter.predict(model, ds.X[idx]))
            if len(y_pred) != len(idx):
                raise RuntimeError(f"predict returned {len(y_pred)} predictions for {len(idx)} {name} rows")
            metrics = {k: float(v) for k, v in adapter.compute_metrics(ds.y[idx], y_pred).items()}
            bad = [k for k, v in metrics.items() if not math.isfinite(v)]
            if bad:
                raise RuntimeError(f"non-finite metrics on {name}: {bad}")
            result["metrics"][name] = metrics
            preds[f"{name}_ids"], preds[f"{name}_pred"] = ds.ids[idx], y_pred
        np.savez(run_dir / "predictions.npz", **preds)
        result["info"] = {
            "n_train": int(len(tr)), "n_train_labeled": int(ds.labeled[tr].sum()),
            "n_val": int(len(split.val)), "n_test": int(len(split.test)), "test_evaluated": "test" in eval_splits,
        }  # fmt: skip
        result["status"] = "completed"
    except Exception as e:  # noqa: BLE001 - every failure must end up in result.json
        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    result["train_eval_seconds"] = round(time.monotonic() - t0, 4)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    sys.exit(run(a.project, a.run))


if __name__ == "__main__":
    main()
