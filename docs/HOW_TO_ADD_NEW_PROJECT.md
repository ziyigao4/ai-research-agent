# How to Add a New Project

A project = a workspace directory + one `ProjectAdapter` class. Nothing in the platform needs to change.

## 1. Create the workspace

```bash
research-agent init satellite_retrieval
```

or start from a working example: `--template digits_demo` (scikit-learn) or `--template torch_template` (PyTorch).

```
projects/satellite_retrieval/
├── project.yaml      budgets, executor, LLM provider, allowed network sources, protected paths
├── proposal/         your proposal + the extracted research_spec.yaml
├── literature/       review, matrix, HTTP cache, your own papers
├── datasets/         candidates, feasibility report; put raw data in datasets/raw/ (protected, git-ignored)
├── methodology/      research_plan.md, experiment_plan.yaml
├── src/              adapter.py, evaluation.py, your model code, tests/
├── experiments/      experiment_history.csv, runs/<experiment-id>/attempt-N/
├── reports/          results_summary.md, research_log.md, final_report.md
├── memory/           research.db (all state)
└── artifacts/        MLflow store, coding-agent logs, benchmark runs
```

The workspace is its own git repo. The scaffold is committed on `main`; the agent only ever commits to `agent/work`
(and coding tasks to `agent/task-*`). Merging into `main` is always your decision.

## 2. Write the adapter

`src/adapter.py` must define `class Adapter(ProjectAdapter)`. The six responsibilities:

```python
from research_agent.adapters.base import DatasetBundle, ProjectAdapter, SplitSpec, TrainData
from research_agent.models import ResourceEstimate
import evaluation          # your protected metric code, src/evaluation.py
import models              # your editable training code, src/models.py

class Adapter(ProjectAdapter):
    name = "satellite_retrieval"
    primary_metric = "recall_at_10"
    higher_is_better = True

    # 1. Dataset loading -------------------------------------------------------------
    def load_dataset(self) -> DatasetBundle:
        X, y, labeled, scene_ids, lat_lon, dates = models.load_everything()
        return DatasetBundle(
            name="my-scenes", version="2024-06 export", X=X, y=y,
            labeled=labeled,              # False where there is no label; set y to a sentinel there
            groups=scene_ids,             # same scene/entity -> enables group split + overlap check
            coords=lat_lon,               # enables geographic split + overlap check
            timestamps=dates,             # enables temporal split + leakage check
            metadata={"sensor": sensors}, # checked for label leakage
            license="CC BY-NC 4.0", source_url="https://...",
        )

    def split_spec(self) -> SplitSpec:    # the platform builds the split; you only choose the strategy
        return SplitSpec(strategy="geographic", val_frac=0.15, test_frac=0.15, seed=7, geo_cell_deg=0.5)

    # 2. Experiment space ------------------------------------------------------------
    def baseline_configs(self):           # the first one should be the simplest feasible baseline
        return [{"name": "random_embedding", "params": {"encoder": "random", "dim": 64, "lr": 0.0}},
                {"name": "pretrained_frozen", "params": {"encoder": "resnet18", "dim": 64, "lr": 0.0}}]

    def search_space(self):               # ordered by relevance to the research question
        return {"encoder": ["resnet18", "vit_s"], "dim": [64, 256], "lr": [1e-4, 1e-3]}

    def canonicalize(self, params):       # optional: collapse equivalent configurations
        return params

    # 3. Training entrypoint ---------------------------------------------------------
    def train(self, params, data: TrainData, seed, workdir):
        return models.fit(params, data.X, data.y, data.labeled, seed, checkpoint_dir=workdir)

    # 4. Evaluation entrypoint -------------------------------------------------------
    def predict(self, model, X):
        return models.predict(model, X)

    # 5. Metric extraction (protected) -----------------------------------------------
    def compute_metrics(self, y_true, y_pred):
        return evaluation.retrieval_metrics(y_true, y_pred)   # must include primary_metric

    # 6. Resources and constraints ---------------------------------------------------
    def estimate_resources(self, params):
        return ResourceEstimate(wall_seconds=1800, gpu_hours=0.5, memory_mb=16000)

    def scientific_constraints(self):
        return ["Scenes from the same 0.5-degree cell never span train and test."]
```

What the platform guarantees in return:

- `train` receives **training rows only** (`TrainData`). Validation and test labels are never passed to your code.
- `predict` receives features only. The platform scores predictions with your `compute_metrics`.
- The test split is scored only in the confirmatory stage.
- Validation and test rows are drawn only from gold-labelled examples (`provenance == "gold"`). If you add weak or
  pseudo labels, set `DatasetBundle.provenance` accordingly; they become training-only automatically.
- Anything written to `workdir` is stored with the run and logged to MLflow (checkpoints, logs).

### Declaring non-gold labels

```python
provenance = np.where(human_labeled, "gold", np.where(teacher_labeled, "pseudo", "none"))
DatasetBundle(..., labeled=human_labeled | teacher_labeled, provenance=provenance,
              teacher_train_ids=ids_the_teacher_was_trained_on)   # lets the audit detect teacher/test overlap
```

### Recommended file layout

| File | Role | Protected? |
|---|---|---|
| `src/adapter.py` | wiring, data loading, split choice, search space | yes (hash-pinned) |
| `src/evaluation.py` | metric code | yes (hash-pinned) |
| `src/models.py`, others | models and training loops | no — this is what you and the coding agent iterate on |
| `src/tests/` | project tests, run before baselines are registered and by the coding agent | no |
| `datasets/raw/**` | data files | yes |

Change the lists under `code.allowed_globs` / `code.protected_globs` in `project.yaml` if your layout differs.

## 3. Configure

`project.yaml` (all fields have defaults; see `src/research_agent/config.py`):

```yaml
adapter: src/adapter.py:Adapter
budget:
  max_experiments: 24          # exploratory + model-selection runs (one per config per seed)
  max_compute_seconds: 86400
  max_gpu_hours: 12            # 0 means GPU runs are not authorised at all
  patience: 3                  # candidate configs without improvement before stopping
  min_delta: 0.002
approvals:
  experiment_seconds_threshold: 1800   # a proposed run estimated above this needs approval
execution:
  executor: docker             # local | docker | inprocess
  docker_image: research-agent-worker
  python: ""                   # local executor: interpreter that has your dependencies
  timeout_s: 7200
  seeds: [0, 1, 2]
min_eval_examples: 200         # gold rows required in each of val and test
```

## 4. Run it

```bash
research-agent ingest satellite_retrieval proposal.pdf
```

```bash
research-agent data-audit satellite_retrieval
```

Fix what the audit finds (it is cheap to iterate here — no experiment has run yet), then `plan`, `approve`, `run`.

## Checklist before trusting results

- [ ] `data_feasibility.md` has no `critical` leakage finding, and every `warning` is understood
- [ ] the split strategy matches how the model will be used (new places → geographic; future data → temporal)
- [ ] `src/tests/` covers `compute_metrics` on hand-checked values
- [ ] `estimate_resources` is roughly right (it drives approvals and the plan's cost estimate)
- [ ] the simplest baseline really is simple (majority class, random embedding, linear model)
- [ ] seeds ≥ 3, otherwise every comparison will read "inconclusive"

## Existing repository?

`research-agent ingest NAME /path/to/repo` stores a bounded structural summary (file tree, README excerpt, function
signatures) as proposal context. To *use* the repo's code, vendor or `pip install -e` it into the environment the
executor uses and call it from your adapter. The platform does not modify external repositories.
