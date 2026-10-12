# Agent Workflow

```
PROPOSAL_INGESTION → LITERATURE_REVIEW → DATA_DISCOVERY → DATA_FEASIBILITY_REVIEW → RESEARCH_DESIGN
      → BASELINE_IMPLEMENTATION → EXPERIMENT_EXECUTION → EXPERIMENT_ANALYSIS → RESEARCH_ITERATION → FINAL_REPORT
                                          ▲                                           │
                                          └────────────── loop (bounded) ─────────────┘
```

Statuses: `ACTIVE`, `WAITING_FOR_APPROVAL`, `BLOCKED`, `FAILED`, `PAUSED`, `BUDGET_EXHAUSTED`, `COMPLETED`.

## The contract every phase follows

`phases/base.py::PhaseHandler` — each phase declares `inputs`, `outputs` (artifact keys), `completion`, `approval`,
`failure_states`, `max_attempts`, and implements `run()` and `validate()`.

The orchestrator's step (`orchestrator.py::step`):

1. `check_inputs` → `BLOCKED` if something is missing.
2. `run()` returns an **Outcome** (`DONE`, `LOOP`, `NEEDS_APPROVAL`, `BLOCKED`, `FAILED`, `BUDGET_EXHAUSTED`,
   `PAUSED`). Any exception becomes `FAILED`; `BudgetExceeded` becomes `BUDGET_EXHAUSTED`.
3. For `DONE`/`LOOP`, `validate()` re-checks the outputs. Problems turn the outcome into `FAILED`.
4. The attempt is appended to `phase_runs`.
5. `FAILED` is retried up to `max_attempts` (default 2), with a logged recovery event.
6. `Workflow.apply(outcome)` performs the transition. It **refuses** to advance unless the latest recorded run of the
   current phase is `DONE`/`LOOP` with zero validation problems, and only along `ALLOWED_PHASE_MOVES` (next phase, or
   `RESEARCH_ITERATION → EXPERIMENT_EXECUTION`).

Handlers never set workflow state themselves and no LLM tool can reach `Workflow`.

## Phase reference

| Phase | Inputs | Outputs | Completion / validation | Approval | Failure states |
|---|---|---|---|---|---|
| **PROPOSAL_INGESTION** | files in `proposal/` | `research_spec.yaml` | spec has a research question | if the spec contains assumptions marked `needs_approval` | `BLOCKED`: no proposal, unreadable PDF, no research question. `FAILED`: LLM never returns valid JSON |
| **LITERATURE_REVIEW** | spec, `network.*` config | `literature_review.md`, `literature_matrix.csv` | both written; "no source configured" is a valid, explicit result | none (sources are opt-in config) | source errors are logged per source and shown in the review |
| **DATA_DISCOVERY** | spec, adapter (optional), allowed sources | `dataset_candidates.json` | written, with verified vs. claimed fields | none (nothing is downloaded) | a missing adapter is recorded; next phase blocks |
| **DATA_FEASIBILITY_REVIEW** | profile, candidates, planned split | `data_feasibility.md` | decision recorded | `FEASIBLE_WITH_MODIFICATIONS` | `BLOCKED` on `BLOCKED` / `NEEDS_ANNOTATION` or a rejected approval |
| **RESEARCH_DESIGN** | spec, feasibility, adapter, budget | `research_plan.md`, `experiment_plan.yaml` | ≥ 1 baseline; plan approved | always (bound to plan hash) | `BLOCKED`: no adapter, no baseline, plan rejected |
| **BASELINE_IMPLEMENTATION** | approved plan, `src/` | committed code, pinned protected hashes, baseline experiment records | ≥ 1 experiment registered | if protected files changed | `FAILED`: project tests fail (log saved). `BLOCKED`: no adapter |
| **EXPERIMENT_EXECUTION** | runnable experiment records | run records, MLflow runs, artifacts | no experiment left runnable | if protected files changed | `FAILED`: repeated failures or nothing completed. `BUDGET_EXHAUSTED`: compute. `PAUSED`. `BLOCKED`: GPU needed but not authorised |
| **EXPERIMENT_ANALYSIS** | MLflow + run records | `results_summary.md`, `experiment_history.csv` | every completed run found in MLflow and equal to its record | none | `FAILED` on any mismatch |
| **RESEARCH_ITERATION** | analysis, budget, search space | next experiment records, or the stop decision | if looping, something must be runnable | expensive or GPU runs | bounded by five stop rules + step limit |
| **FINAL_REPORT** | everything | `final_report.md`, `research_log.md` | both written → `COMPLETED` | none | — |

## The research loop in detail

`RESEARCH_ITERATION` (`phases/experiments.py`) does three things, in order:

**1. Check stopping conditions** — all computed from the database:

| Condition | Rule |
|---|---|
| Maximum experiments | exploratory runs ≥ `budget.max_experiments`, or fewer runs left than one configuration needs (one per seed) |
| GPU / compute budget | summed runtime ≥ `max_compute_seconds` / `max_gpu_hours` |
| Token or API budget | `max_llm_tokens` / `max_llm_cost_usd` reached |
| No meaningful progress | last `patience` candidate configurations did not beat the running best by `min_delta` |
| Repeated execution failure | `max_consecutive_failures` failed runs in a row |
| Required human approval | the next run needs approval (waits), or approval was declined (stops) |
| Objectives completed | the declared search space is exhausted |
| Missing required data | handled earlier: feasibility blocks before any experiment exists |

**2. If none applies, get one proposal and gate it.** The reasoner sees the search space, the per-configuration
results and selected memory. `validate_proposal` then requires: every key in the search space, every value from the
declared lists, canonical form not already tried. An LLM proposal that fails is logged and replaced by the deterministic
proposer. The accepted configuration is registered once per seed with its hypothesis, parent experiment and estimated
cost → `LOOP`.

**3. If stopping, run the confirmatory stage once.** The selected configuration, the simple baseline and the best
baseline are registered under the `confirmatory` protocol (the only one in which the worker scores the test split) →
`LOOP` one last time → analysis → the loop closes → `FINAL_REPORT`. If performance claims are blocked by the data
review, this stage is skipped and the report says why.

The three experiment stages:

| Stage | Data scored | Used for | Reported as |
|---|---|---|---|
| exploratory | validation | probing | never a result |
| model selection | validation | choosing a configuration | selection evidence, explicitly "not a claim" |
| confirmatory | **test**, once | the conclusion | the only numbers in "Conclusions" |

## After each experiment batch: analysis

`build_analysis` reads each completed run back from MLflow, checks it equals the immutable run record, groups by
configuration, and computes mean ± std over seeds and paired comparisons against the best baseline. Failed and
incomplete runs are listed, never dropped silently. The reasoner may add explanations and missing controls; these are
written under "Interpretation (hypotheses, not findings)" and stored in memory as hypotheses.

Verdict rules (`analysis/stats.py`):

- 1 paired seed → "inconclusive: single seed, no uncertainty estimate"
- 2 paired seeds → "inconclusive: only 2 paired seeds"
- ≥ 3 and the 95% t-interval of the paired difference includes 0 → "inconclusive"
- ≥ 3 and it excludes 0 → "supported: A is better/worse than B across seeds"

The interval reflects seed variance on one fixed split. That caveat is printed wherever verdicts appear.

## Pause, resume, interruption

- `pause` sets a flag. A running workflow checks it between phases and between experiments, and passes it to the
  executor as a cancellation signal for the run in flight. A cancelled run is recorded and re-run after `resume`.
- A crash needs no special handling: `resume` (or `run`) re-enters the current phase. Finished experiments are skipped;
  an attempt that was mid-flight becomes an `interrupted` record and is re-run.
- `run` never un-pauses, un-blocks or bypasses a pending approval. Only `resume` reactivates, and the phase then
  re-checks its own preconditions — resuming a data-blocked project without fixing the data blocks again.

## Coding agent

`research-agent code NAME "task"` (needs an LLM). See `coding/agent.py`:

1. `git worktree add` on a fresh branch `agent/task-<id>` — your checkout is untouched.
2. Tool loop with `list_files`, `read_file` (250-line slices), `search`, `write_file`, `run_tests`.
3. `write_file` enforces the allowlist and refuses protected paths; path traversal is rejected.
4. When the model stops, the module itself runs the test suite. That run, not the model's summary, decides success.
5. Diff, test output and the full decision log are saved under `artifacts/coding/<task-id>/`.
6. Commit on the task branch only if tests pass and no policy violation occurred. Nothing is merged for you.
