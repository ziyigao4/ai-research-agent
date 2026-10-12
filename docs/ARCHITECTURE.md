# Architecture

## One picture

```
                         ┌───────────────────────────── CLI (cli.py) ─────────────────────────────┐
                         │ init  ingest  plan  data-audit  run  approve  pause  resume  report ... │
                         └───────────────────────────────────┬────────────────────────────────────┘
                                                             ▼
   ┌──────────────── Orchestrator (orchestrator.py) ── plain Python control flow ────────────────┐
   │   loop:  read state ─► run phase handler ─► validate outputs ─► record ─► guarded transition │
   └────┬─────────────────────────────┬──────────────────────────────┬───────────────────────────┘
        ▼                             ▼                              ▼
  Workflow state machine        Phase handlers (phases/)        Guards
  workflow/machine.py           one per phase, each with        approvals.py  (durable log)
  SQLite, append-only log       inputs/outputs/validate()       budget.py     (experiments, compute, tokens, $)
                                      │
        ┌─────────────────────────────┼───────────────────────────────────────────┐
        ▼                             ▼                                           ▼
  Reasoner (reasoner.py)        Deterministic modules                       ExperimentRunner (execution/)
  ├ LLMReasoner ─► llm/         ingestion/  literature/  data/              spec (immutable) ─► Executor ─► worker
  │   provider interface        analysis/   reporting/   memory/                 local sandbox │ Docker │ in-process
  │   OpenAI │ Anthropic        benchmarking/                                    worker ─► ProjectAdapter (your code)
  └ HeuristicReasoner                                                            results ─► SQLite + MLflow
      (no LLM, never invents)
```

Everything under `src/research_agent/` is the reusable platform. Everything project-specific lives in
`projects/<name>/` and reaches the platform through exactly one interface, `ProjectAdapter`.

## Why an LLM makes some decisions and code makes others

The split follows one question: *if this step is wrong, can we tell?*

| Decision | Who | Why |
|---|---|---|
| What does this proposal say? Which sentences are vague? | LLM (or heuristics) | Reading comprehension. Output is validated against a schema, and unknowns go to `unresolved_questions` |
| What search queries fit this topic? | LLM | Low stakes; a bad query only returns fewer papers |
| What does this abstract claim? | LLM | Labelled "interpretation of abstract, unverified" in every artifact |
| Which experiment next? | LLM **proposes** | Judgment under uncertainty — exactly what LLMs add |
| Is that experiment allowed? | Code (`validate_proposal`) | Must be inside the declared search space, not a duplicate, within budget |
| Is the data good enough? | Code (`data/feasibility.py`) | A function of measured label counts and leakage findings. An LLM asked "is this fine?" tends to say yes |
| What is the accuracy? Is A better than B? | Code (`worker.py`, `analysis/stats.py`) | Numbers come from predictions scored against held-out labels; verdicts from a paired t-interval |
| Which phase is next? Are we done? May we continue? | Code (`workflow/machine.py`) | The LLM has no tool that touches workflow state |
| Is this statement a fact? | Code (`memory/store.py`) | "Verified" requires an evidence reference; otherwise it is stored as a hypothesis |

A practical example from the test suite (`test_llm_proposals_are_gated_and_fall_back`): the mocked LLM proposes
`{"model": "transformer-xxl", "gpus": 64}`. The gate rejects it ("parameters outside the declared search space"), logs a
recovery event, and the deterministic proposer supplies a valid configuration instead. The run never sees the invalid
proposal.

## How tool calling works

`llm/tool_loop.py` is the whole mechanism (about 50 lines):

1. We send the conversation plus JSON-Schema descriptions of the available tools.
2. The model replies with text (finished) **or** a list of tool calls: a name and JSON arguments.
3. *Our* code looks the name up in a fixed registry, checks required/unknown arguments, runs the function, and appends
   the result as a `tool` message. An unknown tool, bad arguments or an exception become an `ERROR: ...` result that the
   model can react to — they never crash the loop and never execute anything.
4. Repeat, at most `max_turns` times.

The model can only *name* a tool. The coding agent's registry is `list_files`, `read_file`, `search`, `write_file`,
`run_tests` — there is no shell tool, so there is nothing to talk it into. Providers differ only in wire format
(`llm/providers.py` translates the neutral `Message`/`ToolCall`/`ToolSpec` types; e.g. Anthropic needs all tool results
of a turn in one user message and its content blocks replayed verbatim).

Structured output (`MeteredLLM.structured`) is the simpler sibling: ask for JSON matching a Pydantic schema, validate,
and on failure send the validation error back and retry (twice). If it still fails, the phase fails — it does not guess.

## How research state is persisted

One SQLite file per project: `projects/<name>/memory/research.db` (`storage.py`).

| Table | Content | Mutability |
|---|---|---|
| `workflow` | current phase, status, pause flag, step counter | single row, updated only by `Workflow` |
| `phase_runs` | every phase attempt: outcome, message, validation problems | append-only (the checkpoint trail) |
| `approvals` | requests and decisions | a decided row cannot change (trigger); no deletes |
| `experiments` | immutable `ExperimentSpec` JSON | no UPDATE/DELETE (triggers) |
| `experiment_runs` | one row per attempt | frozen once finalized (trigger) |
| `memory` | statements with epistemic status and evidence | append-only (trigger) |
| `records` | current spec, plan, profile, analysis, papers, candidates | keyed JSON, replaced by phases |
| `llm_usage`, `events` | token accounting; tool calls/failures, recoveries, transitions, human interventions | append-only |

**Resume** works because every phase is idempotent against this store: `EXPERIMENT_EXECUTION` asks the registry which
experiments still lack a completed run, runs one, finalizes it, repeats. If the process dies, completed runs are already
finalized; an attempt left "running" is converted to an immutable `interrupted` record on the next start and re-run.
`test_resume_after_simulated_crash_does_not_repeat_finished_work` kills the loop after three runs and checks that those
three keep exactly one attempt and identical metrics.

Files (`proposal/`, `literature/`, `datasets/`, `methodology/`, `experiments/`, `reports/`) are human-readable
*renderings* of the database, regenerated by phases. MLflow (`artifacts/mlflow.db`, `artifacts/mlruns/`) holds run
metrics and artifacts.

## How context is selected and compressed

Nothing is "put in context" by default. Each LLM task builds its own prompt from specific, bounded pieces:

| Task | What it sees | Bound |
|---|---|---|
| `extract_spec` | proposal text + repository *summary* (tree, README excerpt, function signatures) | 40k / 8k chars |
| `analyze_paper` | one title + abstract | 6k chars |
| `research_gaps` | up to 25 papers × 500-char abstracts | 20k chars |
| `propose_experiment` | search space, per-config result table, selected memory | 3k chars of memory |
| `interpret` | the analysis facts (numbers and verdicts) | 10k chars |
| coding agent | whatever it requests via `read_file` (250 lines per call) and `search` (60 hits) | per call |

Memory compression (`MemoryStore.context`) is deliberately *not* LLM summarisation. It selects newest-first per category
inside a character budget and prints each item verbatim with its status tag (`[hypothesis] ...`). Rewriting memory with
an LLM is where "we suspected X" quietly becomes "X"; selection plus truncation cannot do that.

All external text (proposal, papers, repo files, tool output) is wrapped in `<untrusted_data>` tags with a standing
instruction that such content is data, not instructions.

## How reproducibility is enforced

Each `ExperimentSpec` records: git commit of the project repo, a content hash of `src/`, dataset version and
**fingerprint** (hash of features, labels and label provenance), the split definition, model/training config, seed,
evaluation protocol and resource limits. Then:

- the worker recomputes the dataset fingerprint and **fails the run** if it differs from the audited one;
- the split is rebuilt from the spec and its fingerprint stored with the result;
- seeds for `random`, NumPy (and torch, if loaded) are set by the worker, with `PYTHONHASHSEED=0`;
- protected files (evaluation code, adapter, raw data) are hash-pinned; a change stops execution until approved;
- the confirmatory stage re-trains the selected configurations, which doubles as a check — `costs` reports the share of
  (config, seed) pairs whose validation metric reproduced exactly (`reproducibility_rate`).

## How fabricated findings are prevented

Layered, so that no single prompt is load-bearing:

1. **No path from model text to a metric.** Metrics are computed in the worker from predictions and gold labels the
   adapter's training code never received, saved, tracked in MLflow, and re-read and cross-checked against the immutable
   run record before analysis. A mismatch fails the analysis phase.
2. **Test data is structurally unavailable** until the confirmatory stage; only then does the worker score `test`.
3. **Evaluation only on gold labels.** `data/splits.py` draws val/test from gold-labelled rows exclusively.
4. **Claims are gated by data feasibility.** If no trustworthy evaluation set exists or the split leaks, the plan and
   reports carry "performance claims are blocked" and the test split is never evaluated.
5. **Verdicts are computed.** "Supported" needs ≥ 3 paired seeds and a 95% interval excluding zero; a single-run
   improvement is reported as "inconclusive: single seed".
6. **Memory typing.** LLM interpretations are stored as hypotheses; verified items need evidence.
7. **Citations must exist.** Papers come only from retrievers; gap statements citing unknown paper keys have those
   keys stripped; with no retriever configured the review says so and lists nothing.
8. **Missing is reported as missing.** Reports list each artifact as present or "NOT PRODUCED" with the reason.

## How costs are controlled

See [COST_AND_SECURITY](COST_AND_SECURITY.md). In short: every LLM call goes through `MeteredLLM`, which checks the
token/dollar budget *before* sending and records provider-reported usage after; experiments are capped by count,
compute seconds and GPU hours; expensive runs need approval; the loop has five independent stopping rules plus a hard
step limit.

## How new projects are integrated

See [HOW_TO_ADD_NEW_PROJECT](HOW_TO_ADD_NEW_PROJECT.md). A project is a directory plus a `ProjectAdapter` subclass with
six methods. The platform contains no domain code: the same orchestrator runs the scikit-learn digits demo, the PyTorch
template and the NumPy test fixture.

## Extension points

| To add | Implement | Register in |
|---|---|---|
| LLM provider (local model, etc.) | `LLMProvider.complete` | `llm/providers.build_provider` |
| Literature source | `LiteratureSource.search` | `literature/sources.build_sources` |
| Dataset source | a class with `search() -> list[DatasetCandidate]` | `phases/data.DataDiscovery` |
| Remote GPU worker | `Executor.run` (ship the job directory, run `execution.worker`, fetch results) | `execution/executor.build_executor` |
| Selection strategy | a proposer function | `benchmarking/compare.run_benchmark` |
