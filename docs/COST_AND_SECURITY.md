# Cost and Security

## Cost controls

All limits live in `project.yaml` under `budget:` and are enforced by code reading the project database.

| Limit | Default | Enforced where | What happens |
|---|---|---|---|
| `max_llm_tokens` | 500,000 | `MeteredLLM.complete`, **before** each request | `BUDGET_EXHAUSTED`; the request is never sent |
| `max_llm_cost_usd` | 5.00 | same (needs prices configured) | same |
| `max_experiments` | 12 | `RESEARCH_ITERATION` | exploration stops; confirmatory stage runs |
| `max_compute_seconds` | 3600 | before each run | `BUDGET_EXHAUSTED` with runs left unexecuted |
| `max_gpu_hours` | 0 | before each run; 0 = GPU runs not authorised | `BLOCKED` / `BUDGET_EXHAUSTED` |
| `max_consecutive_failures` | 3 | after each run | `FAILED` ("repeated execution failure") |
| `patience`, `min_delta` | 3, 0.002 | `RESEARCH_ITERATION` | stop: "no meaningful progress" |
| `max_workflow_steps` | 200 | orchestrator loop | hard stop against any runaway loop |
| `execution.timeout_s` | 600 | executor | process group killed, run recorded as `timeout` |

Token counts come from the provider's usage fields, not from estimates. Dollar cost is computed only if you set
`llm.price_per_mtok_input/output`; otherwise it is shown as `n/a` rather than guessed.

```bash
research-agent costs my_project
```

shows usage by task and the system metrics: task completion rate, tool-call success rate, failed-experiment recovery
rate, phases completed, human interventions, LLM tokens/cost, compute seconds, GPU hours, cost per successful
experiment, reproducibility rate.

Where tokens go, in LLM mode: one `extract_spec` call; one query call; one call per analysed paper (≤ 15); one gaps
call; one plan call; then **two calls per loop iteration** (`interpret`, `propose_experiment`). The loop is where cost
scales, and it is bounded by `max_experiments`.

Cheap habits: iterate on `data-audit` and `plan` before running anything; keep heuristic mode for mechanical projects;
literature responses are cached on disk and paper analyses in the database, so re-runs are free.

## Human approval

`approvals.py` — a durable, append-only log. A decided approval cannot be changed or deleted (database triggers).

| Action | Gate |
|---|---|
| Proceeding on data that needs modifications (missing labels, leakage warnings) | approval `data_modifications` |
| Adopting provisional assumptions that change scope/data/metrics/cost | approval `assumptions` |
| Starting experiments | approval `research_plan`, bound to the plan hash (a changed plan needs a new approval) |
| A run estimated above `approvals.experiment_seconds_threshold`, or any GPU run | approval `expensive_experiment`; GPU additionally needs `max_gpu_hours > 0` |
| Changing protected evaluation code, the adapter, or raw data after they were pinned | approval `protected_change` |
| Contacting an external service (arXiv, Crossref, Semantic Scholar, Hugging Face) | explicit opt-in per source in `network.allowed_sources` |
| Using an LLM provider (sends proposal text and results to that vendor) | explicit `llm.provider` setting |
| Modifying `main` | never done by the system; agent commits go to `agent/work` or `agent/task-*` |

Not automated at all, so there is nothing to approve: installing dependencies, downloading datasets, uploading data,
publishing results. The system has no code path that does these. If you add one, add the gate with it
(`ctx.require_approval(kind, key, phase, summary)`).

`--auto-approve` exists only on the `demo` command and is recorded in the log as `decided_by: demo-auto-approve`.

## Sandboxing generated and research code

| Executor | Isolation | Use for |
|---|---|---|
| `local` (default) | Separate process and process group; **scrubbed environment** (only `PATH`, locale, temp dir; `HOME` points at the run directory); core dumps disabled, optional CPU-time rlimit (address-space limit on Linux only); wall-clock timeout; cancellation | Code you wrote or reviewed |
| `docker` | Container with `--network none`, read-only root and project mount, the run directory as the only writable mount, `--cap-drop ALL`, `no-new-privileges`, memory/CPU/pid limits | Agent-generated or untrusted code |
| `inprocess` | None | Tests and benchmarks of trusted adapters |

Be clear-eyed about `local`: it stops credentials leaking through the environment
(`test_real_subprocess_run_produces_authentic_metrics_and_artifacts` sets fake `OPENAI_API_KEY` and
`AWS_SECRET_ACCESS_KEY` and asserts the experiment process cannot see them), and it bounds time. It is **not** a
security boundary: the process runs as you, can read your files (including `~/.ssh`, `~/.aws`) and use the network. For
code written by the coding agent, switch to Docker:

```bash
docker build -t research-agent-worker -f docker/Dockerfile .
```

```yaml
execution:
  executor: docker
  docker_image: research-agent-worker
```

The Docker executor's command line is unit-tested; a live container run has not been tested (Docker was not available
on the development machine). Verify it once on yours before depending on it.

The coding agent has no shell tool. It can only run the project's test suite, in a scrubbed environment, as a local
subprocess — so tests it writes do execute on your machine with your file permissions. Review
`artifacts/coding/<task>/diff.patch` before merging its branch, and before running its code outside Docker.

## Untrusted input

Paper text, web metadata, repository contents and tool output are treated as data:

- wrapped in `<untrusted_data source="...">` with a standing system instruction not to follow instructions inside;
- never able to trigger an action by themselves: the model's only levers are structured outputs (schema-validated and
  gated) and, in the coding agent, five file/test tools with a path policy;
- a successful prompt injection could at worst produce a bad *proposal* or misleading *interpretation text*. Proposals
  are validated against the adapter's search space; interpretations are stored as hypotheses. It cannot alter metrics,
  approvals, budgets or workflow state.

Proposal text is sent to the configured LLM vendor; search queries derived from it go to enabled literature sources.
Datasets and model outputs are never uploaded by the platform.

## Secrets

- API keys are read from environment variables by the vendor SDKs. There is no config field for a key, and none is
  written to the database, logs, prompts or MLflow.
- Experiment and test subprocesses do not inherit them.
- `projects/` and `.env` are git-ignored in the platform repo; each project ignores `artifacts/`, `datasets/raw/`,
  run directories and the database.
- Do not paste credentials into proposals or `project.yaml`.

## Known gaps

| Gap | Impact | Mitigation |
|---|---|---|
| `local` executor is not a sandbox | hostile code could read files or use the network | use `docker` for unreviewed code |
| Memory limit not enforced on macOS local runs | a runaway process can exhaust RAM | timeout; Docker `--memory` |
| GPU hours are wall-clock of runs flagged as GPU, not measured utilisation | approximate accounting | adapter's `estimate_resources` + provider billing |
| Semantic Scholar API key not supported | frequent 429s | rely on arXiv/Crossref, or add a header in `SemanticScholarSource` |
| No per-file size cap on MLflow artifacts | large checkpoints fill disk | write only what you need into `workdir` |
| XML from arXiv parsed with the standard library | relies on Python's built-in expat protections | only the official endpoint is contacted, over verified TLS |
