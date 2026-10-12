# research-agent

A personal **AI research operating system**: give it a proposal, an adapter for your data and code, and a budget, and it
walks the project through a guarded research lifecycle — literature, data feasibility, experimental design, sandboxed
experiments, statistical analysis, bounded iteration and a reproducible report.

It is built around one rule: **the system never reports something it did not measure or retrieve.** An LLM may propose
and interpret; deterministic code decides state transitions, computes every metric, enforces budgets and approvals, and
labels every statement as verified, hypothesis, or unverified.

```
research-agent init my_project --template digits_demo
research-agent ingest my_project proposal.md
research-agent plan my_project            # literature -> data audit -> research design (stops for approval)
research-agent approve my_project apr-xxxxxxxx
research-agent run my_project --max-experiments 12
research-agent report my_project
```

## Try it in two minutes (no API key, no network, CPU only)

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/research-agent demo --auto-approve
```

The demo takes scikit-learn's bundled digits dataset, withholds 70% of the labels, and asks whether self-training helps.
It detects the missing labels, analyses legitimate strategies, plans, runs ~24 real training runs in sandboxed
subprocesses, tracks them in MLflow, compares configurations with paired confidence intervals, evaluates the test split
once, and writes `projects/digits_demo/reports/final_report.md`. Drop `--auto-approve` to go through the approval gates
yourself.

## What is in the box

| Area | What it does | Where |
|---|---|---|
| Orchestrator + state machine | 10 phases, 7 statuses, guarded transitions, checkpoint/resume | `orchestrator.py`, `workflow/` |
| Proposal ingestion | Markdown / text / PDF / git repo → `ResearchSpecification` with `unresolved_questions` | `ingestion/`, `phases/proposal.py` |
| Literature | arXiv, Semantic Scholar, Crossref, local PDFs; dedup; cached; provenance | `literature/` |
| Dataset feasibility | Profiling, 8 leakage checks, gold-only evaluation splits, missing-label strategy analysis, 4-way decision | `data/` |
| Methodology | Plan with baselines, stages (exploratory / model selection / confirmatory), statistics, risks | `phases/design.py` |
| Coding agent | Tool-calling loop in an isolated git worktree with path allowlist and protected files | `coding/`, `llm/tool_loop.py` |
| Execution | `ExperimentRunner`, immutable records, local sandbox + Docker executor, timeouts, retries, MLflow | `execution/` |
| Research loop | Bounded iteration with deterministic stopping rules and a proposal gate | `phases/experiments.py` |
| Memory | SQLite, project-isolated, append-only, epistemic status enforced | `memory/` |
| Safety | Approval log, budgets, scrubbed environments, untrusted-input wrapping | `approvals.py`, `budget.py` |
| Benchmarking | Agent vs random vs fixed order vs Optuna under equal budgets; system metrics | `benchmarking/`, `reporting/` |

## Commands

| Command | Purpose |
|---|---|
| `init NAME [--template T]` | Create an isolated workspace (own directories, database, git repo) |
| `ingest NAME FILE_OR_REPO` | Ingest a proposal and extract the research specification |
| `literature NAME` | Run or refresh the literature review |
| `data-audit NAME` | Discover/inspect datasets, run leakage checks, decide feasibility |
| `plan NAME` | Advance to the research plan (stops at approval gates) |
| `approvals NAME [--all]`, `approve NAME ID`, `reject NAME ID` | The human approval gate and its durable log |
| `run NAME [--max-experiments N] [--until PHASE]` | Run the workflow from its current state |
| `pause NAME`, `resume NAME` | Stop at the next safe point / continue from the last checkpoint |
| `status NAME`, `experiments NAME`, `memory NAME`, `costs NAME` | Inspect state, runs, memory, cost and system metrics |
| `report NAME` | Write the report (an explicit partial report if the workflow has not finished) |
| `benchmark NAME` | Compare experiment-selection strategies under equal budgets |
| `code NAME "task"` | Coding agent on an isolated branch (needs an LLM provider) |
| `demo [--auto-approve]` | End-to-end demonstration |

`--root DIR` (or `RESEARCH_AGENT_HOME`) chooses where `projects/` lives; default is the current directory.

## Tested vs. untested

Run `pytest` (89 tests, ~2 min, no network, no API key; 6 opt-in live smoke tests are skipped by default).

| Capability | Status |
|---|---|
| Workflow, state, approvals, budgets, memory, resume/pause | Tested |
| Proposal ingestion: Markdown, text, PDF, repo summary | Tested |
| Heuristic (no-LLM) mode end to end | Tested |
| LLM paths (structured output, retries, proposal gating, tool loop, coding agent) | Tested with a scripted mock LLM |
| OpenAI / Anthropic providers | Request/response mapping tested against fake SDK clients. **No live call has been made** |
| arXiv, Crossref, Hugging Face metadata retrieval | Parsers unit-tested; one live smoke call each succeeded on 2026-10-11 |
| Semantic Scholar | Parser unit-tested; live call returned HTTP 429 (unauthenticated rate limit). **Not verified live** |
| Local sandboxed execution, timeouts, cancellation, env scrubbing, MLflow | Tested with real subprocesses (macOS) |
| Docker executor | Command construction tested. **No container was run** (Docker was not installed on the dev machine) |
| PyTorch adapter template | Tested on CPU. **GPU and remote workers are not implemented/tested** |
| Kaggle, Papers with Code connectors; vector retrieval; LangGraph | Not implemented (see `docs/ENGINEERING_DECISIONS.md`) |

Live smoke-test procedure: `docs/GETTING_STARTED.md`.

## Documentation

- [GETTING_STARTED](docs/GETTING_STARTED.md) — install, the demo step by step, enabling an LLM and literature sources
- [ARCHITECTURE](docs/ARCHITECTURE.md) — modules, data flow, why LLM vs. deterministic code
- [AGENT_WORKFLOW](docs/AGENT_WORKFLOW.md) — every phase: inputs, outputs, validation, failure states, approvals
- [DATA_FEASIBILITY_GUIDE](docs/DATA_FEASIBILITY_GUIDE.md) — labels, leakage, splits, the feasibility decision
- [HOW_TO_ADD_NEW_PROJECT](docs/HOW_TO_ADD_NEW_PROJECT.md) — writing a project adapter
- [COST_AND_SECURITY](docs/COST_AND_SECURITY.md) — budgets, approvals, sandboxing, threat model
- [ENGINEERING_DECISIONS](docs/ENGINEERING_DECISIONS.md) — decision log with alternatives and dependency versions
