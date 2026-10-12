# Engineering Decisions

A running log. Each entry: the decision, why, what was considered instead, and what would make us revisit it.

## Environment and dependency versions

Developed and tested on macOS (arm64), Python 3.12.0. Versions resolved on 2026-10-11:

| Package | Version | Used for |
|---|---|---|
| pydantic | 2.14.1 | every schema and validation boundary |
| typer | 0.27.3 | CLI |
| PyYAML | 6.0.3 | project and experiment configuration |
| numpy | 2.5.4 | dataset profiling, splits, leakage checks |
| mlflow | 3.17.0 | experiment tracking (`MlflowClient`, SQLite backend) |
| pypdf | 6.20.0 | PDF text extraction |
| certifi | 2026.7.22 | CA bundle for HTTPS metadata requests |
| openai | 3.29.0 | optional provider (`chat.completions.create`, `max_completion_tokens`, `response_format`, `tools`) |
| anthropic | 1.13.0 | optional provider (`messages.create` / `beta.messages.create`) |
| scikit-learn | 1.9.1 | demo project only |
| torch | 2.14.1 | PyTorch adapter template only |
| optuna | 5.0.0 | optional benchmark comparator |
| pytest / ruff | 9.1.1 / 0.17.0 | tests, lint, format |

The call surfaces above were checked against the installed packages (signature inspection; MLflow by a real
round-trip). `pyproject.toml` pins lower bounds only; record a lock file when you need bit-for-bit environment
reproducibility.

## Milestone log

| Milestone | Scope | Result |
|---|---|---|
| M1 | Workspace, config, SQLite store, state machine, approvals, CLI | 9 tests |
| M2 | Proposal ingestion (md/txt/pdf/repo), `ResearchSpecification`, heuristic + mocked-LLM extraction | 10 tests |
| M3 | Literature retrieval, dedup, cache; dataset profiling, splits, leakage, feasibility, label strategies | 23 tests |
| M4 | Research plan, plan-hash approval, protected-file pinning | covered in M3/M5/M6/M7 tests |
| M5 | Executors, worker, immutable experiment records, MLflow | 11 tests (real subprocesses) |
| M6 | Bounded loop, proposal gate, statistics, memory, coding agent; LLM layer | 16 + 12 tests |
| M7 | End-to-end acceptance, resume/pause, partial reports, benchmark, cost metrics, torch template | 7 + 1 tests |

Full suite: 89 passed, 6 opt-in live tests skipped (see "What was not verified").

## Decisions

### D1. One orchestrator with phase handlers, not multiple conversational agents
**Why.** The lifecycle is a known sequence with known gates. A single loop in plain Python is debuggable, testable
and cannot deadlock or drift. LLM calls are leaf operations inside phases.
**Alternatives.** Multi-agent "researcher/critic/coder" conversations: more tokens, non-deterministic control flow,
and no added capability for a fixed pipeline. **Revisit** if a phase needs open-ended exploration with many tools —
the coding agent is already that, and is the only place a tool loop is used.

### D2. Custom ~50-line tool loop instead of the OpenAI Agents SDK or LangGraph
**Why.** We need exactly: send tools, execute calls from a fixed registry, bound the turns, log everything, stay
provider-neutral. Owning that loop is what makes "the model cannot bypass guards" checkable. LangGraph's value is
persistent graph checkpointing; our state machine already persists every step in SQLite with stricter guarantees
(validated transitions, immutable records), so it would be a second source of truth.
**Revisit** if workflows become dynamic graphs or need parallel branches.

### D3. A `Reasoner` interface with an LLM and a heuristic implementation
**Why.** (a) The whole pipeline is runnable and testable with no API key. (b) It forces every judgment call through
one narrow, typed interface that callers must re-validate. (c) When no LLM is configured the system has something
honest to do: follow rules, and say "not produced" where judgment is required.
**Cost.** Heuristic proposal extraction depends on section headings; free-form proposals need the LLM.

### D4. Feasibility and verdicts are deterministic
**Why.** These are the decisions where a wrong "yes" is most damaging and most tempting. They are functions of
measured quantities, so they are code. The LLM may add commentary; it cannot change the decision.

### D5. SQLite per project, immutability by trigger
**Why.** Zero-ops, transactional, inspectable with any SQLite tool, and one file per project gives hard isolation.
Triggers enforce "experiment specs never change", "finalized runs never change", "decided approvals never change",
"memory is append-only" below the application layer, so a bug or a creative code path cannot violate them.
**Alternatives.** One shared database with a project column (isolation by convention); Postgres (operational cost).
**Revisit** for multi-user or concurrent multi-process writes.

### D6. No vector store
**Why.** Memory per project is hundreds of short items; category + recency selection inside a character budget is
enough, deterministic, and cannot reword items. **Revisit** when a project's memory no longer fits the budget and
relevant old items are being dropped — add retrieval *for selection only*, keeping verbatim rendering.

### D7. The platform owns splitting and scoring; adapters own training
**Why.** If training code never receives validation/test labels and metrics are computed by the harness from
predictions, a large class of accidental and deliberate cheating is impossible by construction.
**Cost.** Adapters must fit a `train → predict → compute_metrics` shape with in-memory arrays. Tasks that do not
(e.g. generation with human evaluation, datasets too large for memory) need an extended adapter contract.
**Known limit.** `X` is a NumPy array; for large corpora pass ids/paths or embeddings as `X` and load lazily.

### D8. Evaluation rows come only from gold labels
**Why.** Makes "never treat weak/pseudo/synthetic labels as ground truth" structural rather than advisory.

### D9. Experiment = one (configuration, seed); budgets count runs
**Why.** Each run is an immutable, individually reproducible record; statistics are computed across runs of a
configuration. `--max-experiments` therefore counts runs of the exploratory/model-selection stages. The confirmatory
stage is planned separately (up to three configurations × seeds) and is subject to compute limits but not to
`max_experiments`. **Revisit** if this surprises in practice — the alternative is counting configurations.

### D10. Paired t-interval over seeds; "supported" needs ≥ 3 seeds
**Why.** Simple, standard, and conservative with few seeds (t(2) = 4.30). No SciPy dependency (critical values are
tabulated). **Limits, printed in reports.** It captures seed variance on one fixed split, not data-sampling variance;
with deterministic training the interval collapses to a point. No multiple-comparison correction is applied to
validation comparisons, which is one reason validation results are labelled "not a claim" and only the single
confirmatory comparison set supports conclusions. **Next.** Bootstrap over test examples; multiple splits.

### D11. Local subprocess executor by default; Docker implemented but not default
**Why.** Docker was not installed on the development machine, and a default that cannot run is worse than an honest
weaker default. The local executor delivers the properties that matter most day to day (credential scrubbing,
timeouts, cancellation, resource accounting) and is tested with real processes. The Docker executor shares the same
contract and supervision code.
**Risk accepted.** `local` is not a security boundary (documented prominently).

### D12. Each project is its own git repository; `projects/` is ignored by the platform repo
**Why.** Research data and results must not leak into the platform's history, and experiment specs need a commit
hash of *project* code. The agent commits to `agent/work`; coding tasks get a worktree and their own branch; `main`
is never written by the system.

### D13. Network access and LLM use are opt-in per project
**Why.** Sending proposal-derived text to an external service is a disclosure decision. Default config contacts
nothing. HTTPS only, certificates verified against certifi's bundle.

### D14. No built-in price table
**Why.** Prices change and a stale table produces confident wrong cost numbers. Token counts are always exact;
dollars appear only when you supply prices.

### D15. Near-duplicate detection uses standardised Euclidean distance
**History.** The first version used cosine similarity ≥ 0.995 on raw features. On low-dimensional data with a
shared class offset it flagged unrelated rows as duplicates (caught by `test_feasibility_decisions` on a clean
fixture). Replaced with: z-score features over the whole dataset, flag pairs closer than 5% of the expected distance
between independent rows (√(2d)). Exhaustive up to 20,000 rows; skipped (and reported as skipped) above that.

### D16. Heuristic proposer explores factors in the adapter's declared order
**History.** The first version iterated parameters alphabetically; in the digits demo it spent the budget tuning `C`
and never tested self-training — the actual research question. Now the search-space order is the adapter author's
priority order and least-explored factors go first.

### D17. Reports state what was not tested
**Why.** The system cannot map free-text hypotheses to experiments reliably. Rather than guess, the report lists
tested comparisons and says hypotheses are "not adjudicated automatically; a hypothesis whose configurations do not
appear above remains untested".

### D18. Ruff: 120-column format, E501 not enforced
**Why.** Report-rendering code is mostly long f-strings that the formatter cannot wrap; enforcing a hard limit there
would hurt readability more than help.

## What was not verified

| Item | State |
|---|---|
| OpenAI provider, Anthropic provider | Mapping tested against fake clients. **No live API call made** (no key used, by instruction) |
| Docker executor | Command construction tested. **No container run** |
| Semantic Scholar | Parser tested on a fixture in the documented response shape; live call returned 429 |
| GPU execution, remote workers | Interface exists (`Executor`, `ResourceLimits.gpu`, GPU budget gate); not implemented/tested |
| Memory rlimit on macOS | Not enforceable by the OS interface used |
| Kaggle, Papers with Code | Not implemented |
| LLM-driven selection benchmark | Benchmark supports it; only the heuristic agent was benchmarked (no live LLM) |
| Platforms | macOS only. Linux should work (rlimit handling branches on platform); Windows is unsupported (`resource`, `os.wait4`) |

## Backlog (ordered by expected value)

1. Run the live LLM smoke test and one full LLM-mode demo; tune prompts from what actually comes back.
2. Verify the Docker executor on a machine with Docker; make it the default for coding-agent output.
3. Bootstrap confidence intervals over test examples; optional repeated splits.
4. Lazy / out-of-core dataset interface for corpora that do not fit in memory.
5. Remote GPU executor (SSH or a job queue) behind the existing `Executor` interface.
6. Semantic Scholar API key support; full-text PDF analysis for user-provided papers.
7. Map hypotheses to experiments explicitly in the plan (each planned configuration names the hypothesis it tests).
