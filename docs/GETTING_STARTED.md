# Getting Started

## Install

Python 3.11+ and git are required. Docker is optional (see [COST_AND_SECURITY](COST_AND_SECURITY.md)).

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/pytest
```

Optional extras: `.[openai]`, `.[anthropic]`, `.[torch]`, `.[optuna]`.

Projects are created under `./projects/` of the directory you run from. To keep research workspaces elsewhere:

```bash
export RESEARCH_AGENT_HOME=~/research
```

`projects/` is git-ignored by the platform repo on purpose: each project is its own git repository, and your proposals,
data and results never ride along when you push the platform.

## The demo, one gate at a time

```bash
research-agent init digits --template digits_demo
```

```bash
research-agent ingest digits examples/digits_demo/proposal.md
```

Look at `projects/digits/proposal/research_spec.yaml`. Note `unresolved_questions` and `ambiguities`: the sentence
"We expect the effect ... may be small" from the proposal landed in `ambiguities`, not in the hypotheses.

```bash
research-agent data-audit digits
```

This stops with `WAITING_FOR_APPROVAL`. Read `projects/digits/datasets/data_feasibility.md`: 1234 of 1797 rows are
unlabelled, the decision is `FEASIBLE_WITH_MODIFICATIONS`, and five strategy families are analysed. Approve the terms:

```bash
research-agent approvals digits
```

```bash
research-agent approve digits apr-XXXXXXXX --note "partial labels accepted"
```

```bash
research-agent plan digits
```

Stops again: the research plan (`methodology/research_plan.md`) needs approval. The approval is bound to the plan's
hash; if the plan changes, it must be approved again.

```bash
research-agent approve digits apr-YYYYYYYY
```

```bash
research-agent run digits --max-experiments 12
```

```bash
research-agent status digits
```

```bash
research-agent costs digits
```

Open `reports/final_report.md`, `reports/results_summary.md`, `experiments/experiment_history.csv`. To browse runs in
the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///projects/digits/artifacts/mlflow.db
```

Things to try: `research-agent pause digits` from a second terminal during `run`, then `resume`; kill `run` with Ctrl-C
and `resume`; edit `src/evaluation.py` mid-project and watch execution stop for approval.

## What you get without an LLM

`llm.provider: none` (the default) is **heuristic mode**. It is fully functional and makes no API calls:

| Step | Heuristic mode | With an LLM |
|---|---|---|
| Proposal extraction | Section headings → fields; hedged sentences → ambiguities | Reads free-form prose; may add labelled provisional assumptions |
| Literature queries | Keywords from the question/title | Tailored queries |
| Paper interpretation, research gaps | **Not produced** (says so) | From abstracts, labelled as interpretation / hypotheses |
| Plan narrative | Template | Project-specific hypotheses, ablations, risks |
| Next experiment | One-factor-at-a-time from the best configuration | Proposed by the model, then gated |
| Result interpretation | **Not produced** (says so) | Explanations stored as hypotheses |
| Coding agent | Unavailable | Available |

## Enabling an LLM

Keys are read from the environment by the vendor SDK. They are never written to config, the database or logs.

```bash
export OPENAI_API_KEY=...   # set in your shell, not in a file under version control
```

`projects/<name>/project.yaml`:

```yaml
llm:
  provider: openai          # or: anthropic
  model: <model id>         # required for openai; anthropic defaults to claude-opus-5-5
  max_output_tokens: 4096
  price_per_mtok_input: 0   # set from your provider's current price list to get dollar accounting
  price_per_mtok_output: 0
budget:
  max_llm_tokens: 500000
  max_llm_cost_usd: 5.0
```

Prices are not built in because they change; if you leave them unset, `costs` reports tokens and shows cost as `n/a`,
and only the token budget is enforced.

### Real API smoke test (costs a few cents; never run by CI)

The LLM providers were tested against fake SDK clients only. Before relying on one, verify it once:

```bash
RESEARCH_AGENT_LIVE=1 RESEARCH_AGENT_OPENAI_MODEL=<model id> pytest tests/test_live_smoke.py -k openai
```

```bash
RESEARCH_AGENT_LIVE=1 pytest tests/test_live_smoke.py -k anthropic
```

Then a full low-budget pass on the demo: set `llm.provider`, `budget.max_llm_tokens: 60000`, and run
`research-agent demo --name llm_smoke --max-experiments 9`; check `research-agent costs llm_smoke`.

Free metadata APIs (no key):

```bash
RESEARCH_AGENT_LIVE=1 pytest tests/test_live_smoke.py -k "arxiv or crossref or huggingface"
```

## Enabling literature and dataset search

Each external source is an explicit opt-in, because search queries derived from your proposal leave your machine:

```yaml
network:
  allowed_sources: [arxiv, crossref, semantic_scholar, huggingface]
  local_paper_dirs: [literature/papers]     # your own PDFs / notes; no network involved
  max_results_per_query: 8
  request_interval_s: 3.0
```

```bash
research-agent literature my_project
```

Responses are cached in `literature/cache/`; re-running does not re-query. Unauthenticated Semantic Scholar is often
rate limited (HTTP 429); the failure is logged in the review and the other sources still complete.

## When something stops

| Status | Meaning | What to do |
|---|---|---|
| `WAITING_FOR_APPROVAL` | A gate needs you | `approvals`, then `approve`/`reject`, then `resume` |
| `BLOCKED` | A precondition is not met (no adapter, data not feasible, rejected plan) | Read the message, fix the cause, `resume` |
| `FAILED` | A phase failed twice or runs kept failing | See `status`, `reports/research_log.md` (after `report`), run logs under `experiments/runs/` |
| `PAUSED` | You asked | `resume` |
| `BUDGET_EXHAUSTED` | A token, dollar, compute or step limit was hit | Raise it in `project.yaml` and `resume`, or `report` for a partial report |
| `COMPLETED` | Report written | — |
