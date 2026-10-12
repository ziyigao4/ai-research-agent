# Research Log

Chronological record generated from the project database (transitions, phase runs, approvals, loop decisions).

## Phase runs

- 2026-10-12T00:26:09+00:00 `PROPOSAL_INGESTION` attempt 1: **DONE** - Specification extracted (heuristic); 1 unresolved question(s).
- 2026-10-12T00:26:09+00:00 `LITERATURE_REVIEW` attempt 1: **DONE** - No literature retrieval source is configured; review records that explicitly (0 papers).
- 2026-10-12T00:26:11+00:00 `DATA_DISCOVERY` attempt 1: **DONE** - 2 candidate(s), 1 loaded and inspected.
- 2026-10-12T00:26:11+00:00 `DATA_FEASIBILITY_REVIEW` attempt 1: **DONE** - Data feasibility: FEASIBLE_WITH_MODIFICATIONS.
- 2026-10-12T00:26:11+00:00 `RESEARCH_DESIGN` attempt 1: **DONE** - Research plan 2c410a265b60 ready.
- 2026-10-12T00:26:14+00:00 `BASELINE_IMPLEMENTATION` attempt 1: **DONE** - Baseline ready (project tests passed); 6 baseline run(s) registered at commit 3ecd834f.
- 2026-10-12T00:26:33+00:00 `EXPERIMENT_EXECUTION` attempt 1: **DONE** - Ran 6 run(s) this pass; 6 experiment(s) completed in total.
- 2026-10-12T00:26:33+00:00 `EXPERIMENT_ANALYSIS` attempt 1: **DONE** - Best on validation: logreg_supervised (0.9314)
- 2026-10-12T00:26:33+00:00 `RESEARCH_ITERATION` attempt 1: **LOOP** - Next: cand-a72e3b {'model': 'logreg', 'C': 1.0, 'self_training': True, 'threshold': 0.9} (3 runs, ~15s est.) proposed by heuristic.
- 2026-10-12T00:26:43+00:00 `EXPERIMENT_EXECUTION` attempt 2: **DONE** - Ran 3 run(s) this pass; 9 experiment(s) completed in total.
- 2026-10-12T00:26:43+00:00 `EXPERIMENT_ANALYSIS` attempt 2: **DONE** - Best on validation: logreg_supervised (0.9314)
- 2026-10-12T00:26:43+00:00 `RESEARCH_ITERATION` attempt 2: **LOOP** - Next: cand-e04557 {'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9} (3 runs, ~15s est.) proposed by heuristic.
- 2026-10-12T00:26:51+00:00 `EXPERIMENT_EXECUTION` attempt 3: **DONE** - Ran 3 run(s) this pass; 12 experiment(s) completed in total.
- 2026-10-12T00:26:52+00:00 `EXPERIMENT_ANALYSIS` attempt 3: **DONE** - Best on validation: cand-e04557 (0.9338)
- 2026-10-12T00:26:52+00:00 `RESEARCH_ITERATION` attempt 3: **LOOP** - Exploration stopped (maximum experiments reached (12/12)). Scheduled 9 confirmatory test run(s).
- 2026-10-12T00:27:16+00:00 `EXPERIMENT_EXECUTION` attempt 4: **DONE** - Ran 9 run(s) this pass; 21 experiment(s) completed in total.
- 2026-10-12T00:27:16+00:00 `EXPERIMENT_ANALYSIS` attempt 4: **DONE** - Best on validation: cand-e04557 (0.9338)
- 2026-10-12T00:27:16+00:00 `RESEARCH_ITERATION` attempt 4: **DONE** - Confirmatory evaluation finished; closing the research loop.
- 2026-10-12T00:27:16+00:00 `FINAL_REPORT` attempt 1: **DONE** - Final report written to reports/final_report.md.

## Approvals

- `apr-5054075e` [research_plan] Approve research plan 2c410a265b60: 2 baseline(s) x 3 seeds, up to 12 runs, worst case ~105s compute (CPU) -> **approved** by demo-auto-approve at 2026-10-12T00:26:11+00:00 (auto-approved by explicit CLI flag)
- `apr-66cc4420` [data_modifications] Data is feasible only with modifications: 1234 of 1797 rows are unlabelled (68.7%); only 563 gold labels are available. -> **approved** by demo-auto-approve at 2026-10-12T00:26:11+00:00 (auto-approved by explicit CLI flag)

## Research-loop decisions

- CONTINUE with `cand-a72e3b` {'model': 'logreg', 'C': 1.0, 'self_training': True, 'threshold': 0.9} (proposed by heuristic; est. 15s). Hypothesis: Changing self_training from False to True changes validation accuracy. Rationale: One-factor change from the current best configuration (logreg_supervised). -> exp-0007, exp-0008, exp-0009
- CONTINUE with `cand-e04557` {'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9} (proposed by heuristic; est. 15s). Hypothesis: Changing C from 1.0 to 0.1 changes validation accuracy. Rationale: One-factor change from the current best configuration (logreg_supervised). -> exp-0010, exp-0011, exp-0012
- STOP exploring: maximum experiments reached (12/12)

## State transitions

- 2026-10-12T00:26:09+00:00 PROPOSAL_INGESTION/ACTIVE -> LITERATURE_REVIEW/ACTIVE - Specification extracted (heuristic); 1 unresolved question(s).
- 2026-10-12T00:26:09+00:00 LITERATURE_REVIEW/ACTIVE -> DATA_DISCOVERY/ACTIVE - No literature retrieval source is configured; review records that explicitly (0 papers).
- 2026-10-12T00:26:11+00:00 DATA_DISCOVERY/ACTIVE -> DATA_FEASIBILITY_REVIEW/ACTIVE - 2 candidate(s), 1 loaded and inspected.
- 2026-10-12T00:26:11+00:00 DATA_FEASIBILITY_REVIEW/ACTIVE -> RESEARCH_DESIGN/ACTIVE - Data feasibility: FEASIBLE_WITH_MODIFICATIONS.
- 2026-10-12T00:26:11+00:00 RESEARCH_DESIGN/ACTIVE -> BASELINE_IMPLEMENTATION/ACTIVE - Research plan 2c410a265b60 ready.
- 2026-10-12T00:26:14+00:00 BASELINE_IMPLEMENTATION/ACTIVE -> EXPERIMENT_EXECUTION/ACTIVE - Baseline ready (project tests passed); 6 baseline run(s) registered at commit 3ecd834f.
- 2026-10-12T00:26:33+00:00 EXPERIMENT_EXECUTION/ACTIVE -> EXPERIMENT_ANALYSIS/ACTIVE - Ran 6 run(s) this pass; 6 experiment(s) completed in total.
- 2026-10-12T00:26:33+00:00 EXPERIMENT_ANALYSIS/ACTIVE -> RESEARCH_ITERATION/ACTIVE - Best on validation: logreg_supervised (0.9314)
- 2026-10-12T00:26:33+00:00 RESEARCH_ITERATION/ACTIVE -> EXPERIMENT_EXECUTION/ACTIVE - Next: cand-a72e3b {'model': 'logreg', 'C': 1.0, 'self_training': True, 'threshold': 0.9} (3 runs, ~15s est.) proposed by heuristic.
- 2026-10-12T00:26:43+00:00 EXPERIMENT_EXECUTION/ACTIVE -> EXPERIMENT_ANALYSIS/ACTIVE - Ran 3 run(s) this pass; 9 experiment(s) completed in total.
- 2026-10-12T00:26:43+00:00 EXPERIMENT_ANALYSIS/ACTIVE -> RESEARCH_ITERATION/ACTIVE - Best on validation: logreg_supervised (0.9314)
- 2026-10-12T00:26:43+00:00 RESEARCH_ITERATION/ACTIVE -> EXPERIMENT_EXECUTION/ACTIVE - Next: cand-e04557 {'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9} (3 runs, ~15s est.) proposed by heuristic.
- 2026-10-12T00:26:51+00:00 EXPERIMENT_EXECUTION/ACTIVE -> EXPERIMENT_ANALYSIS/ACTIVE - Ran 3 run(s) this pass; 12 experiment(s) completed in total.
- 2026-10-12T00:26:52+00:00 EXPERIMENT_ANALYSIS/ACTIVE -> RESEARCH_ITERATION/ACTIVE - Best on validation: cand-e04557 (0.9338)
- 2026-10-12T00:26:52+00:00 RESEARCH_ITERATION/ACTIVE -> EXPERIMENT_EXECUTION/ACTIVE - Exploration stopped (maximum experiments reached (12/12)). Scheduled 9 confirmatory test run(s).
- 2026-10-12T00:27:16+00:00 EXPERIMENT_EXECUTION/ACTIVE -> EXPERIMENT_ANALYSIS/ACTIVE - Ran 9 run(s) this pass; 21 experiment(s) completed in total.
- 2026-10-12T00:27:16+00:00 EXPERIMENT_ANALYSIS/ACTIVE -> RESEARCH_ITERATION/ACTIVE - Best on validation: cand-e04557 (0.9338)
- 2026-10-12T00:27:16+00:00 RESEARCH_ITERATION/ACTIVE -> FINAL_REPORT/ACTIVE - Confirmatory evaluation finished; closing the research loop.
- 2026-10-12T00:27:16+00:00 FINAL_REPORT/ACTIVE -> FINAL_REPORT/COMPLETED - Final report written to reports/final_report.md.

## Tool failures and recovery

- none
