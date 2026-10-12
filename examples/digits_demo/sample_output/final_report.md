# Research Report: Does self-training help when most labels are missing? A small study on handwritten digits

Project `digits_demo` - workflow state `FINAL_REPORT` / `COMPLETED` - reasoning mode: heuristic

## 1. Research question

When only about 30% of training examples have labels, does confidence-thresholded self-training (pseudo-labeling the unlabeled examples) improve classification accuracy over training on the labeled subset alone?

**Hypotheses as proposed (status: untested unless stated below):**
- H1: A logistic-regression classifier trained on the labeled subset clearly outperforms a majority-class baseline.
- H2: Adding self-training on the unlabeled examples improves held-out accuracy over supervised-only training.
- H3: Very low confidence thresholds admit noisy pseudo-labels and reduce the benefit.

**Unresolved questions:**
- Is a 30% labeled fraction small enough for self-training to matter on a dataset this easy?

## 2. Literature

0 paper(s) retrieved. No retrieval source was configured, so this report cites no literature and makes no novelty claim.

## 3. Data

Decision: **FEASIBLE_WITH_MODIFICATIONS** on dataset `sklearn-digits-30pct-labels` (fingerprint `22995fb9cee78c27`). Performance claims: permitted on the gold test split.

- 1234 of 1797 rows are unlabelled (68.7%); only 563 gold labels are available.
- A gold evaluation set can be built (141 validation / 141 test rows), so performance claims on it are permitted.

Leakage findings: none at warning level or above.

## 4. Method

Run the simple baseline(s) first, then explore the declared search space one change at a time starting from the best configuration so far. Select on validation data only; evaluate the selected configuration and the baseline once on the held-out test split.

- Baselines: majority_class, logreg_supervised
- Seeds: [0, 1, 2]; split: {'strategy': 'random', 'val_frac': 0.25, 'test_frac': 0.25, 'seed': 12345, 'geo_cell_deg': 1.0}
- Every configuration runs on seeds [0, 1, 2]. Configurations are compared by paired per-seed differences with a 95% t-interval. A difference is called 'supported' only with >= 3 paired seeds and an interval excluding 0; otherwise 'inconclusive'. Intervals capture seed variance on a fixed split, not data-sampling variance.
- Plan hash `2c410a265b60` (approved: yes)

## 5. Results

### Validation (used for selection - not a claim)

| Configuration | Purpose | Params | Seeds done | validation mean ± std | Experiments |
|---|---|---|---|---|---|
| `majority_class` | baseline | `{'model': 'majority', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.0922 ± 0.0000 | exp-0001, exp-0002, exp-0003 |
| `logreg_supervised` | baseline | `{'model': 'logreg', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.9314 ± 0.0108 | exp-0004, exp-0005, exp-0006 |
| `cand-a72e3b` | candidate | `{'model': 'logreg', 'C': 1.0, 'self_training': True, 'threshold': 0.9}` | 3/3 | 0.9291 ± 0.0123 | exp-0007, exp-0008, exp-0009 |
| `cand-e04557` **(selected)** | candidate | `{'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.9338 ± 0.0108 | exp-0010, exp-0011, exp-0012 |

### Held-out test (confirmatory)

| Configuration | Purpose | Params | Seeds done | test mean ± std | Experiments |
|---|---|---|---|---|---|
| `cand-e04557` | confirmatory | `{'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.8889 ± 0.0108 | exp-0013, exp-0014, exp-0015 |
| `majority_class` | confirmatory | `{'model': 'majority', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.0922 ± 0.0000 | exp-0016, exp-0017, exp-0018 |
| `logreg_supervised` | confirmatory | `{'model': 'logreg', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.8960 ± 0.0041 | exp-0019, exp-0020, exp-0021 |

| A | B (reference) | Paired seeds | Mean diff (A−B) | 95% CI | Verdict |
|---|---|---|---|---|---|
| `cand-e04557` | `majority_class` | 3 | 0.79669 | [0.769776, 0.823604] | supported: A is better than B across seeds (95% interval excludes 0) |
| `logreg_supervised` | `majority_class` | 3 | 0.803783 | [0.79361, 0.813955] | supported: A is better than B across seeds (95% interval excludes 0) |
| `cand-e04557` | `logreg_supervised` | 3 | -0.007092 | [-0.03761, 0.023426] | inconclusive: 95% interval of the paired difference includes 0 |

## 6. Conclusions

- **Supported on the test split:** `cand-e04557` is better than `majority_class` on accuracy (mean paired difference 0.79669, 95% CI [0.769776, 0.823604], 3 seeds).
- **Supported on the test split:** `logreg_supervised` is better than `majority_class` on accuracy (mean paired difference 0.803783, 95% CI [0.79361, 0.813955], 3 seeds).
- **Not established:** `cand-e04557` vs `logreg_supervised` on the test split - inconclusive: 95% interval of the paired difference includes 0 (mean paired difference -0.007092).
- Scope: one dataset, one fixed split, seed variance only. These statements do not establish generality or causes.
- The proposal's hypotheses (section 1) are not adjudicated automatically. Only the comparisons listed here were tested; a hypothesis whose configurations do not appear above remains untested.

**Why exploration stopped:** maximum experiments reached (12/12)

## 7. Hypotheses and open items from memory

- (hypothesis, unverified) H1: A logistic-regression classifier trained on the labeled subset clearly outperforms a majority-class baseline.
- (hypothesis, unverified) H2: Adding self-training on the unlabeled examples improves held-out accuracy over supervised-only training.
- (hypothesis, unverified) H3: Very low confidence thresholds admit noisy pseudo-labels and reduce the benefit.
- (hypothesis, unverified) [cand-a72e3b] Changing self_training from False to True changes validation accuracy. (rationale: One-factor change from the current best configuration (logreg_supervised).)
- (hypothesis, unverified) [cand-e04557] Changing C from 1.0 to 0.1 changes validation accuracy. (rationale: One-factor change from the current best configuration (logreg_supervised).)

## 8. Reproducibility and cost

- experiments_registered: 21
- experiments_completed: 21
- task_completion_rate: 1.0
- tool_calls: 22
- tool_call_success_rate: 1.0
- failed_experiment_recovery_rate: n/a
- workflow_phases_completed: 10/10
- workflow_status: COMPLETED
- human_interventions: 2
- recovery_attempts: 0
- llm_calls: 0
- llm_tokens: 0
- llm_cost_usd: 0.0
- compute_seconds: 56.29
- gpu_hours: 0.0
- cost_usd_per_successful_experiment: 0.0
- compute_seconds_per_successful_experiment: 2.68
- reproducibility_rate: 1.0
- reproducibility_pairs: 9
- Each experiment record stores git commit, code fingerprint, dataset fingerprint, split, seed and config: see `experiments/experiment_history.csv`.

## 9. Artifacts

- `proposal/research_spec.yaml`: present
- `literature/literature_review.md`: present
- `literature/literature_matrix.csv`: present
- `datasets/dataset_candidates.json`: present
- `datasets/data_feasibility.md`: present
- `methodology/research_plan.md`: present
- `methodology/experiment_plan.yaml`: present
- `experiments/experiment_history.csv`: present
- `reports/research_log.md`: present
- `reports/results_summary.md`: present
- `reports/final_report.md`: present
