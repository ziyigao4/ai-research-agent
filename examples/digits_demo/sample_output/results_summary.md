# Results Summary

Primary metric: `accuracy` (higher is better). All numbers were read back from MLflow and cross-checked against the immutable run records.

## Validation results (model selection)

| Configuration | Purpose | Params | Seeds done | validation mean ± std | Experiments |
|---|---|---|---|---|---|
| `majority_class` | baseline | `{'model': 'majority', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.0922 ± 0.0000 | exp-0001, exp-0002, exp-0003 |
| `logreg_supervised` | baseline | `{'model': 'logreg', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.9314 ± 0.0108 | exp-0004, exp-0005, exp-0006 |
| `cand-a72e3b` | candidate | `{'model': 'logreg', 'C': 1.0, 'self_training': True, 'threshold': 0.9}` | 3/3 | 0.9291 ± 0.0123 | exp-0007, exp-0008, exp-0009 |
| `cand-e04557` **(selected)** | candidate | `{'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.9338 ± 0.0108 | exp-0010, exp-0011, exp-0012 |

## Validation comparisons against the best baseline

| A | B (reference) | Paired seeds | Mean diff (A−B) | 95% CI | Verdict |
|---|---|---|---|---|---|
| `majority_class` | `logreg_supervised` | 3 | -0.839243 | [-0.866158, -0.812329] | supported: A is worse than B across seeds (95% interval excludes 0) |
| `cand-a72e3b` | `logreg_supervised` | 3 | -0.002364 | [-0.012537, 0.007809] | inconclusive: 95% interval of the paired difference includes 0 |
| `cand-e04557` | `logreg_supervised` | 3 | 0.002364 | [-0.038326, 0.043054] | inconclusive: 95% interval of the paired difference includes 0 |

_Validation numbers were used for selection, so they are optimistically biased and are not claims._

## Confirmatory results (held-out test)

| Configuration | Purpose | Params | Seeds done | test mean ± std | Experiments |
|---|---|---|---|---|---|
| `cand-e04557` | confirmatory | `{'model': 'logreg', 'C': 0.1, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.8889 ± 0.0108 | exp-0013, exp-0014, exp-0015 |
| `majority_class` | confirmatory | `{'model': 'majority', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.0922 ± 0.0000 | exp-0016, exp-0017, exp-0018 |
| `logreg_supervised` | confirmatory | `{'model': 'logreg', 'C': 1.0, 'self_training': False, 'threshold': 0.9}` | 3/3 | 0.8960 ± 0.0041 | exp-0019, exp-0020, exp-0021 |

### Test comparisons against the simple baseline

| A | B (reference) | Paired seeds | Mean diff (A−B) | 95% CI | Verdict |
|---|---|---|---|---|---|
| `cand-e04557` | `majority_class` | 3 | 0.79669 | [0.769776, 0.823604] | supported: A is better than B across seeds (95% interval excludes 0) |
| `logreg_supervised` | `majority_class` | 3 | 0.803783 | [0.79361, 0.813955] | supported: A is better than B across seeds (95% interval excludes 0) |
| `cand-e04557` | `logreg_supervised` | 3 | -0.007092 | [-0.03761, 0.023426] | inconclusive: 95% interval of the paired difference includes 0 |

## Failed or incomplete runs

- none

## Interpretation (hypotheses, not findings)

_Source: heuristic. Correlation between a configuration change and a metric change does not establish why it happened._

- Caveat: No LLM configured: no explanatory interpretation was generated. Numbers above are measured; causes are not established.
- Caveat: confidence intervals reflect seed-to-seed variance on one fixed data split, not sampling variance of the dataset.
