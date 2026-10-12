# Research Plan

Plan hash: `2c410a265b60` - narrative written by: heuristic

**Research question:** When only about 30% of training examples have labels, does confidence-thresholded self-training (pseudo-labeling the unlabeled examples) improve classification accuracy over training on the labeled subset alone?

## Hypotheses (to be tested - not yet supported)
- H1: H1: A logistic-regression classifier trained on the labeled subset clearly outperforms a majority-class baseline.
- H2: H2: Adding self-training on the unlabeled examples improves held-out accuracy over supervised-only training.
- H3: H3: Very low confidence thresholds admit noisy pseudo-labels and reduce the benefit.

## Dataset usage
Dataset 'sklearn-digits-30pct-labels' (fingerprint 22995fb9cee78c27). Split: {'strategy': 'random', 'val_frac': 0.25, 'test_frac': 0.25, 'seed': 12345, 'geo_cell_deg': 1.0}. Validation and test rows are drawn from gold labels only; unlabelled and non-gold rows are training-only.

## Baselines (fixed by the project adapter)
- `majority_class`: {'model': 'majority', 'C': 1.0, 'self_training': False, 'threshold': 0.9} - Simplest possible reference.
- `logreg_supervised`: {'model': 'logreg', 'C': 1.0, 'self_training': False, 'threshold': 0.9} - Supervised-only on the labelled subset.

## Methodology
Run the simple baseline(s) first, then explore the declared search space one change at a time starting from the best configuration so far. Select on validation data only; evaluate the selected configuration and the baseline once on the held-out test split.

### Architecture choices
Limited to the options the project adapter declares in its search space.

### Training objectives
Defined by the project adapter for each configuration.

## Search space
- `self_training`: [False, True]
- `threshold`: [0.7, 0.9, 0.99]
- `model`: ['logreg', 'nearest_centroid']
- `C`: [0.1, 1.0, 10.0]

## Evaluation
- Primary metric: `accuracy` (higher is better)
- Metrics named in the proposal: Accuracy, Macro F1

## Experiment stages
- **exploratory**: Free-form probing. Never reported as a result; never touches the test split.
- **model_selection**: Baselines and candidates compared on the VALIDATION split over all seeds. Used to choose a configuration.
- **confirmatory**: The selected configuration and the simple baseline evaluated ONCE on the held-out TEST split. Only these numbers support claims.

## Ablation plan
- Vary 'self_training' over [False, True] holding other parameters at the best configuration.
- Vary 'threshold' over [0.7, 0.9, 0.99] holding other parameters at the best configuration.
- Vary 'model' over ['logreg', 'nearest_centroid'] holding other parameters at the best configuration.
- Vary 'C' over [0.1, 1.0, 10.0] holding other parameters at the best configuration.

## Robustness checks
- Repeat every configuration over seeds [0, 1, 2].
- Re-check leakage findings on the exact split used.

## Statistical validation
Every configuration runs on seeds [0, 1, 2]. Configurations are compared by paired per-seed differences with a 95% t-interval. A difference is called 'supported' only with >= 3 paired seeds and an interval excluding 0; otherwise 'inconclusive'. Intervals capture seed variance on a fixed split, not data-sampling variance.

## Compute and budget
- max_experiments: 12
- max_compute_seconds: 900.0
- max_gpu_hours: 0.0
- max_llm_tokens: 500000
- max_llm_cost_usd: 5.0
- estimated_seconds_per_run: 5.0
- estimated_baseline_seconds: 30.0
- estimated_worst_case_seconds: 105.0
- uses_gpu: False

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Single-seed differences mistaken for effects | high | high | Repeat seeds; report paired confidence intervals; confirmatory test evaluated once. |

## Scientific constraints
- Pseudo-labels are used for training only; validation and test use the original gold labels.
- The labelled fraction is fixed at 30%; conclusions do not transfer to other fractions without re-running.
