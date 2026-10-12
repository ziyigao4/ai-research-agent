# Does self-training help when most labels are missing? A small study on handwritten digits

## Research Question
When only about 30% of training examples have labels, does confidence-thresholded self-training
(pseudo-labeling the unlabeled examples) improve classification accuracy over training on the labeled
subset alone?

## Motivation
Label scarcity is the common case in applied ML. Pseudo-labeling is cheap, but confident errors can be
reinforced. We want a small, fully reproducible testbed for exercising the research workflow end to end.

## Hypotheses
- H1: A logistic-regression classifier trained on the labeled subset clearly outperforms a majority-class baseline.
- H2: Adding self-training on the unlabeled examples improves held-out accuracy over supervised-only training.
- H3: Very low confidence thresholds admit noisy pseudo-labels and reduce the benefit.

## Domain
Semi-supervised image classification (tabular pixel features).

## Datasets
- scikit-learn bundled digits dataset (8x8 handwritten digits), with 70% of labels deliberately withheld

## Models
- Logistic regression trained with SGD
- Nearest-centroid classifier
- Self-training wrapper with a confidence threshold

## Baselines
- Majority-class predictor
- Supervised logistic regression on the labeled subset only

## Metrics
- Accuracy
- Macro F1

## Compute
CPU only; each run should take a few seconds. No GPU.

## Deliverables
- A reproducible report comparing supervised-only and self-training configurations

## Open Questions
- Is a 30% labeled fraction small enough for self-training to matter on a dataset this easy?

We expect the effect of self-training may be small because the dataset is easy; this is an assumption, not a finding.
