# Width versus learning rate for a small MLP

## Research Question
On a synthetic two-class spiral, does a wider hidden layer improve validation accuracy at a fixed training budget?

## Hypotheses
- A 32-unit hidden layer reaches higher accuracy than an 8-unit layer within 60 epochs.

## Datasets
- synthetic-spiral (generated in code, fully labelled)

## Baselines
- Logistic regression (an MLP with no hidden layer)

## Metrics
- accuracy
