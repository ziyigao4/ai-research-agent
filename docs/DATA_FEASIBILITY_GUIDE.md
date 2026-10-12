# Data Feasibility Guide

Most research projects that fail, fail here: the data does not exist, is not labelled, cannot legally be used, or
leaks. This module's job is to find that out **before** any experiment runs, and to refuse to let the workflow pretend
otherwise.

```bash
research-agent data-audit my_project
```

writes `datasets/dataset_candidates.json` and `datasets/data_feasibility.md`.

## Verified versus claimed

Every `DatasetCandidate` has `verified_fields` and `evidence`. Only data the system actually loaded is verified.

| Source | What is known | Marked as |
|---|---|---|
| Your adapter's `load_dataset()` | row count, label coverage, duplicates, metadata — measured | verified (`evidence.kind = computed`, with the dataset fingerprint) |
| Adapter-declared license, URL, version | whatever you typed | declared by the adapter author, **not verified** |
| Hugging Face Hub search | card metadata: license tag, gating, size *category* | unverified; `num_examples` stays empty; `accessible: false` |
| A dataset named in the proposal | a name | "Existence, size, labels and license have NOT been verified" |

Nothing is downloaded by discovery. Kaggle and Papers with Code connectors are not implemented.

## The decision

`data/feasibility.py::decide` is a deterministic function — no model is asked whether the data is acceptable.

| Decision | When | Workflow effect | Claims |
|---|---|---|---|
| `BLOCKED` | No dataset could be loaded | `BLOCKED` | blocked |
| `NEEDS_ANNOTATION` | Gold-labelled validation or test split smaller than `min_eval_examples` (including zero gold labels) | `BLOCKED`, with an annotation plan | blocked |
| `FEASIBLE_WITH_MODIFICATIONS` | A gold evaluation set exists, but: unlabelled rows, non-gold labels, leakage warnings, or a **critical** leakage finding | approval required | permitted — unless a critical leakage finding exists |
| `FEASIBLE` | Fully gold-labelled, no findings | continues | permitted |

When gold labels are entirely absent, the report also recommends changing the research question instead of forcing the
project forward. The workflow cannot be pushed past a `BLOCKED`/`NEEDS_ANNOTATION` decision: `resume` re-runs the
review, and it blocks again until the data changes (`test_workflow_blocks_when_labels_are_missing_and_cannot_be_forced`).

"Performance claims blocked" has teeth: the research plan and every report carry the banner, and the confirmatory
(test) stage is skipped.

## Label provenance — the rule everything hangs on

Each label has a provenance: `gold`, `weak`, `pseudo`, `synthetic`, `none`.

> **Validation and test rows are drawn only from `gold` rows.** Everything else is training-only.

This is implemented in `data/splits.py`, not requested in a prompt, so it holds for every split strategy. Consequences:

- pseudo-labels can never be scored against, so "the student agrees with the teacher" can never show up as accuracy;
- a dataset with only pseudo/weak/synthetic labels yields empty evaluation splits → `NEEDS_ANNOTATION`;
- the `pseudo_label_contamination` check additionally flags non-gold labels in held-out rows and any overlap between
  held-out rows and `teacher_train_ids` (rows the pseudo-label teacher was trained on).

## Missing-label strategies

For each family the report gives applicability to *your* data plus eight fixed dimensions: scientific validity, label
noise, bias, false-positive/negative risk, compute cost, implementation difficulty, evaluation feasibility, leakage risk.

| Family | Applicable when | The trap |
|---|---|---|
| **A. Self-supervised** (contrastive, masked, representation learning) | unlabelled rows exist | Says nothing about task performance until probed with gold labels; contrastive negatives can be same-class |
| **B. Weak supervision** (metadata rules, geo/temporal proximity, trusted annotations, model votes) | metadata, groups, time or location exist | Systematic noise; high leakage risk if the rule's inputs are also model inputs |
| **C. Pseudo-labeling** (teacher + confidence filter, self-training) | some gold labels and unlabelled rows | Confirmation bias; never valid as evaluation; teacher must not have seen held-out rows |
| **D. Human-in-the-loop** (gold evaluation set, active learning, rubric, agreement) | always | Uncertainty-sampled labels are not a random sample — draw the evaluation set uniformly, before training |
| **E. Synthetic** (generated examples, perturbations, simulation) | real data exists to anchor it | Synthetic accuracy is not real accuracy; generator artefacts |

Ranking is rule-based: if no trustworthy evaluation set exists, **D comes first** (you need gold labels before anything
can be claimed); otherwise the cheapest valid use of unlabelled data (C, then A, then B), then D as optional, E last.

Example — the digits demo (30% labels): `C. Pseudo-labeling (recommended #1)`, `A (recommended #2)`,
`D (recommended #3)`, `E (#4)`, `B not applicable now` (no metadata to derive rules from).

## Leakage checks

Run on the **exact split the experiments will use** (`data/profile.py::leakage_checks`):

| Check | Detects | Severity | Fix |
|---|---|---|---|
| `split_contamination` | the same id in two splits | critical | — (indicates a split bug) |
| `exact_duplicates_across_splits` | byte-identical feature rows in train and held-out | critical | deduplicate; group split on the duplicate hash |
| `near_duplicates_across_splits` | near-identical rows (standardised distance < 5% of the typical pair distance) | warning | inspect; group them |
| `group_overlap` | same scene/entity/patient in train and held-out | critical | `SplitSpec(strategy="group")` |
| `geographic_overlap` | train and held-out rows in the same lat/lon cell | warning | `strategy="geographic"`, tune `geo_cell_deg` |
| `temporal_leakage` | training rows dated at/after the earliest held-out row | critical | `strategy="temporal"` |
| `metadata_leakage` | one metadata column predicts the label ≥ 95% and ≥ 20 points above majority | warning | keep it out of model inputs |
| `pseudo_label_contamination` | non-gold labels in held-out rows; teacher trained on held-out rows | critical | fix provenance / retrain teacher |

A check that cannot run reports `not_applicable` with the reason (e.g. "Dataset declares no groups; same-entity
contamination cannot be checked") — absence of a finding is not presented as absence of leakage.

Limits you should know: the near-duplicate scan is exhaustive pairwise and skipped above 20,000 rows; it works on the
feature matrix you provide, so for images/text pass embeddings; a random split cannot reveal distribution shift, and the
report says so rather than answering "no shift".

## Splits

| Strategy | Requires | Guarantee |
|---|---|---|
| `random` | — | held-out rows are gold; everything else trains |
| `group` | `groups` | no group spans train and held-out; unlabelled rows of a held-out group are excluded from training too |
| `geographic` | `coords` | as `group`, over lat/lon grid cells |
| `temporal` | `timestamps` | train < validation < test in time; anything at/after the cutoff is excluded from training |

The split seed is fixed in the plan and independent of training seeds, so every configuration is compared on identical
data; its fingerprint is stored with each run.

## Reading the report: a worked example

Fixture with ten rows per scene and a random split (`test_claims_blocked_when_split_leaks`):

```
Decision: FEASIBLE_WITH_MODIFICATIONS
Performance claims permitted: NO - blocked
- A gold evaluation set exists, but the current split leaks: group_overlap: <N> groups (scene/entity) appear in both
  train and held-out data. Use a group split.
Next steps
1. Change the split strategy in the adapter (group / temporal / geographic) or deduplicate, then re-run data-audit.
```

If you approve and continue anyway, experiments run but the final report states "Performance claims are blocked … No
conclusion is drawn" and the test split is never evaluated. Change `split_spec()` to `strategy="group"`, re-run
`data-audit`, and the finding clears.

## After changing data

Re-run `data-audit`. The dataset fingerprint is part of every experiment spec; the worker refuses to run a spec against
data with a different fingerprint, and the CLI warns that earlier runs are not comparable with new ones.
