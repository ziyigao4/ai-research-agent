"""Dataset feasibility decision and missing-label strategy analysis.

The decision is a deterministic function of verified facts (profile, split sizes, leakage findings).
An LLM is never asked whether the data is 'good enough'.
"""

from __future__ import annotations

from ..models import (
    DatasetCandidate,
    DatasetProfile,
    FeasibilityDecision,
    FeasibilityQuestion,
    FeasibilityReport,
    LeakageFinding,
    StrategyAssessment,
)

D = FeasibilityDecision

# Knowledge base: family, strategy, then the eight analysis dimensions required for every strategy.
STRATEGIES: list[dict[str, str]] = [
    dict(
        family="A. Self-supervised learning",
        strategy="Contrastive / masked / representation learning on unlabelled rows",
        scientific_validity="Valid for learning representations. Says nothing about task performance until evaluated on gold labels.",
        label_noise="None introduced (no labels are created). Augmentation choices can encode wrong invariances.",
        bias="Inherits the sampling bias of the unlabelled pool; frequent modes dominate the representation.",
        fp_fn_risk="Contrastive 'negatives' may be same-class pairs (false negatives), which hurts fine-grained tasks.",
        compute_cost="Medium to high: pretraining usually costs more than supervised fine-tuning.",
        implementation_difficulty="Medium: needs augmentations/masking suited to the modality.",
        evaluation_feasibility="Requires a gold-labelled probe/fine-tune set; without one only proxy metrics exist.",
        leakage_risk="Pretraining on unlabelled copies of held-out rows leaks; exclude held-out groups from pretraining.",
    ),
    dict(
        family="B. Weak supervision",
        strategy="Metadata-derived labels / geographic or temporal proximity / trusted source annotations / pretrained-model votes",
        scientific_validity="Valid as a noisy training signal when the labelling rule is documented. Not ground truth.",
        label_noise="Systematic (rule-dependent) rather than random; estimate it on a gold subset.",
        bias="Rules cover easy/typical cases; coverage gaps correlate with subgroups.",
        fp_fn_risk="Proximity rules create false positives (near but unrelated) and false negatives (related but far).",
        compute_cost="Low.",
        implementation_difficulty="Low to medium: writing and auditing labelling functions.",
        evaluation_feasibility="Only against gold labels. Agreement with the weak labels themselves is not accuracy.",
        leakage_risk="High if the metadata used for labels is also a model input or differs between splits.",
    ),
    dict(
        family="C. Pseudo-labeling",
        strategy="Teacher predictions with confidence filtering / iterative self-training",
        scientific_validity="Valid semi-supervised method. A model agreeing with its own teacher is not validation.",
        label_noise="Confident errors are kept and reinforced (confirmation bias); noise grows across iterations.",
        bias="Amplifies the teacher's biases; hard and minority classes are filtered out by confidence thresholds.",
        fp_fn_risk="Low thresholds admit false positives; high thresholds discard hard true positives.",
        compute_cost="Low to medium: one extra inference pass plus retraining per iteration.",
        implementation_difficulty="Low.",
        evaluation_feasibility="Requires gold labels the teacher never saw. Pseudo-labels must never enter val/test.",
        leakage_risk="Critical if the teacher was trained on, or pseudo-labels are assigned to, held-out rows.",
    ),
    dict(
        family="D. Human-in-the-loop labeling",
        strategy="Small gold evaluation set, active learning with uncertainty sampling, annotation rubric, inter-annotator agreement",
        scientific_validity="Highest: the only route to independently verified ground truth.",
        label_noise="Annotator disagreement; measure it (e.g. Cohen's kappa on a doubly-annotated subset).",
        bias="Uncertainty-sampled labels are NOT a random sample - draw the evaluation set uniformly at random.",
        fp_fn_risk="Depends on rubric clarity; ambiguous classes need an explicit 'unsure' option.",
        compute_cost="Negligible compute; real cost is annotator time.",
        implementation_difficulty="Medium: rubric, tooling, adjudication.",
        evaluation_feasibility="Enables trustworthy evaluation. Size the set so the confidence interval is narrow enough to matter.",
        leakage_risk="Low, provided the evaluation rows are fixed before any model is trained and never used for selection.",
    ),
    dict(
        family="E. Synthetic data",
        strategy="Controlled synthetic examples / perturbations / simulation",
        scientific_validity="Valid for controlled tests and augmentation. Performance on synthetic data is not performance on real data.",
        label_noise="Labels are exact by construction but may not match real-world semantics (sim-to-real gap).",
        bias="The generator's assumptions become the model's assumptions.",
        fp_fn_risk="Models can learn generator artefacts and fail silently on real inputs.",
        compute_cost="Low to high depending on the simulator.",
        implementation_difficulty="Medium to high.",
        evaluation_feasibility="Usable for robustness probes only; real-data claims still need real gold labels.",
        leakage_risk="High if synthetic variants of held-out rows are generated into the training set.",
    ),
]


def assess_strategies(profile: DatasetProfile | None, eval_ok: bool) -> list[StrategyAssessment]:
    unlabelled = (profile.num_examples - profile.num_labeled) if profile else 0
    gold = profile.num_gold if profile else 0
    has_meta = bool(
        profile and (profile.metadata_columns or profile.has_groups or profile.has_timestamps or profile.has_coords)
    )
    applicability = {
        "A": (
            unlabelled > 0,
            f"{unlabelled} unlabelled rows available for pretraining."
            if unlabelled
            else "No unlabelled rows to learn from.",
        ),
        "B": (
            has_meta,
            "Metadata/groups/time/location present to derive labelling rules from."
            if has_meta
            else "No metadata to derive weak labels from; would need external trusted annotations.",
        ),
        "C": (
            gold > 0 and unlabelled > 0,
            f"{gold} gold labels can train a teacher for {unlabelled} unlabelled rows."
            if gold and unlabelled
            else "Needs both gold seed labels (or an external teacher) and unlabelled rows.",
        ),
        "D": (
            True,
            "Always possible; required here because the gold evaluation set is missing or too small."
            if not eval_ok
            else "Possible; optional since a gold evaluation set exists.",
        ),
        "E": (
            profile is not None,
            "Usable for augmentation/robustness probes only." if profile else "No real data to anchor a generator.",
        ),
    }
    # Ranking: trustworthy evaluation first, then the cheapest valid way to use unlabelled data.
    order = (["D"] if not eval_ok else []) + ["C", "A", "B"] + (["D"] if eval_ok else []) + ["E"]
    ranks = {}
    for fam in order:
        if applicability[fam][0]:
            ranks[fam] = len(ranks) + 1
    out = []
    for s in STRATEGIES:
        fam = s["family"][0]
        ok, why = applicability[fam]
        out.append(StrategyAssessment(**s, applicable=ok, applicability_reason=why, recommended_rank=ranks.get(fam)))
    return out


def decide(
    profile: DatasetProfile | None,
    candidates: list[DatasetCandidate],
    leakage: list[LeakageFinding],
    n_val: int,
    n_test: int,
    min_eval: int,
    labels_needed_for_training: bool = True,
) -> FeasibilityReport:
    reasoning: list[str] = []
    next_steps: list[str] = []

    if profile is None:
        unverified = [c.name for c in candidates]
        reasoning.append("No dataset could be loaded and inspected, so nothing about the data is verified.")
        if unverified:
            reasoning.append(
                f"{len(unverified)} candidate(s) are known by name/metadata only: {', '.join(unverified[:8])}."
            )
        next_steps += [
            "Obtain one candidate dataset (check its license and access terms first) and expose it through the project adapter's load_dataset().",
            "Re-run `research-agent data-audit` so labels, size, duplicates and leakage are measured rather than assumed.",
            "If no suitable dataset can be obtained, narrow or change the research question.",
        ]
        return FeasibilityReport(
            decision=D.BLOCKED, reasoning=reasoning, next_steps=next_steps, performance_claims_allowed=False,
            strategies=assess_strategies(None, False), questions=_questions(None, leakage, n_val, n_test, min_eval, candidates),
            recommend_changing_question=True,
        )  # fmt: skip

    eval_ok = n_val >= min_eval and n_test >= min_eval
    critical = [f for f in leakage if f.severity == "critical"]
    warnings = [f for f in leakage if f.severity == "warning"]
    unlabelled = profile.num_examples - profile.num_labeled
    non_gold = profile.num_labeled - profile.num_gold
    claims = eval_ok and not critical

    if not eval_ok:
        decision = D.NEEDS_ANNOTATION
        if profile.num_gold == 0:
            reasoning.append(
                "The dataset has no independently verified (gold) labels. No trustworthy validation or test set can be built."
            )
        else:
            reasoning.append(
                f"Only {profile.num_gold} gold labels exist; the split yields {n_val} validation and {n_test} test rows, "
                f"below the configured minimum of {min_eval} per split."
            )
        reasoning.append(
            "Performance claims are blocked: weak, pseudo or synthetic labels cannot stand in for ground truth."
        )
        need = max(0, 2 * min_eval - (n_val + n_test))
        next_steps += [
            f"Annotation plan: draw a uniformly random sample of at least {need} additional rows (fixed before any training) and have them labelled.",
            "Write an annotation rubric with an explicit 'unsure' option; double-annotate >= 20% and report inter-annotator agreement.",
            "Mark the new labels provenance='gold' in the adapter and re-run `research-agent data-audit`.",
            "Alternative: reframe the research question so it can be answered without task labels (e.g. representation quality on an existing labelled benchmark).",
        ]
    elif critical:
        decision = D.FEASIBLE_WITH_MODIFICATIONS
        reasoning.append(
            "A gold evaluation set exists, but the current split leaks: "
            + "; ".join(f"{f.check}: {f.detail}" for f in critical)
        )
        reasoning.append("Performance claims are blocked until the critical leakage findings are resolved.")
        next_steps.append(
            "Change the split strategy in the adapter (group / temporal / geographic) or deduplicate, then re-run `research-agent data-audit`."
        )
    elif unlabelled or non_gold or warnings:
        decision = D.FEASIBLE_WITH_MODIFICATIONS
        if unlabelled:
            reasoning.append(
                f"{unlabelled} of {profile.num_examples} rows are unlabelled ({1 - profile.label_coverage:.1%}); only {profile.num_gold} gold labels are available."
            )
            next_steps.append(
                "Decide how unlabelled rows are used (see the missing-label strategies below). Supervised-only on the labelled subset is the reference baseline."
            )
        if non_gold:
            reasoning.append(
                f"{non_gold} labels are weak/pseudo/synthetic. They may be trained on but are excluded from validation and test."
            )
        for f in warnings:
            reasoning.append(f"Warning - {f.check}: {f.detail}")
            next_steps.append(f"Address or explicitly accept the '{f.check}' warning before making claims.")
        reasoning.append(
            f"A gold evaluation set can be built ({n_val} validation / {n_test} test rows), so performance claims on it are permitted."
        )
    else:
        decision = D.FEASIBLE
        reasoning.append(
            f"All {profile.num_examples} rows carry gold labels; the split gives {n_val} validation / {n_test} test rows with no leakage findings."
        )

    if profile.exact_duplicates:
        reasoning.append(f"{profile.exact_duplicates} exact duplicate rows exist in the dataset as a whole.")
        next_steps.append("Deduplicate before splitting, or use a group split keyed on the duplicate hash.")
    lic = next((c.license for c in candidates if c.accessible), "unknown")
    if lic == "unknown":
        next_steps.append("License is unknown: confirm terms of use before sharing data or publishing results.")
    if eval_ok:
        next_steps.append("Use validation data for model selection only; evaluate on the test split once, at the end.")

    return FeasibilityReport(
        decision=decision, reasoning=reasoning, next_steps=next_steps, performance_claims_allowed=claims,
        questions=_questions(profile, leakage, n_val, n_test, min_eval, candidates), strategies=assess_strategies(profile, eval_ok),
        leakage=leakage, dataset=profile.name, dataset_fingerprint=profile.fingerprint,
        recommend_changing_question=(decision == D.NEEDS_ANNOTATION and profile.num_gold == 0),
    )  # fmt: skip


def _questions(profile, leakage, n_val, n_test, min_eval, candidates) -> list[FeasibilityQuestion]:
    Q = FeasibilityQuestion
    if profile is None:
        na = "Unknown - no dataset has been loaded."
        return [Q(question=q, answer=na, evidence="none") for q in (
            "Is the required dataset available?", "Are the labels sufficient?", "Is the test set trustworthy?",
        )]  # fmt: skip
    find = {f.check: f for f in leakage}

    def lk(*checks: str) -> str:
        return "; ".join(f"{c}: {find[c].severity} - {find[c].detail}" for c in checks if c in find) or "not checked"

    classes = profile.class_counts
    imbalance = (
        f"{len(classes)} classes, smallest {min(classes.values())}, largest {max(classes.values())}"
        if classes
        else "class counts unavailable"
    )
    ev = f"profile of fingerprint {profile.fingerprint}"
    return [
        Q(
            question="Is the required dataset available?",
            answer=f"Yes - '{profile.name}' ({profile.version}) was loaded: {profile.num_examples} rows x {profile.num_features} features.",
            evidence=ev,
        ),
        Q(
            question="Does it match the research question?",
            answer="Not decidable by code. Compare the proposal's stated task with the label schema below; recorded as an item for human review.",
            evidence="requires human judgment",
        ),
        Q(
            question="Are the labels sufficient?",
            answer=f"{profile.num_labeled}/{profile.num_examples} labelled ({profile.label_coverage:.1%}); {profile.num_gold} gold; provenance {profile.provenance_counts}.",
            evidence=ev,
        ),
        Q(
            question="Is the dataset large enough?",
            answer=f"{profile.num_gold} gold rows; {imbalance}. Evaluation splits: {n_val} val / {n_test} test (minimum {min_eval}).",
            evidence=ev,
        ),
        Q(
            question="Can positive and negative pairs be identified?",
            answer=(
                "Yes via gold class labels (same class = positive)."
                if profile.num_gold
                else "No gold labels: pairs would rely on augmentation or metadata proximity, with false-negative risk."
            )
            + (" Groups are available for same-entity positives." if profile.has_groups else ""),
            evidence=ev,
        ),
        Q(
            question="Is the test set trustworthy?",
            answer=("Built from gold labels only. " if n_test else "No test set can be built. ")
            + lk("pseudo_label_contamination", "split_contamination"),
            evidence="leakage checks on the planned split",
        ),
        Q(
            question="Is there distribution shift?",
            answer="A random split assumes i.i.d. data and cannot reveal shift. "
            + lk("temporal_leakage", "geographic_overlap"),
            evidence="leakage checks; no shift test is run on a random split",
        ),
        Q(
            question="Could there be duplication or leakage?",
            answer=f"{profile.exact_duplicates} exact and {profile.near_duplicates if profile.near_duplicates >= 0 else 'unscanned'} near-duplicate rows overall. "
            + lk(
                "exact_duplicates_across_splits", "near_duplicates_across_splits", "group_overlap", "metadata_leakage"
            ),
            evidence="row hashing + cosine scan",
        ),
        Q(
            question="What preprocessing is necessary?",
            answer="Decided by the adapter. Fit any scaler/encoder on training rows only."
            + (" Deduplicate first." if profile.exact_duplicates else ""),
            evidence="platform rule",
        ),
        Q(
            question="Expected storage and compute cost?",
            answer=f"Features occupy {profile.storage_mb} MB in memory. Per-run compute is estimated by the adapter and reported in the research plan.",
            evidence=ev,
        ),
    ]


def render_markdown(report: FeasibilityReport, candidates: list[DatasetCandidate], reasoner_mode: str) -> str:
    L = [
        "# Data Feasibility Report", "",
        f"**Decision: `{report.decision.value}`**  ",
        f"**Performance claims permitted:** {'yes (gold evaluation split only)' if report.performance_claims_allowed else 'NO - blocked'}  ",
        f"Dataset: `{report.dataset or 'none'}`  fingerprint: `{report.dataset_fingerprint or 'n/a'}`", "",
        "> This decision is computed by deterministic rules from measured properties of the data. "
        "It was not generated by a language model.", "",
        "## Reasoning", *[f"- {r}" for r in report.reasoning], "",
        "## Next steps", *[f"{i}. {s}" for i, s in enumerate(report.next_steps, 1)], "",
    ]  # fmt: skip
    if report.recommend_changing_question:
        L += [
            "## Recommendation",
            "The data cannot support the research question as posed. Consider changing the question rather than forcing the project forward.",
            "",
        ]
    L += ["## Feasibility questions", "", "| Question | Answer | Evidence |", "|---|---|---|"]
    L += [f"| {q.question} | {q.answer} | {q.evidence} |" for q in report.questions]
    L += ["", "## Leakage checks (on the planned split)", "", "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {f.check} | {f.severity} | {f.detail} |" for f in report.leakage] or [
        "| - | not run | no dataset loaded |"
    ]
    L += ["", "## Missing-label strategies", "",
          "Weak, pseudo and synthetic labels are training signals only. They are never treated as ground truth, "
          "and a model agreeing with its own teacher is not validation.", ""]  # fmt: skip
    for s in sorted(report.strategies, key=lambda s: (s.recommended_rank is None, s.recommended_rank or 0)):
        rank = f"recommended #{s.recommended_rank}" if s.recommended_rank else "not applicable now"
        L += [
            f"### {s.family} ({rank})", f"*{s.strategy}*", "",
            f"- **Applicable here:** {'yes' if s.applicable else 'no'} - {s.applicability_reason}",
            f"- **Scientific validity:** {s.scientific_validity}", f"- **Label noise:** {s.label_noise}", f"- **Bias:** {s.bias}",
            f"- **False positive / negative risk:** {s.fp_fn_risk}", f"- **Compute cost:** {s.compute_cost}",
            f"- **Implementation difficulty:** {s.implementation_difficulty}", f"- **Evaluation feasibility:** {s.evaluation_feasibility}",
            f"- **Leakage risk:** {s.leakage_risk}", "",
        ]  # fmt: skip
    L += [
        "## Dataset candidates",
        "",
        "| Name | Source | Inspected | Examples | Labels | License | Access |",
        "|---|---|---|---|---|---|---|",
    ]
    L += [
        f"| {c.name} | {c.source} | {'yes' if c.accessible else 'no'} | {c.num_examples if c.num_examples is not None else 'unverified'} | {c.label_availability} | {c.license} | {c.access_restrictions} |"
        for c in candidates
    ]
    L += [
        "",
        f"_Full candidate records with evidence: `dataset_candidates.json`. Reasoning mode: {reasoner_mode}._",
        "",
    ]
    return "\n".join(L)
