"""M3b: dataset profiling, splits, leakage checks, feasibility decisions and missing-label strategies."""

import json

import numpy as np
import pytest

from research_agent.adapters.base import DatasetBundle, SplitSpec
from research_agent.data.discovery import HuggingFaceSource
from research_agent.data.feasibility import STRATEGIES, assess_strategies, decide
from research_agent.data.profile import leakage_checks, profile_dataset
from research_agent.data.splits import make_split
from research_agent.literature.sources import HttpClient
from research_agent.models import FeasibilityDecision as D
from research_agent.orchestrator import Orchestrator
from research_agent.phases import Context
from research_agent.workflow.states import Phase, Status

from .conftest import make_project


def bundle(n=200, labeled_frac=1.0, **kw) -> DatasetBundle:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, 5)) + y[:, None] * 2
    labeled = rng.random(n) < labeled_frac
    return DatasetBundle(name="t", X=X, y=np.where(labeled, y, -1), labeled=labeled, **kw)


def sev(findings, check):
    return next(f.severity for f in findings if f.check == check)


def test_profile_counts_labels_and_duplicates():
    ds = bundle(labeled_frac=0.4)
    ds.X[10] = ds.X[3]
    p = profile_dataset(ds)
    assert p.num_examples == 200 and p.num_labeled == int(ds.labeled.sum()) and p.num_gold == p.num_labeled
    assert 0.3 < p.label_coverage < 0.5 and p.exact_duplicates == 1
    assert p.fingerprint == profile_dataset(ds).fingerprint
    ds.y[np.flatnonzero(ds.labeled)[0]] ^= 1
    assert profile_dataset(ds).fingerprint != p.fingerprint  # a single changed label changes the fingerprint


@pytest.mark.parametrize("strategy,extra", [("random", {}), ("group", {"groups": np.arange(200) // 5}),
                                              ("temporal", {"timestamps": np.arange(200)}), ("geographic", {"coords": np.random.default_rng(1).uniform(0, 10, (200, 2))})])  # fmt: skip
def test_eval_splits_contain_only_gold_labels(strategy, extra):
    ds = bundle(labeled_frac=0.5, **extra)
    prov = ds.provenance.copy()
    weak = np.flatnonzero(ds.labeled)[:20]
    prov[weak] = "pseudo"
    ds.provenance = prov
    split = make_split(ds, SplitSpec(strategy=strategy))
    held = np.concatenate([split.val, split.test])
    assert len(held) > 0 and (ds.provenance[held] == "gold").all() and ds.labeled[held].all()
    assert not set(weak) & set(held)  # pseudo-labelled rows can never be evaluated on
    assert not set(split.train) & set(held) and not set(split.val) & set(split.test)
    assert make_split(ds, SplitSpec(strategy=strategy)).fingerprint(ds.ids) == split.fingerprint(
        ds.ids
    )  # deterministic


def test_leakage_exact_and_near_duplicates_detected():
    ds = bundle()
    split = make_split(ds, SplitSpec())
    assert sev(leakage_checks(ds, split, SplitSpec()), "exact_duplicates_across_splits") == "ok"
    ds.X[split.test[0]] = ds.X[split.train[0]]
    ds.X[split.val[0]] = ds.X[split.train[1]] * 1.0001
    f = leakage_checks(ds, split, SplitSpec())
    assert (
        sev(f, "exact_duplicates_across_splits") == "critical" and sev(f, "near_duplicates_across_splits") == "warning"
    )


def test_group_leakage_found_by_random_split_and_removed_by_group_split():
    ds = bundle(groups=np.arange(200) // 10)
    rnd = SplitSpec(strategy="random")
    assert sev(leakage_checks(ds, make_split(ds, rnd), rnd), "group_overlap") == "critical"
    grp = SplitSpec(strategy="group")
    assert sev(leakage_checks(ds, make_split(ds, grp), grp), "group_overlap") == "ok"


def test_temporal_and_geographic_leakage():
    ds = bundle(timestamps=np.arange(200), coords=np.random.default_rng(2).uniform(0, 5, (200, 2)))
    rnd = SplitSpec(strategy="random")
    f = leakage_checks(ds, make_split(ds, rnd), rnd)
    assert sev(f, "temporal_leakage") == "critical" and sev(f, "geographic_overlap") == "warning"
    tmp = SplitSpec(strategy="temporal")
    assert sev(leakage_checks(ds, make_split(ds, tmp), tmp), "temporal_leakage") == "ok"
    geo = SplitSpec(strategy="geographic")
    assert sev(leakage_checks(ds, make_split(ds, geo), geo), "geographic_overlap") == "ok"


def test_metadata_leakage_detected():
    ds = bundle()
    ds.metadata = {
        "source_site": np.where(ds.y == 1, "hospital_a", "hospital_b"),
        "random_tag": np.random.default_rng(3).integers(0, 4, 200),
    }
    f = leakage_checks(ds, make_split(ds, SplitSpec()), SplitSpec())
    finding = next(x for x in f if x.check == "metadata_leakage")
    assert finding.severity == "warning" and "source_site" in finding.detail and "random_tag" not in finding.detail


def test_pseudo_label_contamination_detected():
    ds = bundle()
    split = make_split(ds, SplitSpec())
    ds.teacher_train_ids = ds.ids[split.test[:5]]  # the teacher saw test rows
    assert sev(leakage_checks(ds, split, SplitSpec()), "pseudo_label_contamination") == "critical"
    ds.teacher_train_ids = None
    ds.provenance[split.val[0]] = "pseudo"  # a pseudo-label smuggled into validation
    assert sev(leakage_checks(ds, split, SplitSpec()), "pseudo_label_contamination") == "critical"


def _decide(ds, min_eval=20):
    spec = SplitSpec()
    split = make_split(ds, spec)
    p = profile_dataset(ds)
    return decide(p, [], leakage_checks(ds, split, spec), len(split.val), len(split.test), min_eval)


def test_feasibility_decisions():
    assert _decide(bundle()).decision == D.FEASIBLE
    partial = _decide(bundle(labeled_frac=0.5), min_eval=10)
    assert partial.decision == D.FEASIBLE_WITH_MODIFICATIONS and partial.performance_claims_allowed
    none = _decide(bundle(labeled_frac=0.0))
    assert (
        none.decision == D.NEEDS_ANNOTATION and not none.performance_claims_allowed and none.recommend_changing_question
    )
    assert any("Annotation plan" in s for s in none.next_steps) and any("inter-annotator" in s for s in none.next_steps)
    few = _decide(bundle(labeled_frac=0.1), min_eval=50)
    assert few.decision == D.NEEDS_ANNOTATION and not few.performance_claims_allowed
    missing = decide(None, [], [], 0, 0, 20)
    assert missing.decision == D.BLOCKED and not missing.performance_claims_allowed and missing.next_steps


def test_critical_leakage_blocks_claims_even_with_full_labels():
    ds = bundle(groups=np.arange(200) // 10)
    r = _decide(ds)
    assert r.decision == D.FEASIBLE_WITH_MODIFICATIONS and not r.performance_claims_allowed
    assert any("group" in s for s in r.next_steps)


def test_only_pseudo_labels_means_no_trustworthy_evaluation():
    ds = bundle()
    ds.provenance = np.full(200, "pseudo")
    r = _decide(ds)
    assert r.decision == D.NEEDS_ANNOTATION and not r.performance_claims_allowed
    assert any("cannot stand in for ground truth" in x for x in r.reasoning)


def test_strategy_analysis_covers_all_families_and_dimensions():
    assert [s["family"][0] for s in STRATEGIES] == list("ABCDE")
    dims = [
        "scientific_validity",
        "label_noise",
        "bias",
        "fp_fn_risk",
        "compute_cost",
        "implementation_difficulty",
        "evaluation_feasibility",
        "leakage_risk",
    ]
    out = assess_strategies(profile_dataset(bundle(labeled_frac=0.0)), eval_ok=False)
    assert all(getattr(s, d) for s in out for d in dims)
    by = {s.family[0]: s for s in out}
    assert by["D"].recommended_rank == 1  # no gold labels -> human labelling of an evaluation set comes first
    assert not by["C"].applicable and by["A"].applicable  # no teacher possible, but unlabelled rows exist
    assert "not validation" in by["C"].scientific_validity


def test_huggingface_metadata_is_recorded_as_unverified(tmp_path):
    payload = json.dumps(
        [
            {
                "id": "fixture-org/fixture-set",
                "sha": "abc123",
                "gated": True,
                "tags": ["modality:image", "license:cc-by-4.0", "size_categories:10K<n<100K"],
                "downloads": 5,
                "lastModified": "2024-01-01",
            }
        ]
    ).encode()
    urls = []
    http = HttpClient(tmp_path, 0, lambda u: (urls.append(u), payload)[1])
    c = HuggingFaceSource(http).search("fixture set")[0]
    assert (
        c.name == "fixture-org/fixture-set"
        and c.version == "abc123"
        and c.license == "cc-by-4.0"
        and c.modality == "image"
    )
    assert "gated" in c.access_restrictions and c.num_examples is None and c.verified_fields == [] and not c.accessible
    assert c.evidence[0].kind == "url" and c.evidence[0].ref == urls[0]


def test_workflow_blocks_when_labels_are_missing_and_cannot_be_forced(root):
    ws = make_project(root, settings={"labeled_fraction": 0.0})
    ctx = Context(ws)
    state = Orchestrator(ctx).run()
    assert state.phase == Phase.DATA_FEASIBILITY_REVIEW and state.status == Status.BLOCKED
    report = ws.artifact("data_feasibility").read_text()
    assert "NEEDS_ANNOTATION" in report and "NO - blocked" in report and "Annotation plan" in report
    for letter in "ABCDE":
        assert f"### {letter}. " in report
    # resuming without fixing the data lands in the same place: there is no way around the gate
    ctx.workflow.resume()
    again = Orchestrator(Context(ws)).run()
    assert again.phase == Phase.DATA_FEASIBILITY_REVIEW and again.status == Status.BLOCKED
    assert not ws.artifact("research_plan").exists()


def test_workflow_blocks_without_any_loadable_dataset(root):
    ws = make_project(root, with_adapter=False)
    ctx = Context(ws)
    state = Orchestrator(ctx).run()
    assert state.status == Status.BLOCKED and state.phase == Phase.DATA_FEASIBILITY_REVIEW
    cands = json.loads(ws.artifact("dataset_candidates").read_text())
    assert cands["inspected_profile"] is None
    assert [c["name"] for c in cands["candidates"]] == ["synthetic-blobs"] and cands["candidates"][0][
        "num_examples"
    ] is None
    assert "NOT been verified" in cands["candidates"][0]["known_limitations"][0]
    assert "`BLOCKED`" in ws.artifact("data_feasibility").read_text()


def test_partial_labels_require_approval_then_proceed(root):
    ws = make_project(root, settings={"labeled_fraction": 0.6})
    ctx = Context(ws)
    state = Orchestrator(ctx).run()
    assert state.status == Status.WAITING_FOR_APPROVAL and ctx.approvals.pending()[0]["kind"] == "data_modifications"
    assert Orchestrator(ctx).run().status == Status.WAITING_FOR_APPROVAL  # running again does not sneak past
    ctx.approvals.decide(ctx.approvals.pending()[0]["id"], False, by="test")
    assert Orchestrator(ctx).run().status == Status.BLOCKED  # rejection blocks
