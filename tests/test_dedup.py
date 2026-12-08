"""The duplicate funnel: features, the fitted scorer, and incremental clusters."""

import json

import pytest

from patchwork.dedup.cluster import Cluster, ClusterIndex, Member, completeness
from patchwork.dedup.features import FEATURE_NAMES, IssueView, extract, mask_message
from patchwork.dedup.funnel import LINK_THRESHOLD, run_funnel, score_pairs
from patchwork.dedup.scorer import DuplicateScorer
from patchwork.pipeline.contract import IssueFacts
from patchwork.pipeline.facts import normalize

UPLOAD_HANG = """Uploads stall on a slow link. Client 2.4.1.

```
Traceback (most recent call last):
  File "src/upload/session.py", line 141, in send
  File "src/upload/retry.py", line 96, in _sleep_then_retry
TimeoutError: read timed out after 30 seconds
```
"""
UPLOAD_HANG_AGAIN = """Upload never gives up. Running 2.4.1 here too.

```
Traceback (most recent call last):
  File "src/upload/session.py", line 203, in send
  File "src/upload/retry.py", line 96, in _sleep_then_retry
TimeoutError: read timed out after 7 seconds
```
"""
API_500 = (
    "POST /widgets with an empty body returns 500. Server 3.1.0.\n\n"
    "ValueError: empty payload\n"
)


def view(number, title, body, **kw):
    return IssueView.build(
        number=number, title=title, body=body, facts=normalize(title, body), **kw
    )


# -- features ------------------------------------------------------------------------


def test_masking_makes_two_reports_of_one_error_look_alike():
    a = mask_message("TimeoutError: read timed out after 30 seconds")
    b = mask_message("TimeoutError: read timed out after 7 seconds")
    assert a == b


def test_masking_still_separates_different_errors():
    assert mask_message("ValueError: empty payload") != mask_message("KeyError: missing id")


def test_the_same_crash_reported_twice_scores_high_on_frames_and_errors():
    a = view(1, "Uploads hang forever", UPLOAD_HANG)
    b = view(2, "Upload never times out", UPLOAD_HANG_AGAIN)
    f = extract(a, b)

    # Line numbers differ, so the fingerprints are equal only because extraction keeps
    # path and function and nothing else.
    assert f.fingerprint_exact == 1.0
    assert f.frame_jaccard == 1.0
    assert f.error_similarity > 0.95
    assert f.version_disjoint == 0.0


def test_unrelated_issues_score_low_everywhere_that_matters():
    f = extract(view(1, "Uploads hang forever", UPLOAD_HANG), view(3, "API returns 500", API_500))
    assert f.fingerprint_exact == 0.0
    assert f.frame_jaccard == 0.0
    assert f.error_similarity < 0.6


def test_disjoint_versions_are_flagged_as_a_veto_signal():
    a = view(1, "crash", "Running 2.4.1.\nValueError: boom\n")
    b = view(2, "crash", "Running 9.9.9.\nValueError: boom\n")
    assert extract(a, b).version_disjoint == 1.0


def test_features_never_see_the_localization_gold():
    """fix_files is the localization target; a feature built from it trains on the answer."""
    assert "fix_files" not in FEATURE_NAMES
    assert extract(view(1, "a", "x"), view(2, "b", "y")).localization_overlap == 0.0


def test_localization_overlap_is_used_when_paths_are_supplied():
    a = view(1, "a", "x", paths=("src/upload/retry.py", "src/upload/session.py"))
    b = view(2, "b", "y", paths=("src/upload/retry.py",))
    assert extract(a, b).localization_overlap == 0.5


# -- scorer --------------------------------------------------------------------------


def _training_set():
    """Positives share frames and errors; negatives share only vocabulary.

    Spread, not constants: a fit on constant-valued features produces near-zero
    standard deviations, and then every real input is an outlier.
    """
    rows, labels = [], []
    for i in range(12):
        t = i / 11
        rows.append([1.0, 0.75 + 0.25 * t, 0.80 + 0.19 * t, 0.45 + 0.45 * t, 0.15 + 0.6 * t,
                     0.0, 0.0])
        labels.append(True)
    for i in range(36):
        t = i / 35
        rows.append([0.0, 0.0 + 0.35 * t, 0.10 + 0.45 * t, 0.10 + 0.6 * t, 0.05 + 0.5 * t,
                     1.0 if i % 4 == 0 else 0.0, 0.0])
        labels.append(False)
    return rows, labels


def test_a_single_out_of_range_feature_cannot_veto_a_strong_match():
    """Regression: an unclamped z-score drove a perfect pair's probability to 0.0."""
    rows, labels = _training_set()
    scorer = DuplicateScorer.fit(rows, labels)
    # Everything that matters says duplicate; title overlap is far below anything the
    # fit ever saw, which must cost the pair some confidence but not all of it.
    assert scorer.probability([1.0, 1.0, 1.0, 0.61, 0.0001, 0.0, 0.0]) > 0.5


def test_the_fit_is_deterministic():
    rows, labels = _training_set()
    a = DuplicateScorer.fit(rows, labels)
    b = DuplicateScorer.fit(rows, labels)
    assert a.weights == b.weights and a.bias == b.bias


def test_class_weighting_keeps_the_minority_class_learnable():
    """Unweighted, a 1:3 split teaches the model to answer "no" and find nothing."""
    rows, labels = _training_set()
    scorer = DuplicateScorer.fit(rows, labels)
    positive = scorer.probability([1.0, 1.0, 0.95, 0.80, 0.60, 0.0, 0.0])
    negative = scorer.probability([0.0, 0.1, 0.30, 0.70, 0.55, 0.0, 0.0])
    assert positive > 0.8
    assert negative < 0.2


def test_one_class_data_yields_no_model_rather_than_a_confident_one():
    scorer = DuplicateScorer.fit([[1.0] * 7] * 5, [True] * 5)
    assert scorer.fitted is False
    assert scorer.probability([1.0] * 7) == 0.0


def test_the_model_explains_which_signal_decided_it():
    rows, labels = _training_set()
    scorer = DuplicateScorer.fit(rows, labels)
    contributions = scorer.explain([1.0, 1.0, 0.95, 0.80, 0.60, 0.0, 0.0])

    assert contributions == sorted(contributions, key=lambda kv: -abs(kv[1]))
    assert {name for name, _ in contributions} == set(FEATURE_NAMES)
    assert scorer.top_signal([1.0, 1.0, 0.95, 0.80, 0.60, 0.0, 0.0]) in FEATURE_NAMES


def test_a_model_round_trips_through_json(tmp_path):
    rows, labels = _training_set()
    scorer = DuplicateScorer.fit(rows, labels)
    path = tmp_path / "model.json"
    scorer.save(path)

    restored = DuplicateScorer.load(path)
    probe = [1.0, 0.9, 0.9, 0.7, 0.5, 0.0, 0.0]
    assert abs(restored.probability(probe) - scorer.probability(probe)) < 1e-9


def test_a_model_fitted_on_different_features_is_refused(tmp_path):
    """Scoring it anyway would multiply the wrong weight by the wrong signal."""
    rows, labels = _training_set()
    scorer = DuplicateScorer.fit(rows, labels)
    raw = scorer.to_dict()
    raw["feature_names"] = ["something", "else"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="different features"):
        DuplicateScorer.load(path)


def test_a_model_from_a_future_format_is_refused():
    with pytest.raises(ValueError, match="format"):
        DuplicateScorer.from_dict({"format": 99})


# -- clustering ----------------------------------------------------------------------


def test_the_canonical_member_is_the_best_report_not_the_loudest():
    sparse = Member(number=5, created_at="2026-01-01", facts=IssueFacts())
    complete = Member(
        number=9,
        created_at="2026-02-01",
        facts=normalize("t", UPLOAD_HANG + "\nSteps:\n1. upload\n2. wait\n"),
    )
    cluster = Cluster(id="C-1", members={5: sparse, 9: complete})
    assert cluster.canonical == 9
    assert completeness(complete.facts) > completeness(sparse.facts)


def test_a_closed_issue_does_not_become_canonical_over_an_open_one():
    facts = normalize("t", UPLOAD_HANG)
    closed = Member(number=1, created_at="2026-01-01", open=False, facts=facts)
    still_open = Member(number=2, created_at="2026-03-01", open=True, facts=facts)
    assert Cluster(id="C", members={1: closed, 2: still_open}).canonical == 2


def test_an_arrival_joins_an_existing_cluster():
    index = ClusterIndex(repo="acme/widgets")
    first = index.join(Member(number=1), to=None)
    second = index.join(Member(number=2), to=1)
    assert first.id == second.id
    assert second.numbers == [1, 2]


def test_an_arrival_never_merges_two_existing_clusters():
    """Re-clustering on arrival would let today's issue rewrite last month's groupings."""
    index = ClusterIndex()
    index.join(Member(number=1), to=2)   # cluster A: {1, 2}
    index.join(Member(number=3), to=4)   # cluster B: {3, 4}
    assert index.cluster_for(1).id != index.cluster_for(3).id

    index.join(Member(number=5), to=1)
    assert index.cluster_for(5).id == index.cluster_for(1).id
    assert index.cluster_for(3).numbers == [3, 4]
    assert len({c.id for c in index.clusters.values()}) == 2


def test_placing_an_issue_twice_is_idempotent():
    index = ClusterIndex()
    a = index.join(Member(number=1), to=None)
    b = index.join(Member(number=1), to=99)
    assert a.id == b.id
    assert 99 not in index.of_issue


def test_the_cluster_map_is_shaped_for_the_ari_metric():
    index = ClusterIndex(repo="acme/widgets")
    index.join(Member(number=1), to=2)
    assert index.as_map()["acme/widgets#1"] == index.as_map()["acme/widgets#2"]


# -- the funnel ----------------------------------------------------------------------


@pytest.fixture
def scorer():
    rows, labels = _training_set()
    return DuplicateScorer.fit(rows, labels)


def test_the_funnel_links_a_genuine_duplicate_and_clusters_it(scorer):
    target = view(2, "Upload never times out", UPLOAD_HANG_AGAIN)
    corpus = [view(1, "Uploads hang forever", UPLOAD_HANG), view(3, "API returns 500", API_500)]
    index = ClusterIndex(repo="acme/widgets")

    result = run_funnel(target, corpus, scorer, clusters=index)
    assert result.best.other == 1
    assert result.best.probability >= LINK_THRESHOLD
    assert result.decision == "link"
    assert index.cluster_for(2).id == index.cluster_for(1).id


def test_the_funnel_leaves_an_unrelated_issue_alone(scorer):
    target = view(3, "API returns 500 on empty payload", API_500)
    corpus = [view(1, "Uploads hang forever", UPLOAD_HANG)]
    index = ClusterIndex()

    result = run_funnel(target, corpus, scorer, clusters=index)
    assert result.decision == "none"
    assert index.cluster_for(3) is None


def test_an_unfitted_scorer_links_nothing():
    target = view(2, "Upload never times out", UPLOAD_HANG_AGAIN)
    result = run_funnel(target, [view(1, "Uploads hang", UPLOAD_HANG)], DuplicateScorer())
    assert result.decision == "none"


def test_scoring_is_ordered_and_symmetric_in_the_pair(scorer):
    a = view(1, "Uploads hang forever", UPLOAD_HANG)
    b = view(2, "Upload never times out", UPLOAD_HANG_AGAIN)
    forward = score_pairs(a, [b], scorer)[0].probability
    backward = score_pairs(b, [a], scorer)[0].probability
    assert abs(forward - backward) < 1e-9
