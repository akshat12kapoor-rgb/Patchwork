from patchwork.eval import metrics

# -- routing ------------------------------------------------------------------------


def test_macro_f1_punishes_ignoring_a_small_component():
    gold = {f"a#{i}": "core" for i in range(9)} | {"a#9": "upload"}
    always_core = dict.fromkeys(gold, "core")

    score, per_class = metrics.macro_f1(gold, always_core)
    # 90% of issues right, but the component it never predicts scores zero.
    assert per_class["upload"] == 0.0
    assert score < 0.55


def test_top3_credits_a_near_miss_that_top1_does_not():
    gold = {"a#1": "upload"}
    ranked = {"a#1": ["api", "core", "upload"]}
    result = metrics.routing_metrics(gold, ranked)
    assert result["top1"] == 0.0
    assert result["top3"] == 1.0


def test_declining_to_answer_is_not_scored_as_a_wrong_component():
    gold = {"a#1": "upload", "a#2": "api"}
    ranked = {"a#1": ["upload"], "a#2": []}
    result = metrics.routing_metrics(gold, ranked)
    assert result["per_class_f1"]["upload"] == 1.0
    assert result["per_class_f1"]["api"] == 0.0


# -- localization -------------------------------------------------------------------


def test_recall_at_k_is_per_issue_so_one_sprawling_fix_cannot_dominate():
    gold = {"a#1": ["x.py"], "a#2": [f"f{i}.py" for i in range(10)]}
    ranked = {"a#1": ["x.py"], "a#2": ["f0.py"]}
    result = metrics.localization_metrics(gold, ranked, ks=(5,))
    assert result["recall_at_5"] == round((1.0 + 0.1) / 2, 4)


def test_mrr_rewards_putting_the_right_file_first():
    assert metrics.reciprocal_rank(["b.py"], ["b.py", "c.py"]) == 1.0
    assert metrics.reciprocal_rank(["b.py"], ["a.py", "b.py"]) == 0.5
    assert metrics.reciprocal_rank(["b.py"], ["a.py", "c.py"]) == 0.0


def test_issues_with_no_fix_files_are_excluded_not_scored_as_zero():
    gold = {"a#1": ["x.py"], "a#2": []}
    result = metrics.localization_metrics(gold, {"a#1": ["x.py"]}, ks=(1,))
    assert result["n"] == 1
    assert result["recall_at_1"] == 1.0


# -- duplicates ---------------------------------------------------------------------


GOLD_PAIRS = {(1, 2): True, (3, 4): True, (5, 6): False, (7, 8): False}


def test_dedup_metrics_count_both_kinds_of_mistake():
    scores = {(1, 2): 0.99, (3, 4): 0.40, (5, 6): 0.97, (7, 8): 0.10}
    result = metrics.dedup_metrics(GOLD_PAIRS, scores, threshold=0.90)
    assert result["counts"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5


def test_pair_order_does_not_change_the_score():
    scores = {(2, 1): 0.99}
    assert metrics.dedup_metrics({(1, 2): True}, scores, threshold=0.9)["recall"] == 1.0


def test_threshold_search_reports_the_best_recall_that_still_clears_precision():
    gold = {(1, 2): True, (3, 4): True, (5, 6): False}
    scores = {(1, 2): 0.99, (3, 4): 0.80, (5, 6): 0.70}
    threshold, result = metrics.threshold_for_precision(gold, scores, target_precision=0.95)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert 0.70 < threshold <= 0.80


def test_precision_gate_can_be_unreachable_and_says_so():
    gold = {(1, 2): False}
    scores = {(1, 2): 1.0}
    _, result = metrics.threshold_for_precision(gold, scores, target_precision=0.95)
    assert result["recall"] == 0.0


def test_ari_does_not_reward_shattering_every_issue_into_its_own_cluster():
    gold = {"a": "c1", "b": "c1", "c": "c2", "d": "c2"}
    shattered = {"a": "1", "b": "2", "c": "3", "d": "4"}
    perfect = {"a": "x", "b": "x", "c": "y", "d": "y"}
    assert metrics.adjusted_rand_index(gold, perfect) == 1.0
    assert metrics.adjusted_rand_index(gold, shattered) <= 0.0


def test_ari_ignores_cluster_naming():
    gold = {"a": "c1", "b": "c1", "c": "c2"}
    renamed = {"a": "zzz", "b": "zzz", "c": "aaa"}
    assert metrics.adjusted_rand_index(gold, renamed) == 1.0


# -- grounding ----------------------------------------------------------------------


def test_grounding_rate_is_one_when_nothing_was_cited():
    assert metrics.grounding_rate([])["rate"] == 1.0


def test_a_single_fabricated_citation_drops_the_rate_below_the_gate():
    result = metrics.grounding_rate([True] * 99 + [False])
    assert result["failures"] == 1
    assert result["rate"] < 1.0


# -- gates --------------------------------------------------------------------------


def _report(**over):
    base = {
        "routing": {"macro_f1": 0.80, "top3": 0.94},
        "localization": {"recall_at_5": 0.66, "mrr": 0.50},
        "dedup": {"precision": 0.96, "recall": 0.61, "ari": 0.56},
        "grounding": {"rate": 1.0},
        "cost": {"p95_tool_calls": 30, "p95_tokens": 90000, "p95_seconds": 60},
    }
    for dotted, value in over.items():
        section, metric = dotted.split("__")
        base[section][metric] = value
    return base


def test_a_clean_report_passes_every_gate():
    card = metrics.evaluate_gates(_report())
    assert not card.blocked


def test_duplicate_precision_below_the_gate_blocks_the_release():
    card = metrics.evaluate_gates(_report(dedup__precision=0.94))
    assert card.blocked
    failed = [r.gate.metric for r in card.results if r.status == "fail"]
    assert failed == ["dedup.precision"]


def test_one_fabricated_citation_blocks_the_release():
    card = metrics.evaluate_gates(_report(grounding__rate=0.99))
    assert card.blocked


def test_a_regression_inside_tolerance_passes_and_beyond_it_fails():
    baseline = _report()
    assert not metrics.evaluate_gates(_report(routing__macro_f1=0.79), baseline).blocked
    assert metrics.evaluate_gates(_report(routing__macro_f1=0.77), baseline).blocked


def test_slower_and_chattier_runs_trip_the_cost_gate():
    baseline = _report()
    assert metrics.evaluate_gates(_report(cost__p95_tool_calls=39), baseline).blocked


def test_report_only_metrics_never_block():
    card = metrics.evaluate_gates(_report(dedup__recall=0.01))
    assert not card.blocked
    assert any(r.status == "noted" for r in card.results)


def test_a_missing_metric_is_reported_rather_than_assumed_passing():
    report = _report()
    del report["dedup"]["precision"]
    card = metrics.evaluate_gates(report)
    statuses = {r.gate.metric: r.status for r in card.results}
    assert statuses["dedup.precision"] == "missing"


def test_render_names_the_blocking_gate():
    text = metrics.render(metrics.evaluate_gates(_report(dedup__precision=0.5)))
    assert "BLOCKED" in text
    assert "dedup.precision" in text


# -- how the operating point is chosen -----------------------------------------------


def _separable():
    """Negatives up to 0.60, positives from 0.62. The gap is where a threshold belongs."""
    gold, scores = {}, {}
    for i, s in enumerate([0.10, 0.30, 0.50, 0.60]):
        gold[(1, i)] = False
        scores[(1, i)] = s
    for i, s in enumerate([0.62, 0.80, 0.95], start=10):
        gold[(1, i)] = True
        scores[(1, i)] = s
    return gold, scores


def test_the_margin_estimator_sits_in_the_gap_between_the_classes():
    """The recall-maximizing threshold lands on an observed score, so a new pair just
    either side of it flips the decision. The margin choice sits in the gap.

    Note it can be above or below the recall choice depending on how the scores are
    spaced -- the property that holds is distance from the nearest observed score, not
    direction.
    """
    gold, scores = _separable()
    fragile, _ = metrics.threshold_for_precision(gold, scores, prefer="recall")
    robust, _ = metrics.threshold_for_precision(gold, scores, prefer="margin")
    observed = set(scores.values())

    assert 0.60 < robust < 0.62  # strictly inside the gap
    nearest = lambda t: min(abs(t - s) for s in observed)  # noqa: E731
    assert nearest(robust) > nearest(fragile)


def test_both_estimators_clear_the_gate_they_were_asked_for():
    gold, scores = _separable()
    for mode in ("recall", "margin"):
        _, result = metrics.threshold_for_precision(
            gold, scores, target_precision=0.95, prefer=mode
        )
        assert result["precision"] >= 0.95


def test_margin_does_not_trade_away_recall_that_was_already_safe():
    gold, scores = _separable()
    _, fragile = metrics.threshold_for_precision(gold, scores, prefer="recall")
    _, robust = metrics.threshold_for_precision(gold, scores, prefer="margin")
    assert robust["recall"] == fragile["recall"]


def test_an_unreachable_gate_returns_a_threshold_that_links_nothing():
    gold = {(1, 2): False}
    _, result = metrics.threshold_for_precision(gold, {(1, 2): 1.0}, target_precision=0.95)
    assert result["recall"] == 0.0
