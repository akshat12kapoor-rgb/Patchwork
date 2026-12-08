from patchwork.eval.corpus import EvalIssue
from patchwork.eval.negatives import build_hard_negatives
from patchwork.eval.sample import assign_splits, describe, stratified_sample


def issue(number, component, quality="rich", fix=True, title="upload retry timeout hang"):
    return EvalIssue(
        repo="acme/widgets",
        number=number,
        title=title,
        body=title * 3,
        created_at="",
        closed_at=None,
        component=component,
        quality=quality,
        fix_files=["src/x.py"] if fix else [],
    )


def population():
    issues = []
    n = 100
    for component in ("upload", "api", "core"):
        for quality in ("rich", "partial", "sparse"):
            for _ in range(20):
                n += 1
                issues.append(issue(n, component, quality))
    return issues


def test_sampling_is_deterministic():
    pop = population()
    first = [i.number for i in stratified_sample(pop, target=60)]
    second = [i.number for i in stratified_sample(pop, target=60)]
    assert first == second


def test_a_different_salt_selects_a_different_corpus():
    pop = population()
    a = [i.number for i in stratified_sample(pop, target=60, salt="one")]
    b = [i.number for i in stratified_sample(pop, target=60, salt="two")]
    assert a != b


def test_sparse_issues_are_kept_because_those_are_what_triage_is_for():
    chosen = stratified_sample(population(), target=90)
    quality = describe(chosen)["quality"]
    assert quality.get("sparse", 0) > 0
    assert quality.get("rich", 0) > 0


def test_every_component_is_represented():
    chosen = stratified_sample(population(), target=90)
    assert set(describe(chosen)["component"]) == {"upload", "api", "core"}


def test_issues_without_a_fixing_pr_are_excluded_by_default():
    pop = [issue(1, "upload", fix=True), issue(2, "upload", fix=False)]
    assert [i.number for i in stratified_sample(pop, target=10)] == [1]
    assert len(stratified_sample(pop, target=10, require_fix_files=False)) == 2


def test_an_unlabelled_issue_stays_for_localization_but_not_for_routing():
    """§10: no derivable component means excluded from the routing metric, not dropped.

    pydantic labels bugs "bug V2"; requiring a component here discarded most of a real
    repo's corpus, including every issue with a perfectly good fix-PR file label.
    """
    kept = stratified_sample([issue(1, None, fix=True)], target=10)
    assert [i.number for i in kept] == [1]
    assert kept[0].component is None


def test_an_issue_that_can_score_nothing_is_dropped():
    assert stratified_sample([issue(1, None, fix=False)], target=10) == []


def test_the_target_size_is_a_ceiling_not_a_promise():
    assert len(stratified_sample(population(), target=1000)) == 180
    assert len(stratified_sample(population(), target=40)) == 40


def test_splits_are_stable_and_roughly_proportioned():
    chosen = stratified_sample(population(), target=180)
    assign_splits(chosen, dev_share=0.3)
    counts = describe(chosen)["split"]
    assert 0.15 < counts["dev"] / len(chosen) < 0.45

    before = {i.key: i.split for i in chosen}
    assign_splits(chosen, dev_share=0.3)
    assert {i.key: i.split for i in chosen} == before


# -- hard negatives -----------------------------------------------------------------


def test_hard_negatives_share_a_component_and_never_duplicate_a_positive():
    from patchwork.eval.corpus import DupPair

    issues = [
        issue(1, "upload", title="upload retry timeout hang wifi"),
        issue(2, "upload", title="upload retry timeout stalls wifi"),
        issue(3, "upload", title="upload retry timeout never fires wifi"),
        issue(4, "api", title="handler rejects empty payload validation"),
        issue(5, "api", title="handler crashes empty payload validation"),
    ]
    positives = [DupPair("acme/widgets", 1, 2, True, "maintainer")]

    negatives = build_hard_negatives(issues, positives, per_component=10, min_shared=2)
    assert negatives
    assert all(n.label is False for n in negatives)
    assert (1, 2) not in {(n.a, n.b) for n in negatives}

    components = {i.number: i.component for i in issues}
    assert all(components[n.a] == components[n.b] for n in negatives)


def test_unrelated_issues_are_not_offered_as_hard_negatives():
    issues = [
        issue(1, "upload", title="upload retry timeout"),
        issue(2, "upload", title="progress bar renders offscreen"),
    ]
    assert build_hard_negatives(issues, [], min_shared=2) == []


def test_issues_already_marked_duplicate_are_not_negative_candidates():
    dup = issue(2, "upload", title="upload retry timeout hang")
    dup.duplicate_of = 1
    issues = [issue(1, "upload", title="upload retry timeout hang"), dup]
    assert build_hard_negatives(issues, [], min_shared=2) == []


def test_a_pair_closed_by_one_pr_is_never_labelled_a_hard_negative():
    """Regression from mining pydantic/pydantic.

    #8998 and #13207 were both closed by PR #13459. The PR was too broad to accept them
    as duplicates, and the negative generator then paired them as a confident negative.
    A doubtful pair has to be excluded, not inverted.
    """
    from patchwork.eval.corpus import FixLink
    from patchwork.eval.mine import co_fixed_pairs

    link = FixLink(pr_number=13459, merge_commit_sha="x", source="closing_keyword",
                   files=[f"pydantic/f{i}.py" for i in range(8)])
    a = issue(8998, "pep747", title="cannot use None as a type argument in validators")
    b = issue(13207, "pep747", title="cannot use None as type argument for validators")
    a.fix_links = [link]
    b.fix_links = [link]

    assert co_fixed_pairs([a, b], max_files=3) == []  # too broad to be a positive
    doubtful = co_fixed_pairs([a, b], max_files=10**9)
    assert len(doubtful) == 1

    assert build_hard_negatives([a, b], [], min_shared=2)  # would be paired ...
    assert build_hard_negatives([a, b], doubtful, min_shared=2) == []  # ... but is not


def test_confirmed_positives_are_still_excluded_from_negatives():
    from patchwork.eval.corpus import DupPair

    a = issue(1, "upload", title="upload retry timeout hang")
    b = issue(2, "upload", title="upload retry timeout hangs")
    positives = [DupPair("acme/widgets", 1, 2, True, "maintainer")]
    assert build_hard_negatives([a, b], positives, min_shared=2) == []


# -- splitting by cluster ------------------------------------------------------------


def test_a_duplicate_cluster_is_never_split_across_dev_and_test():
    """Regression: splitting per issue discarded 84 of 195 labelled pairs on a real
    corpus, because a pair whose endpoints straddle the boundary belongs to neither."""
    from patchwork.eval.corpus import DupPair

    pop = population()
    pairs = [
        DupPair("acme/widgets", pop[0].number, pop[1].number, True, "maintainer"),
        DupPair("acme/widgets", pop[1].number, pop[2].number, True, "maintainer"),
        DupPair("acme/widgets", pop[5].number, pop[6].number, True, "maintainer"),
    ]
    assign_splits(pop, dev_share=0.5, pairs=pairs)
    by_number = {i.number: i for i in pop}

    for pair in pairs:
        assert by_number[pair.a].split == by_number[pair.b].split


def test_transitive_cluster_members_all_land_together():
    from patchwork.eval.corpus import DupPair

    pop = population()
    chain = [
        DupPair("acme/widgets", pop[0].number, pop[1].number, True, "maintainer"),
        DupPair("acme/widgets", pop[1].number, pop[2].number, True, "maintainer"),
        DupPair("acme/widgets", pop[2].number, pop[3].number, True, "maintainer"),
    ]
    assign_splits(pop, dev_share=0.5, pairs=chain)
    assert len({pop[i].split for i in range(4)}) == 1


def test_a_negative_pair_does_not_bind_two_issues_to_one_split():
    from patchwork.eval.corpus import DupPair

    pop = population()
    negatives = [DupPair("acme/widgets", pop[0].number, pop[1].number, False, "hard_negative")]
    assign_splits(pop, dev_share=0.5, pairs=negatives)
    # Nothing to preserve: these are not the same issue, so they may land either side.
    assert {pop[0].split, pop[1].split} <= {"dev", "test"}


def test_splitting_without_pairs_still_works_and_stays_stable():
    pop = population()
    assign_splits(pop, dev_share=0.3)
    first = {i.key: i.split for i in pop}
    assign_splits(pop, dev_share=0.3)
    assert {i.key: i.split for i in pop} == first
