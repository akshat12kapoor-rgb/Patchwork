from pathlib import Path

import pytest

from patchwork.eval.corpus import cluster_map
from patchwork.eval.github import FixtureTransport, GitHub
from patchwork.eval.mine import (
    assess_quality,
    extract_closing_refs,
    extract_duplicate_of,
    is_fix_evidence,
    mine_fix_links,
    mine_issues,
    positive_pairs,
)

FIXTURES = Path(__file__).parent / "fixtures" / "gh"
REPO = "acme/widgets"


@pytest.fixture
def github():
    return GitHub(FixtureTransport(FIXTURES))


# -- closing keywords ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["Fixes #12", "fixed #12", "Closes #12", "closed: #12", "Resolves #12", "resolve #12"],
)
def test_every_github_closing_keyword_is_recognized(text):
    assert extract_closing_refs(text, REPO) == {12}


def test_full_url_references_count_for_the_same_repo():
    assert extract_closing_refs(f"Fixes https://github.com/{REPO}/issues/12", REPO) == {12}


def test_cross_repo_references_are_dropped():
    # Otherwise a fork's PR silently attaches its file list to our issue number.
    assert extract_closing_refs("Fixes https://github.com/other/repo/issues/12", REPO) == set()


def test_a_bare_mention_is_not_a_fix():
    assert extract_closing_refs("Related to #12, see also #13", REPO) == set()


# -- evidence filtering -------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_upload.py",
        "src/__tests__/upload.js",
        "pkg/retry_test.go",
        "web/upload.spec.ts",
        "CHANGELOG.md",
        "poetry.lock",
        "docs/api.md",
        ".github/workflows/ci.yml",
        "vendor/lib/x.c",
    ],
)
def test_noise_paths_are_not_localization_evidence(path):
    assert is_fix_evidence(path, "modified") is False


@pytest.mark.parametrize("path", ["src/upload/retry.py", "pkg/runtime/loop.go", "lib/api.rb"])
def test_source_files_are_evidence(path):
    assert is_fix_evidence(path, "modified") is True


def test_deleted_files_are_not_evidence():
    assert is_fix_evidence("src/upload/retry.py", "removed") is False


# -- quality ------------------------------------------------------------------------


def test_quality_tracks_how_much_the_reporter_gave_you():
    rich = (
        '```\nTraceback (most recent call last):\n  File "a.py", line 1\n```\nv2.4.1\n'
        + "x" * 500
    )
    assert assess_quality(rich) == "rich"
    assert assess_quality("Broken on v2.4.1") == "partial"
    assert assess_quality("doesnt work") == "sparse"


# -- mining -------------------------------------------------------------------------


def test_fix_links_come_only_from_merged_prs_with_closing_keywords(github):
    links = mine_fix_links(github, REPO)
    assert set(links) == {101, 103, 105, 107, 108}
    assert 999 not in links  # cross-repo reference in PR 208


def test_fix_files_exclude_tests_changelogs_and_lockfiles(github):
    links = mine_fix_links(github, REPO)
    assert links[101].files == ["src/upload/retry.py", "src/upload/session.py"]
    assert links[103].files == ["src/api/handlers.py"]
    assert links[105].files == ["src/core/config.py"]


def test_an_unmerged_pr_does_not_claim_the_issue(github):
    # PR 207 says "Fixes #105" but was never merged; 203 is the real fix.
    assert mine_fix_links(github, REPO)[105].pr_number == 203


def test_mined_issues_carry_component_files_and_quality(github):
    links = mine_fix_links(github, REPO)
    issues = {i.number: i for i in mine_issues(github, REPO, fix_links=links)}

    assert issues[101].component == "upload"
    assert issues[101].fix_files == ["src/upload/retry.py", "src/upload/session.py"]
    assert issues[101].quality == "rich"
    assert issues[106].component is None  # documentation is not a component
    assert issues[106].fix_files == []


def test_duplicates_are_found_from_timeline_events_and_from_comments(github):
    links = mine_fix_links(github, REPO)
    issues = {i.number: i for i in mine_issues(github, REPO, fix_links=links)}
    assert issues[102].duplicate_of == 101  # marked_as_duplicate event
    assert issues[104].duplicate_of == 103  # "duplicate of #103" in a comment
    assert issues[105].duplicate_of is None


def test_duplicate_pairs_are_ordered_and_clustered(github):
    links = mine_fix_links(github, REPO)
    issues = list(mine_issues(github, REPO, fix_links=links))
    pairs = positive_pairs(issues)

    assert {(p.a, p.b) for p in pairs} == {(101, 102), (103, 104)}
    assert all(p.label for p in pairs)

    clusters = cluster_map(pairs)
    assert clusters[f"{REPO}#101"] == clusters[f"{REPO}#102"]
    assert clusters[f"{REPO}#101"] != clusters[f"{REPO}#103"]


def test_a_dangling_duplicate_reference_is_dropped(github):
    from patchwork.eval.corpus import EvalIssue

    orphan = EvalIssue(repo=REPO, number=900, title="t", body="b", created_at="", closed_at=None,
                       duplicate_of=12345)
    assert positive_pairs([orphan]) == []


def test_timeline_mining_can_be_skipped_to_save_a_request_per_issue(github):
    links = mine_fix_links(github, REPO)
    before = github.transport.requests
    issues = list(mine_issues(github, REPO, fix_links=links, with_timeline=False))
    assert github.transport.requests - before == 1
    assert all(i.duplicate_of is None for i in issues)


def test_state_reason_duplicate_falls_back_to_a_cross_reference():
    issue = {"state_reason": "duplicate"}
    timeline = [{"event": "cross-referenced", "source": {"issue": {"number": 77}}}]
    assert extract_duplicate_of(issue, timeline) == (77, "state_reason")


def test_a_cross_referenced_pull_request_is_not_the_canonical_issue():
    issue = {"state_reason": "duplicate"}
    timeline = [{"event": "cross-referenced",
                 "source": {"issue": {"number": 77, "pull_request": {}}}}]
    assert extract_duplicate_of(issue, timeline) is None


# -- regressions from mining pydantic/pydantic --------------------------------------


@pytest.mark.parametrize(
    "path",
    ["pyproject.toml", "pydantic-core/pyproject.toml", "Makefile", "setup.py",
     "package.json", "go.mod", "requirements-dev.txt", "Dockerfile"],
)
def test_build_manifests_are_not_localization_evidence(path):
    # A version bump in pyproject.toml is not where the bug was.
    assert is_fix_evidence(path, "modified") is False


def test_a_sprawling_fix_pr_is_not_used_as_a_localization_label(github):
    # A PR touching 30 files is a refactor; scoring recall@5 against it rewards breadth.
    assert 101 in mine_fix_links(github, REPO, max_fix_files=2)
    assert 101 not in mine_fix_links(github, REPO, max_fix_files=1)


def test_issues_closed_by_one_small_pr_are_offered_as_duplicates(github):
    from patchwork.eval.corpus import EvalIssue, FixLink
    from patchwork.eval.mine import co_fixed_pairs

    link = FixLink(pr_number=13672, merge_commit_sha="x", source="closing_keyword",
                   files=["pydantic/json_schema.py"])
    issues = [
        EvalIssue(repo=REPO, number=13017, title="a", body="", created_at="", closed_at=None,
                  fix_links=[link]),
        EvalIssue(repo=REPO, number=13089, title="b", body="", created_at="", closed_at=None,
                  fix_links=[link]),
    ]
    pairs = co_fixed_pairs(issues)
    assert [(p.a, p.b, p.label, p.source) for p in pairs] == [
        (13017, 13089, True, "co_fixed")
    ]


def test_a_broad_pr_closing_two_issues_is_not_evidence_of_duplication(github):
    from patchwork.eval.corpus import EvalIssue, FixLink
    from patchwork.eval.mine import co_fixed_pairs

    link = FixLink(pr_number=1, merge_commit_sha="x", source="closing_keyword",
                   files=[f"src/f{i}.py" for i in range(6)])
    issues = [
        EvalIssue(repo=REPO, number=n, title="t", body="", created_at="", closed_at=None,
                  fix_links=[link])
        for n in (1, 2)
    ]
    assert co_fixed_pairs(issues, max_files=3) == []


def test_limits_count_issues_and_merged_prs_not_raw_api_items(github):
    # --issue-limit 15 used to return 5 issues on a busy repo, because pull requests
    # come back on the issues endpoint and were consuming the budget.
    assert len(list(github.closed_issues(REPO, limit=3))) == 3
    merged = list(github.merged_pulls(REPO, limit=4))
    assert len(merged) == 4
    assert all(p["merged_at"] for p in merged)


def test_the_duplicate_search_pulls_in_the_canonical_it_points_at(github, monkeypatch):
    """A duplicate whose partner is outside the corpus yields no pair at all, so
    searching for duplicates without fetching what they duplicate finds nothing."""
    from patchwork.eval.mine import mine_duplicates

    searched = [
        {"number": 102, "title": "Upload retry never times out", "body": "same as the other",
         "labels": [{"name": "duplicate"}], "created_at": "", "closed_at": ""},
    ]
    monkeypatch.setattr(github, "search_duplicates", lambda repo, limit=200: iter(searched))
    monkeypatch.setattr(
        github, "issue",
        lambda repo, number: {"number": number, "title": "Uploads hang forever",
                              "body": "the original", "labels": [], "created_at": "",
                              "closed_at": ""},
    )

    mined = {i.number: i for i in mine_duplicates(github, REPO)}
    assert set(mined) == {101, 102}
    assert mined[102].duplicate_of == 101
    assert mined[101].duplicate_of is None


def test_a_duplicate_with_no_discoverable_canonical_is_skipped(github, monkeypatch):
    from patchwork.eval.mine import mine_duplicates

    monkeypatch.setattr(
        github, "search_duplicates",
        lambda repo, limit=200: iter([{"number": 105, "title": "t", "body": "b", "labels": []}]),
    )
    assert list(mine_duplicates(github, REPO)) == []
