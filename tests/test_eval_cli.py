"""End-to-end: a mine on disk -> build -> freeze -> verify -> score."""

import json
from pathlib import Path

import pytest

from patchwork.eval.cli import run
from patchwork.eval.corpus import load_issues, load_pairs, write_jsonl
from patchwork.eval.github import FixtureTransport, GitHub
from patchwork.eval.mine import mine_fix_links, mine_issues

FIXTURES = Path(__file__).parent / "fixtures" / "gh"
REPO = "acme/widgets"


@pytest.fixture
def corpus(tmp_path):
    """A mined corpus directory, as `patchwork-eval mine` would leave it."""
    github = GitHub(FixtureTransport(FIXTURES))
    links = mine_fix_links(github, REPO)
    issues = list(mine_issues(github, REPO, fix_links=links))

    directory = tmp_path / "corpus"
    write_jsonl(directory / "mined.jsonl", issues)
    (directory / "sources.json").write_text(
        json.dumps({REPO: "a3f19c7b2d4e5f60718293a4b5c6d7e8f9012345"})
    )
    return directory


def test_build_freeze_and_verify(corpus, capsys):
    assert run(["build", "--corpus", str(corpus), "--target", "20"]) == 0
    capsys.readouterr()

    issues = load_issues(corpus / "issues.jsonl")
    pairs = load_pairs(corpus / "pairs.jsonl")
    assert {i.number for i in issues} == {101, 103, 105, 107, 108}
    assert all(i.component and i.fix_files for i in issues)
    assert {i.split for i in issues} <= {"dev", "test"}

    # 102 and 104 are the duplicates, and neither has a fixing PR, so no positive pair
    # survives sampling -- the build says so rather than reporting a silent zero.
    assert all(p.label is False for p in pairs)

    assert run(["freeze", "--corpus", str(corpus), "--name", "m1-test"]) == 0
    capsys.readouterr()
    assert run(["verify", "--corpus", str(corpus)]) == 0

    (corpus / "issues.jsonl").write_text("")
    assert run(["verify", "--corpus", str(corpus)]) == 1


def test_build_keeps_duplicate_pairs_when_the_issues_qualify(corpus, capsys):
    assert run(["build", "--corpus", str(corpus), "--target", "20", "--allow-unfixed"]) == 0
    capsys.readouterr()
    pairs = load_pairs(corpus / "pairs.jsonl")
    positives = {(p.a, p.b) for p in pairs if p.label}
    assert positives == {(101, 102), (103, 104)}
    assert any(not p.label for p in pairs)


def _predictions(corpus, **over):
    issues = load_issues(corpus / "issues.jsonl")
    base = {
        "routing": {i.key: [i.component] for i in issues},
        "localization": {i.key: list(i.fix_files) for i in issues},
        "dedup_scores": {"101|102": 0.97, "103|104": 0.95},
        "clusters": {f"{REPO}#101": "c1", f"{REPO}#102": "c1",
                     f"{REPO}#103": "c2", f"{REPO}#104": "c2"},
        "grounding": [True, True, True],
        "cost": {"p95_tool_calls": 22, "p95_tokens": 70000, "p95_seconds": 41},
    }
    base.update(over)
    path = corpus / "predictions.json"
    path.write_text(json.dumps(base))
    return path


def test_a_perfect_oracle_clears_every_gate(corpus, capsys):
    run(["build", "--corpus", str(corpus), "--target", "20", "--allow-unfixed"])
    capsys.readouterr()
    predictions = _predictions(corpus)

    code = run(["score", "--corpus", str(corpus), "--predictions", str(predictions),
                "--split", "all", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["blocked"] is False
    assert report["metrics"]["routing"]["macro_f1"] == 1.0
    assert report["metrics"]["localization"]["recall_at_5"] == 1.0
    assert report["metrics"]["dedup"]["precision"] == 1.0
    assert report["metrics"]["dedup"]["ari"] == 1.0


def test_a_fabricated_citation_fails_the_run(corpus, capsys):
    run(["build", "--corpus", str(corpus), "--target", "20", "--allow-unfixed"])
    capsys.readouterr()
    predictions = _predictions(corpus, grounding=[True, False, True])

    code = run(["score", "--corpus", str(corpus), "--predictions", str(predictions),
                "--split", "all", "--json"])
    assert code == 1
    assert json.loads(capsys.readouterr().out)["blocked"] is True


def test_linking_a_hard_negative_fails_the_precision_gate(corpus, capsys):
    run(["build", "--corpus", str(corpus), "--target", "20", "--allow-unfixed"])
    capsys.readouterr()
    negative = next(p for p in load_pairs(corpus / "pairs.jsonl") if not p.label)
    predictions = _predictions(
        corpus,
        dedup_scores={"101|102": 0.97, "103|104": 0.95, f"{negative.a}|{negative.b}": 0.99},
    )

    code = run(["score", "--corpus", str(corpus), "--predictions", str(predictions),
                "--split", "all", "--json"])
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"]["dedup"]["precision"] < 0.95


def test_scoring_defaults_to_the_test_split(corpus, capsys):
    run(["build", "--corpus", str(corpus), "--target", "20", "--allow-unfixed"])
    capsys.readouterr()
    predictions = _predictions(corpus)

    run(["score", "--corpus", str(corpus), "--predictions", str(predictions), "--json"])
    scored = json.loads(capsys.readouterr().out)["metrics"]
    issues = load_issues(corpus / "issues.jsonl")
    expected = sum(1 for i in issues if i.split == "test" and i.component)
    assert scored["routing"]["n"] == expected
    assert scored["corpus"]["split"] == "test"


def test_build_refuses_an_empty_mine(tmp_path):
    empty = tmp_path / "empty"
    write_jsonl(empty / "mined.jsonl", [])
    assert run(["build", "--corpus", str(empty)]) == 2


def test_a_dimension_with_no_predictions_is_missing_not_zero(corpus, capsys):
    """A retrieval-only milestone predicts no duplicates; reporting precision 0.0 and a
    hard-block FAIL would dress an unattempted dimension as a measured failure."""
    run(["build", "--corpus", str(corpus), "--target", "20", "--allow-unfixed"])
    capsys.readouterr()
    issues = load_issues(corpus / "issues.jsonl")
    path = corpus / "retrieval_only.json"
    path.write_text(
        json.dumps({"localization": {i.key: list(i.fix_files) for i in issues}})
    )

    run(["score", "--corpus", str(corpus), "--predictions", str(path), "--split", "all"])
    out = capsys.readouterr().out
    report = json.loads(out[: out.index("\n\nmetric")])

    assert "dedup" not in report
    assert "routing" not in report
    assert report["localization"]["recall_at_5"] == 1.0
    assert "dedup.precision           -" in out
    assert "----" in out
