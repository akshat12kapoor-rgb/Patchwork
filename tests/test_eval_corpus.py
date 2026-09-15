import json

import pytest

from patchwork.eval.corpus import (
    DupPair,
    EvalIssue,
    FixLink,
    cluster_map,
    freeze,
    load_issues,
    load_pairs,
    verify,
    write_jsonl,
)


def make_issue(number=101, **over):
    defaults = dict(
        repo="acme/widgets",
        number=number,
        title="Uploads hang",
        body="body",
        created_at="2026-01-15T09:00:00Z",
        closed_at="2026-02-10T09:00:00Z",
        raw_labels=["bug", "area/upload"],
        component="upload",
        fix_files=["src/upload/retry.py"],
        fix_links=[FixLink(pr_number=201, merge_commit_sha="aaa", source="closing_keyword",
                           files=["src/upload/retry.py"])],
    )
    return EvalIssue(**{**defaults, **over})


def test_issues_survive_a_round_trip_including_nested_fix_links(tmp_path):
    path = tmp_path / "issues.jsonl"
    write_jsonl(path, [make_issue(), make_issue(102, duplicate_of=101)])

    restored = load_issues(path)
    assert [i.number for i in restored] == [101, 102]
    assert restored[0].fix_links[0].pr_number == 201
    assert isinstance(restored[0].fix_links[0], FixLink)
    assert restored[1].duplicate_of == 101


def test_freeze_records_pins_counts_and_checksums(tmp_path):
    write_jsonl(tmp_path / "issues.jsonl", [make_issue()])
    write_jsonl(tmp_path / "pairs.jsonl", [DupPair("acme/widgets", 101, 102, True, "maintainer")])

    manifest = freeze(tmp_path, name="m1-v1", repos={"acme/widgets": "a3f19c"})
    assert manifest["files"]["issues.jsonl"]["records"] == 1
    assert manifest["repos"]["acme/widgets"] == "a3f19c"
    assert verify(tmp_path) == []


def test_verify_catches_a_corpus_edited_after_freezing(tmp_path):
    write_jsonl(tmp_path / "issues.jsonl", [make_issue()])
    freeze(tmp_path, name="m1-v1", repos={"acme/widgets": "a3f19c"})

    write_jsonl(tmp_path / "issues.jsonl", [make_issue(component="api")])
    problems = verify(tmp_path)
    assert any("checksum changed" in p for p in problems)


def test_verify_rejects_a_corpus_pinned_to_no_commit(tmp_path):
    # A localization label means nothing without the snapshot it was measured against.
    write_jsonl(tmp_path / "issues.jsonl", [make_issue()])
    freeze(tmp_path, name="m1-v1", repos={"acme/widgets": ""})
    assert any("pinned to no commit" in p for p in verify(tmp_path))


def test_verify_on_an_unfrozen_directory_says_so(tmp_path):
    assert verify(tmp_path) == ["manifest.json is missing; this corpus was never frozen"]


def test_verify_rejects_a_corpus_written_by_a_future_format(tmp_path):
    write_jsonl(tmp_path / "issues.jsonl", [make_issue()])
    freeze(tmp_path, name="m1-v1", repos={"acme/widgets": "a3f19c"})
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format"] = 99
    manifest_path.write_text(json.dumps(manifest))
    assert any("format 99" in p for p in verify(tmp_path))


def test_transitive_duplicates_land_in_one_cluster():
    pairs = [
        DupPair("r", 1, 2, True, "maintainer"),
        DupPair("r", 2, 3, True, "maintainer"),
        DupPair("r", 8, 9, False, "hard_negative"),
    ]
    clusters = cluster_map(pairs)
    assert clusters["r#1"] == clusters["r#2"] == clusters["r#3"]
    assert "r#8" not in clusters  # negatives do not create clusters


@pytest.mark.parametrize("loader", [load_issues, load_pairs])
def test_loaders_tolerate_blank_lines(tmp_path, loader):
    path = tmp_path / "f.jsonl"
    record = (
        make_issue().to_json() if loader is load_issues
        else DupPair("r", 1, 2, True, "maintainer").to_json()
    )
    path.write_text(json.dumps(record) + "\n\n")
    assert len(loader(path)) == 1
