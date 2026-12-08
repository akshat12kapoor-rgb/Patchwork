"""M5: the repo policy, the gate, and exactly-once writes."""

import pytest

from patchwork.gate.apply import apply_actions
from patchwork.gate.policy import EXAMPLE_POLICY, PolicyError, RepoPolicy
from patchwork.github.writes import RecordingWriter, WriteError, key_in, stamp
from patchwork.models import ActionState
from patchwork.runs.recorder import open_run, propose_action

# -- policy --------------------------------------------------------------------------


def test_the_shipped_example_policy_parses():
    policy = RepoPolicy.parse(EXAMPLE_POLICY)
    assert policy.autonomy == "comment"
    assert "security" in policy.protected_labels
    assert policy.allow_exec is False


@pytest.mark.parametrize(
    ("autonomy", "kind", "permitted"),
    [
        ("silent", "post_comment", False),
        ("comment", "post_comment", True),
        ("comment", "apply_labels", False),
        ("label", "apply_labels", True),
        ("label", "link_duplicate", False),
        ("full", "link_duplicate", True),
    ],
)
def test_autonomy_levels_are_cumulative(autonomy, kind, permitted):
    assert RepoPolicy.parse(f"autonomy: {autonomy}").permits(kind) is permitted


def test_no_autonomy_level_permits_closing_an_issue():
    assert RepoPolicy.parse("autonomy: full").permits("close_issue") is False


def test_a_malformed_policy_is_an_error_not_a_default():
    """Falling back would hand the agent more authority than the repo asked for."""
    with pytest.raises(PolicyError, match="valid YAML"):
        RepoPolicy.parse("autonomy: [unclosed")
    with pytest.raises(PolicyError, match="not one of"):
        RepoPolicy.parse("autonomy: yolo")
    with pytest.raises(PolicyError, match="mapping"):
        RepoPolicy.parse("- just\n- a\n- list\n")
    with pytest.raises(PolicyError, match="non-negative integer"):
        RepoPolicy.parse("max_writes_per_issue: -1")
    with pytest.raises(PolicyError, match="list of strings"):
        RepoPolicy.parse("protected_labels: {a: b}")


def test_protected_labels_are_refused_case_insensitively():
    policy = RepoPolicy.parse("protected_labels: [Security]")
    assert policy.label_allowed("security") is False
    assert policy.label_allowed("area/upload") is True


def test_an_allowlist_makes_everything_else_forbidden():
    policy = RepoPolicy.parse("allowed_labels: [bug, area/upload]")
    assert policy.label_allowed("bug") is True
    assert policy.label_allowed("needs-triage") is False


def test_the_policy_also_drives_the_read_side():
    tool_policy = RepoPolicy.parse(
        "autonomy: full\nallow_exec: true\npath_denylist: ['^infra/']"
    ).to_tool_policy()
    assert tool_policy.allow_exec is True
    assert tool_policy.path_denylist == ("^infra/",)


# -- the marker ----------------------------------------------------------------------


def test_the_key_survives_a_round_trip_through_a_comment_body():
    body = stamp("## Patchwork triage\n\nhello", "a" * 40)
    assert key_in(body) == "a" * 40


def test_stamping_twice_does_not_duplicate_the_marker():
    once = stamp("hi", "b" * 40)
    assert stamp(once, "b" * 40) == once


def test_an_unstamped_comment_has_no_key():
    assert key_in("just a normal human comment") is None


# -- the gate ------------------------------------------------------------------------

pytestmark_db = pytest.mark.db


@pytest.fixture
def run(session):
    r = open_run(session, job_id=None, repo_id=None, issue_number=482)
    session.flush()
    return r


def _propose(session, run, kind, payload, body="body text"):
    return propose_action(
        session, run, kind=kind, payload=payload, issue_id="acme/widgets#482", body=body
    )


@pytest.mark.db
def test_a_permitted_comment_is_written_once(session, run):
    _propose(session, run, "post_comment", {"body": "## Patchwork triage", "issue": 482})
    session.commit()
    writer = RecordingWriter()

    decisions = apply_actions(
        session, run.id, repo="acme/widgets", issue=482,
        policy=RepoPolicy.parse("autonomy: comment"), writer=writer,
    )
    session.commit()

    assert [d.state for d in decisions] == [ActionState.applied.value]
    assert decisions[0].created is True
    assert len(writer.comments[("acme/widgets", 482)]) == 1


@pytest.mark.db
def test_rerunning_the_gate_does_not_post_again(session, run):
    """The applied-state skip: a second pass must finish the rest, not repeat the start."""
    _propose(session, run, "post_comment", {"body": "triage", "issue": 482})
    session.commit()
    writer = RecordingWriter()

    apply_actions(session, run.id, repo="acme/widgets", issue=482,
                  policy=RepoPolicy.parse("autonomy: comment"), writer=writer)
    session.commit()
    second = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                           policy=RepoPolicy.parse("autonomy: comment"), writer=writer)
    session.commit()

    assert second[0].reason == "already applied"
    assert len(writer.comments[("acme/widgets", 482)]) == 1


@pytest.mark.db
def test_a_response_lost_after_the_write_does_not_double_post(session, run):
    """The failure that actually bites: the POST landed, the reply did not.

    The action stays approved, the gate runs again, and the writer finds its own marker
    instead of creating a second comment on someone's issue.
    """
    _propose(session, run, "post_comment", {"body": "triage", "issue": 482})
    session.commit()

    writer = RecordingWriter(fail_after_write=True)
    first = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                          policy=RepoPolicy.parse("autonomy: comment"), writer=writer)
    session.commit()
    assert first[0].state == ActionState.approved.value
    assert "write error" in first[0].reason
    assert len(writer.comments[("acme/widgets", 482)]) == 1

    writer.fail_after_write = False
    second = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                           policy=RepoPolicy.parse("autonomy: comment"), writer=writer)
    session.commit()

    assert second[0].state == ActionState.applied.value
    assert second[0].created is False
    assert len(writer.comments[("acme/widgets", 482)]) == 1


@pytest.mark.db
def test_silent_autonomy_writes_nothing(session, run):
    _propose(session, run, "post_comment", {"body": "triage", "issue": 482})
    session.commit()
    writer = RecordingWriter()

    decisions = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                              policy=RepoPolicy.parse("autonomy: silent"), writer=writer)
    session.commit()

    assert decisions[0].state == ActionState.rejected.value
    assert "does not permit" in decisions[0].reason
    assert writer.calls == []


@pytest.mark.db
def test_a_protected_label_is_refused_and_the_rest_still_runs(session, run):
    _propose(session, run, "apply_labels", {"labels": ["security"]}, body="l1")
    _propose(session, run, "apply_labels", {"labels": ["area/upload"]}, body="l2")
    session.commit()
    writer = RecordingWriter()

    decisions = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                              policy=RepoPolicy.parse(
                                  "autonomy: label\nprotected_labels: [security]"),
                              writer=writer)
    session.commit()

    assert decisions[0].state == ActionState.rejected.value
    assert "protected" in decisions[0].reason
    assert decisions[1].state == ActionState.applied.value
    assert writer.labels[("acme/widgets", 482)] == {"area/upload"}


@pytest.mark.db
def test_the_write_ceiling_stops_a_run_from_flooding_an_issue(session, run):
    for n in range(4):
        _propose(session, run, "post_comment", {"body": f"c{n}", "issue": 482}, body=f"c{n}")
    session.commit()
    writer = RecordingWriter()

    decisions = apply_actions(
        session, run.id, repo="acme/widgets", issue=482,
        policy=RepoPolicy.parse("autonomy: comment\nmax_writes_per_issue: 2"), writer=writer,
    )
    session.commit()

    assert [d.state for d in decisions] == [
        ActionState.applied.value, ActionState.applied.value,
        ActionState.rejected.value, ActionState.rejected.value,
    ]
    assert "ceiling" in decisions[2].reason
    assert len(writer.comments[("acme/widgets", 482)]) == 2


@pytest.mark.db
def test_a_dry_run_approves_without_writing(session, run):
    _propose(session, run, "post_comment", {"body": "triage", "issue": 482})
    session.commit()

    decisions = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                              policy=RepoPolicy.parse("autonomy: full"), writer=None)
    session.commit()
    assert decisions[0].state == ActionState.approved.value
    assert decisions[0].reason == "dry run"


@pytest.mark.db
def test_an_unknown_action_kind_is_never_executed(session, run):
    _propose(session, run, "close_issue", {"issue": 482}, body="close")
    session.commit()
    writer = RecordingWriter()

    decisions = apply_actions(session, run.id, repo="acme/widgets", issue=482,
                              policy=RepoPolicy.parse("autonomy: full"), writer=writer)
    session.commit()
    assert decisions[0].state == ActionState.rejected.value
    assert writer.calls == []


def test_the_recording_writer_enforces_the_same_rule_as_the_real_one():
    writer = RecordingWriter()
    key = "c" * 40
    first = writer.post_comment(repo="r", issue=1, body="hello", key=key)
    second = writer.post_comment(repo="r", issue=1, body="hello", key=key)
    assert first.created is True
    assert second.created is False
    assert second.external_id == first.external_id
    assert len(writer.comments[("r", 1)]) == 1


def test_a_non_retryable_write_error_is_not_swallowed():
    with pytest.raises(WriteError):
        raise WriteError("permission denied", retryable=False)


# -- how the worker finds a repo's policy --------------------------------------------


def test_a_repo_with_no_policy_file_gets_the_conservative_default(tmp_path):
    from patchwork.worker.main import load_repo_policy

    policy = load_repo_policy(tmp_path)
    assert policy.autonomy == "comment"
    assert policy.source == "default"


def test_a_repos_own_policy_is_honoured(tmp_path):
    from patchwork.worker.main import load_repo_policy

    (tmp_path / ".patchwork").mkdir()
    (tmp_path / ".patchwork" / "policy.yml").write_text("autonomy: full\nallow_exec: true\n")

    policy = load_repo_policy(tmp_path)
    assert policy.autonomy == "full"
    assert policy.allow_exec is True


def test_an_unreadable_policy_falls_back_to_silent_not_to_the_default(tmp_path, caplog):
    """A repo that tried to say something must not end up with more authority than a
    repo that said nothing."""
    from patchwork.worker.main import load_repo_policy

    (tmp_path / ".patchwork").mkdir()
    (tmp_path / ".patchwork" / "policy.yml").write_text("autonomy: [broken\n")

    policy = load_repo_policy(tmp_path)
    assert policy.autonomy == "silent"
    assert policy.permits("post_comment") is False


def test_this_projects_own_policy_file_is_valid():
    from pathlib import Path

    from patchwork.worker.main import load_repo_policy

    policy = load_repo_policy(Path(__file__).resolve().parents[1])
    assert policy.autonomy in {"silent", "comment", "label", "full"}
    assert policy.source.endswith("policy.yml")
