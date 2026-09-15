import pytest

from patchwork.models import RunStatus
from patchwork.runs.recorder import (
    finish_run,
    idempotency_key,
    open_run,
    propose_action,
    record_step,
    record_tool_call,
)

pytestmark = pytest.mark.db


def test_run_accumulates_tokens_and_tool_calls(session):
    run = open_run(session, job_id=None, repo_id=None, issue_number=482)
    step = record_step(
        session, run, stage="S1_normalize", prompt="hello", tokens_in=10, tokens_out=4
    )
    record_tool_call(session, run, name="search_code", args={"q": "retry"}, result={"hits": []},
                     step=step)
    finish_run(session, run, status=RunStatus.completed, report={"summary": "ok"})
    session.commit()

    assert run.tokens_used == 14
    assert run.tool_calls_used == 1
    assert step.prompt_hash is not None
    assert run.status == RunStatus.completed.value
    assert run.finished_at is not None


def test_oversized_tool_result_is_truncated_not_dropped(session):
    run = open_run(session, job_id=None, repo_id=None, issue_number=1)
    call = record_tool_call(
        session, run, name="read_file", args={"path": "big.py"}, result={"text": "x" * 40_000}
    )
    session.commit()
    assert call.result["truncated"] is True
    assert call.result["bytes"] > 32 * 1024
    assert call.result["preview"]


def test_identical_write_is_proposed_once(session):
    run = open_run(session, job_id=None, repo_id=None, issue_number=482)
    kwargs = dict(
        kind="post_comment", payload={"body": "hi"}, issue_id="acme/widgets#482", body="hi"
    )
    first = propose_action(session, run, **kwargs)
    session.commit()
    assert first is not None
    # A retry after a timeout on a request that in fact succeeded must not double-post.
    assert propose_action(session, run, **kwargs) is None
    session.commit()


def test_different_body_is_a_different_action(session):
    run = open_run(session, job_id=None, repo_id=None, issue_number=482)
    a = propose_action(session, run, kind="post_comment", payload={}, issue_id="r#1", body="one")
    session.commit()
    b = propose_action(session, run, kind="post_comment", payload={}, issue_id="r#1", body="two")
    session.commit()
    assert a is not None and b is not None and a.id != b.id


def test_idempotency_key_is_field_separated():
    # Without a separator, ("ab","c") and ("a","bc") would hash identically.
    assert idempotency_key(issue_id="ab", kind="c", body="x") != idempotency_key(
        issue_id="a", kind="bc", body="x"
    )
