"""M6: recorded tool calls replay the run exactly, with nothing live attached."""

import json

import pytest

from patchwork.cassette import Cassette, CassetteRegistry, call_key
from patchwork.pipeline.run import TriageInput, run_triage
from patchwork.pipeline.synthesize import DeterministicSynthesizer
from patchwork.runs.recorder import open_run
from patchwork.tools import Budget, ToolContext
from patchwork.tools.registry import ToolResult

TRACEBACK_ISSUE = """Uploads never give up on a slow link. Patchwork 1.2.0 on macOS 15.3.

Steps to reproduce:
1. Start a large upload
2. Throttle the connection

```
Traceback (most recent call last):
  File "src/upload/session.py", line 9, in send
  File "src/upload/retry.py", line 20, in _sleep_then_retry
TimeoutError: read timed out
```
"""


def _ctx(cassette):
    return ToolContext(
        session=None,  # a replay touches no database
        snapshot_id=1,
        registry=CassetteRegistry(cassette),
        budget=Budget(max_tool_calls=40),
    )


# -- the recording itself ------------------------------------------------------------


def test_identical_calls_collapse_and_order_is_kept():
    cassette = Cassette(name="t")
    cassette.record("read_file", {"path": "a.py"}, ToolResult("read_file", True, {"text": "x"}))
    cassette.record("search_code", {"query": "q"}, ToolResult("search_code", True, {"hits": []}))
    cassette.record("read_file", {"path": "a.py"}, ToolResult("read_file", True, {"text": "x"}))

    assert len(cassette.entries) == 2
    assert [cassette.entries[k]["name"] for k in cassette.order] == ["read_file", "search_code"]


def test_argument_order_does_not_change_a_calls_identity():
    assert call_key("t", {"a": 1, "b": 2}) == call_key("t", {"b": 2, "a": 1})


def test_a_cassette_round_trips_through_a_file(tmp_path):
    cassette = Cassette(name="fixture")
    cassette.record("read_file", {"path": "a.py", "start_line": 1}, ToolResult(
        "read_file", True, {"text": "def f():\n    pass"}, duration_ms=3))
    path = tmp_path / "c.json"
    cassette.save(path)

    restored = Cassette.load(path)
    ctx = _ctx(restored)
    result = ctx.call("read_file", {"path": "a.py", "start_line": 1})
    assert result.ok is True
    assert result.output["text"].startswith("def f()")


def test_a_cassette_from_a_future_format_is_refused():
    with pytest.raises(ValueError, match="format"):
        Cassette.from_dict({"format": 99, "calls": []})


def test_a_recorded_error_replays_as_an_error():
    cassette = Cassette()
    cassette.record("read_file", {"path": ".env"}, ToolResult(
        "read_file", False, error={"error_class": "permission_denied", "message": "nope"}))
    result = _ctx(cassette).call("read_file", {"path": ".env"})
    assert result.ok is False
    assert result.error["error_class"] == "permission_denied"


def test_a_call_the_cassette_does_not_hold_fails_loudly():
    """Returning nothing would let a pipeline that asks different questions pass CI."""
    cassette = Cassette()
    registry = CassetteRegistry(cassette)
    ctx = ToolContext(session=None, snapshot_id=1, registry=registry, budget=Budget(10))

    result = ctx.call("search_code", {"query": "never recorded"})
    assert result.ok is False
    assert result.error["error_class"] == "not_found"
    assert "re-record" in result.error["message"]
    assert len(registry.misses) == 1


def test_a_replay_still_spends_the_run_budget():
    """Otherwise a cassette run would never reproduce a live run's truncation."""
    cassette = Cassette()
    cassette.record("read_file", {"path": "a.py"}, ToolResult("read_file", True, {"text": "x"}))
    ctx = _ctx(cassette)
    ctx.call("read_file", {"path": "a.py"})
    assert ctx.budget.used == 1


# -- the whole pipeline, live then replayed ------------------------------------------


@pytest.mark.db
def test_a_recorded_run_replays_to_the_same_report(session, indexed, fixture_repo, tmp_path):
    """The M6 claim: a cassette plus a fixed synthesizer is a deterministic re-run.

    The replay is given no database session and no checkout - if anything in the
    pipeline reached past the tool layer, this could not work.
    """
    live_run = open_run(session, job_id=None, repo_id=None, issue_number=482)
    live = run_triage(
        session,
        TriageInput(
            repo="acme/widgets", issue_number=482, title="Uploads hang forever",
            body=TRACEBACK_ISSUE, snapshot_id=indexed.id, snapshot_sha=indexed.sha,
            root=fixture_repo,
        ),
        synthesizer=DeterministicSynthesizer(),
        run=live_run,
    )
    session.commit()

    cassette = Cassette.from_run(session, live_run.id, name="fixture-482")
    path = tmp_path / "fixture-482.json"
    cassette.save(path)
    assert cassette.entries, "the live run recorded no tool calls to replay"

    registry = CassetteRegistry(Cassette.load(path))
    replayed = run_triage(
        None,
        TriageInput(
            repo="acme/widgets", issue_number=482, title="Uploads hang forever",
            body=TRACEBACK_ISSUE, snapshot_id=indexed.id, snapshot_sha=indexed.sha,
            root=None,
        ),
        synthesizer=DeterministicSynthesizer(),
        tool_registry=registry,
    )

    assert registry.misses == []
    assert replayed.report.cited_paths == live.report.cited_paths
    assert replayed.report.summary == live.report.summary
    assert replayed.report.verification.grounding_rate == 1.0
    assert replayed.report.budget.tool_calls == live.report.budget.tool_calls
    assert replayed.comment == live.comment


@pytest.mark.db
def test_a_cassette_recorded_from_a_run_carries_its_arguments(session, indexed, fixture_repo):
    run = open_run(session, job_id=None, repo_id=None, issue_number=1)
    run_triage(
        session,
        TriageInput(
            repo="acme/widgets", issue_number=1, title="Uploads hang",
            body=TRACEBACK_ISSUE, snapshot_id=indexed.id, snapshot_sha=indexed.sha,
            root=fixture_repo,
        ),
        synthesizer=DeterministicSynthesizer(),
        run=run,
    )
    session.commit()

    cassette = Cassette.from_run(session, run.id)
    payload = json.loads(json.dumps(cassette.to_dict()))
    assert payload["format"] == 1
    assert {c["name"] for c in payload["calls"]} <= {"search_code", "read_file", "get_symbol"}
    assert all(c["args"] for c in payload["calls"])
