import pytest
from fastapi.testclient import TestClient

from patchwork.api.app import create_app
from patchwork.tools import Budget, Policy, ToolContext, registry

pytestmark = pytest.mark.db


@pytest.fixture
def ctx(session, indexed, fixture_repo):
    return ToolContext(
        session=session, snapshot_id=indexed.id, root=fixture_repo, budget=Budget(20)
    )


# -- registry ------------------------------------------------------------------------


def test_the_catalog_is_the_single_source_of_truth():
    names = {t["name"] for t in registry.catalog()}
    assert names == {"search_code", "read_file", "get_symbol"}
    assert all(t["side_effect"] == "read" for t in registry.catalog())
    assert all("input_schema" in t for t in registry.catalog())


def test_an_unknown_tool_is_not_found(ctx):
    result = registry.call("delete_everything", {}, ctx)
    assert result.ok is False
    assert result.error["error_class"] == "not_found"


def test_bad_arguments_come_back_with_the_constraint_that_was_violated(ctx):
    """The model fixes these itself; a framework retry of identical args cannot help."""
    result = registry.call("search_code", {"query": "x", "limit": 900}, ctx)
    assert result.error["error_class"] == "invalid_input"
    fields = {v["field"] for v in result.error["violations"]}
    assert {"query", "limit"} <= fields


def test_a_missing_scope_is_refused_before_the_handler_runs(session, indexed):
    blind = ToolContext(session=session, snapshot_id=indexed.id, scopes=frozenset())
    result = registry.call("search_code", {"query": "retry"}, blind)
    assert result.error["error_class"] == "permission_denied"
    assert result.error["required_scope"] == "repo:read"


def test_a_spent_budget_is_a_typed_error_not_a_crash(session, indexed, fixture_repo):
    small = ToolContext(
        session=session, snapshot_id=indexed.id, root=fixture_repo, budget=Budget(1)
    )
    assert registry.call("search_code", {"query": "retry"}, small).ok is True
    second = registry.call("search_code", {"query": "retry"}, small)
    assert second.ok is False
    assert second.error["error_class"] == "budget_exhausted"


def test_invalid_arguments_do_not_consume_budget(ctx):
    registry.call("search_code", {"query": ""}, ctx)
    assert ctx.budget.used == 0


# -- search_code ---------------------------------------------------------------------


def test_search_code_returns_citations_pinned_to_the_commit(ctx, indexed):
    result = registry.call("search_code", {"query": "retry backoff ceiling"}, ctx)
    assert result.ok
    hit = result.output["hits"][0]
    assert result.output["sha"] == indexed.sha
    expected = f"{hit['path']}@{indexed.sha[:12]}:L{hit['start_line']}-{hit['end_line']}"
    assert hit["citation"] == expected


def test_search_code_honours_a_path_prefix(ctx):
    result = registry.call(
        "search_code", {"query": "retry", "path_prefix": "src/api"}, ctx
    )
    assert all(h["path"].startswith("src/api") for h in result.output["hits"])


def test_each_search_mode_is_reachable(ctx):
    for mode in ("hybrid", "lexical", "semantic", "literal", "symbol"):
        result = registry.call(
            "search_code", {"query": "_sleep_then_retry", "mode": mode}, ctx
        )
        assert result.ok, (mode, result.error)


# -- read_file -----------------------------------------------------------------------


def test_read_file_returns_the_requested_range_and_confirms_the_checkout(ctx):
    result = registry.call(
        "read_file", {"path": "src/upload/retry.py", "start_line": 1, "end_line": 3}, ctx
    )
    assert result.ok
    out = result.output
    assert out["text"].splitlines()[0].startswith('"""Retry ladder')
    assert out["end_line"] == 3
    # False here would mean the checkout drifted from the pinned commit, and every
    # citation out of this file would be unverifiable.
    assert out["content_matches_index"] is True


def test_read_file_caps_a_huge_range_and_says_so(ctx):
    result = registry.call(
        "read_file", {"path": "src/upload/retry.py", "start_line": 1, "end_line": 100000}, ctx
    )
    assert result.output["truncated"] is False  # the fixture is short
    assert result.output["end_line"] == result.output["total_lines"]


def test_reading_past_the_end_reports_the_real_bound(ctx):
    result = registry.call("read_file", {"path": "src/upload/retry.py", "start_line": 9999}, ctx)
    assert result.error["error_class"] == "invalid_input"
    assert result.error["total_lines"] > 0


def test_a_file_outside_the_snapshot_is_not_found(ctx):
    result = registry.call("read_file", {"path": "src/nope.py"}, ctx)
    assert result.error["error_class"] == "not_found"


def test_credential_shaped_paths_are_refused(ctx):
    result = registry.call("read_file", {"path": ".env"}, ctx)
    assert result.error["error_class"] == "permission_denied"


def test_a_repo_policy_denylist_is_enforced(session, indexed, fixture_repo):
    locked = ToolContext(
        session=session,
        snapshot_id=indexed.id,
        root=fixture_repo,
        policy=Policy(path_denylist=(r"^src/api/",)),
    )
    assert registry.call("read_file", {"path": "src/api/handlers.py"}, locked).error[
        "error_class"
    ] == "permission_denied"
    hits = registry.call("search_code", {"query": "payload"}, locked).output["hits"]
    # Search filters denied paths rather than erroring: finding something the agent may
    # not read is not the caller's mistake.
    assert all(not h["path"].startswith("src/api/") for h in hits)


# -- get_symbol ----------------------------------------------------------------------


def test_get_symbol_locates_a_method_by_qualified_name(ctx):
    result = registry.call("get_symbol", {"name": "RetryPolicy.backoff"}, ctx)
    match = result.output["matches"][0]
    assert match["path"] == "src/upload/retry.py"
    assert match["kind"] == "function"
    assert "@" in match["citation"]


def test_get_symbol_returns_no_matches_rather_than_an_error(ctx):
    assert registry.call("get_symbol", {"name": "not_a_symbol"}, ctx).output["matches"] == []


# -- HTTP transport ------------------------------------------------------------------


def test_the_http_transport_runs_the_same_handlers(bound_app_db, indexed, fixture_repo):
    client = TestClient(create_app())

    catalog = client.get("/tools").json()["tools"]
    assert {t["name"] for t in catalog} == {"search_code", "read_file", "get_symbol"}

    response = client.post(
        "/tools/search_code",
        json={
            "snapshot_id": indexed.id,
            "args": {"query": "retry backoff ceiling", "limit": 3},
            "checkout_root": str(fixture_repo),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert len(body["output"]["hits"]) <= 3


def test_a_tool_error_is_a_result_the_caller_can_act_on(bound_app_db, indexed):
    client = TestClient(create_app())
    response = client.post(
        "/tools/read_file", json={"snapshot_id": indexed.id, "args": {"path": ".env"}}
    )
    assert response.status_code == 200
    assert response.json()["error"]["error_class"] == "permission_denied"


def test_an_unknown_tool_name_is_an_http_404(bound_app_db, indexed):
    client = TestClient(create_app())
    response = client.post("/tools/nope", json={"snapshot_id": indexed.id, "args": {}})
    assert response.status_code == 404
