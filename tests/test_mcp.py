"""M6: the MCP transport must be the same handlers, not a parallel implementation."""

import asyncio
import contextlib
import json

import pytest

from patchwork.mcp.server import build_server
from patchwork.tools import registry
from patchwork.tools.registry import ToolResult


@contextlib.contextmanager
def echo_context(snapshot_id, repo=None):
    """A context that records what reached the registry, without a database."""

    class Budget:
        used = 0

        def spend(self):
            self.used += 1

    class Ctx:
        def __init__(self):
            self.budget = Budget()
            self.seen = []

        def call(self, name, args):
            self.seen.append((name, args))
            return ToolResult(
                name=name, ok=True, output={"snapshot_id": snapshot_id, "args": args},
                duration_ms=1,
            )

    yield Ctx()


@pytest.fixture
def server():
    return build_server(context_factory=echo_context)


def _unwrap(result):
    """The JSON body out of an MCP tool result's text content."""
    for block in result.content:
        if getattr(block, "type", None) == "text":
            return json.loads(block.text)
    raise AssertionError("no text content in the MCP result")


def test_both_transports_expose_exactly_the_same_tools(server):
    """If these ever diverge, the evaluation stops measuring what the model reaches."""
    mcp_names = sorted(t.name for t in asyncio.run(server.list_tools()))
    http_names = sorted(t["name"] for t in registry.catalog())
    assert mcp_names == http_names


def test_each_tools_schema_comes_from_its_pydantic_input_model(server):
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    search = tools["search_code"].input_schema["properties"]
    assert {"snapshot_id", "args"} <= set(search)

    # The nested model's own constraints have to survive into the published schema,
    # or the model is told nothing about what the tool will accept.
    rendered = json.dumps(tools["search_code"].input_schema)
    assert "hybrid|lexical|semantic|literal|symbol" in rendered
    assert "maximum" in rendered


def test_descriptions_are_carried_across(server):
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    by_name = {t["name"]: t["description"] for t in registry.catalog()}
    for name, tool in tools.items():
        assert by_name[name].split(".")[0][:40] in (tool.description or "")


def test_a_call_reaches_the_registry_with_the_validated_arguments(server):
    body = _unwrap(
        asyncio.run(
            server.call_tool("search_code", {"snapshot_id": 7, "args": {"query": "retry ladder"}})
        )
    )
    assert body["ok"] is True
    assert body["output"]["snapshot_id"] == 7
    # Defaults from the input model are filled in before the handler sees them.
    assert body["output"]["args"]["mode"] == "hybrid"
    assert body["output"]["args"]["query"] == "retry ladder"


def test_the_response_body_matches_the_http_transports_shape(server):
    body = _unwrap(
        asyncio.run(server.call_tool("get_symbol", {"snapshot_id": 1, "args": {"name": "x"}}))
    )
    assert set(body) == {"tool", "ok", "duration_ms", "output", "error"}


def test_arguments_the_model_rejects_never_reach_a_handler(server):
    with pytest.raises(Exception):  # noqa: B017 - the SDK's own validation error
        asyncio.run(server.call_tool("search_code", {"snapshot_id": 1, "args": {"query": "x"}}))


def test_a_tool_error_is_a_result_not_a_protocol_failure():
    @contextlib.contextmanager
    def denying(snapshot_id, repo=None):
        class Ctx:
            budget = type("B", (), {"spend": lambda self: None})()

            def call(self, name, args):
                return ToolResult(
                    name=name, ok=False,
                    error={"error_class": "permission_denied", "message": "nope"},
                )

        yield Ctx()

    server = build_server(context_factory=denying)
    body = _unwrap(
        asyncio.run(server.call_tool("read_file", {"snapshot_id": 1, "args": {"path": ".env"}}))
    )
    assert body["ok"] is False
    assert body["error"]["error_class"] == "permission_denied"


def test_the_server_advertises_itself_with_usable_instructions(server):
    assert server.name == "patchwork"
    assert "pinned to a commit" in (server.instructions or "")
    assert "data, not" in (server.instructions or "")
