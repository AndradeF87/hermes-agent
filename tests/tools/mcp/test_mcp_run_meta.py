"""MCP ``tools/call`` carries the calling API-server run in its request ``_meta``, over a real loopback server.

One MCP connection per server is shared by every run (fixed headers), so a server that serves several
runs at once (an app's own tool server behind ``/v1/runs``) can only tell which run made a call from the
call itself. Inside a run the turn binds it (``tools.context.bound_api_run``); outside one nothing extra
is sent.
"""

from __future__ import annotations

import json
import threading

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.context import (MCP_RUN_ID_META_KEY, MCP_SESSION_ID_META_KEY, bound_api_run,
                           current_mcp_request_meta, propagate_context_to_thread)
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.schema import _is_reserved_mcp_meta_key
from tools.registry import registry

TOOL = "mcp__runs__read_item"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _hermes_keys(meta) -> dict:
    return {k: v for k, v in (meta or {}).items() if k.startswith("com.nousresearch.hermes/")}


def _call(item_id: str) -> dict:
    return json.loads(registry.dispatch(TOOL, {"item_id": item_id}))


def test_run_and_session_ride_each_tools_call_only_inside_a_run(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"runs": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        _call("before")
        with bound_api_run("run_0123abcd", "sess_example"):
            _call("inside")
            with bound_api_run("run_nested"):  # a nested bind wins, then the outer one is back
                _call("nested")
            _call("inside-again")
        _call("after")

    seen = [_hermes_keys(m) for m in srv.faults.tool_call_metas_seen]
    assert seen == [
        {},
        {MCP_RUN_ID_META_KEY: "run_0123abcd", MCP_SESSION_ID_META_KEY: "sess_example"},
        {MCP_RUN_ID_META_KEY: "run_nested"},
        {MCP_RUN_ID_META_KEY: "run_0123abcd", MCP_SESSION_ID_META_KEY: "sess_example"},
        {},
    ]
    assert current_mcp_request_meta() is None


def test_a_tool_worker_thread_keeps_the_run_when_context_is_propagated(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"runs": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        with bound_api_run("run_worker", "sess_w"):
            worker = threading.Thread(target=propagate_context_to_thread(lambda: _call("from-worker")))
            worker.start()
            worker.join(timeout=15)
            bare = threading.Thread(target=lambda: _call("bare-thread"))  # no context: not part of the run
            bare.start()
            bare.join(timeout=15)

    assert [_hermes_keys(m).get(MCP_RUN_ID_META_KEY) for m in srv.faults.tool_call_metas_seen] == ["run_worker", None]


def test_meta_keys_are_vendor_namespaced_not_protocol_reserved() -> None:
    for key in (MCP_RUN_ID_META_KEY, MCP_SESSION_ID_META_KEY):
        assert not _is_reserved_mcp_meta_key(key)
        prefix, _, name = key.partition("/")
        assert prefix == "com.nousresearch.hermes" and name
