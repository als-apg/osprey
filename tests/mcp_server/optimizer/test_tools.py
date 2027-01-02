"""The optimizer MCP tools: what each one asks the service, and how answers come back.

Every tool runs against :class:`StubOptimizer` (an ``httpx.MockTransport``), so
the assertions are on the real request the tool sent — method, path, query and
body — and on the real response it parsed.
"""

from __future__ import annotations

import asyncio
import json
import re

import httpx
import pytest

from osprey.mcp_server.optimizer import server_context
from osprey.mcp_server.optimizer.server import mcp
from osprey.mcp_server.optimizer.tools import environments, jobs, results
from tests.mcp_server.conftest import assert_raises_error, get_tool_fn
from tests.mcp_server.optimizer.conftest import BASE_URL, SESSION_TARGET


def _tool(module, name):
    return get_tool_fn(getattr(module, name))


# (module, tool, kwargs, method, path, query) — query as the service sees it.
REQUESTS = [
    (environments, "list_environments", {}, "GET", "/environments", {}),
    (environments, "get_environment", {"name": "lin"}, "GET", "/environments/lin", {}),
    (
        environments,
        "environment_status",
        {"name": "lin"},
        "GET",
        "/environments/lin/status",
        {"target": [SESSION_TARGET]},
    ),
    (
        environments,
        "read_observables",
        {"name": "lin", "names": ["q", "r"]},
        "GET",
        "/environments/lin/observables",
        {"target": [SESSION_TARGET], "names": ["q", "r"]},
    ),
    (environments, "list_presets", {"name": "lin"}, "GET", "/environments/lin/presets", {}),
    (
        environments,
        "initial_bounds",
        {"name": "lin"},
        "GET",
        "/environments/lin/initial-bounds",
        {"target": [SESSION_TARGET]},
    ),
    (
        environments,
        "initial_bounds",
        {"name": "lin", "preset": "phase"},
        "GET",
        "/environments/lin/initial-bounds",
        {"target": [SESSION_TARGET], "preset": ["phase"]},
    ),
    (jobs, "list_jobs", {}, "GET", "/jobs", {}),
    (jobs, "get_job", {"job_id": "j1"}, "GET", "/jobs/j1", {}),
    (jobs, "get_job", {"job_id": "j1", "detail": "full"}, "GET", "/jobs/j1", {"detail": ["full"]}),
    (jobs, "current_job", {}, "GET", "/jobs/current", {}),
    (jobs, "get_job_config", {"job_id": "j1"}, "GET", "/jobs/j1/config", {}),
    (jobs, "create_draft", {"config": {"environment_name": "lin"}}, "POST", "/optimizations", {}),
    (
        jobs,
        "update_draft",
        {"job_id": "j1", "config": {"environment_name": "lin"}},
        "PUT",
        "/jobs/j1/config",
        {},
    ),
    (jobs, "pause_job", {"job_id": "j1"}, "POST", "/jobs/j1/pause", {}),
    (jobs, "cancel_job", {"job_id": "j1"}, "POST", "/jobs/j1/cancel", {}),
    (results, "list_results", {}, "GET", "/results", {}),
    (results, "get_result", {"run_id": "lin/2026-11-04"}, "GET", "/results/lin/2026-11-04", {}),
    (
        results,
        "preview_restore",
        {"run_id": "lin/2026-11-04"},
        "GET",
        "/results/lin/2026-11-04/restore-preview",
        {},
    ),
    (results, "list_models", {}, "GET", "/models", {}),
]

_IDS = [f"{r[1]}-{i}" for i, r in enumerate(REQUESTS)]


def test_the_requests_table_covers_every_registered_tool():
    registered = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert {r[1] for r in REQUESTS} == registered


@pytest.mark.parametrize(
    ("module", "name", "kwargs", "method", "path", "query"), REQUESTS, ids=_IDS
)
async def test_each_tool_sends_its_route_and_returns_the_answer_parsed(
    optimizer, module, name, kwargs, method, path, query
):
    answer = {"name": "lin", "display_name": "Linac", "valid": True}
    optimizer.respond = lambda _r: httpx.Response(200, json=answer)

    out = json.loads(await _tool(module, name)(**kwargs))

    (sent,) = optimizer.requests
    assert sent.method == method
    assert str(sent.url).startswith(BASE_URL)
    assert sent.url.path == path
    assert {key: sent.url.params.get_list(key) for key in sent.url.params} == query
    expected = {
        "get_job_config": {"config": answer, "revision": None},
        "create_draft": {**answer, "control_target": SESSION_TARGET},
    }
    assert out == expected.get(name, answer)


async def test_a_path_segment_is_escaped(optimizer):
    await _tool(environments, "get_environment")(name="a/b")
    assert optimizer.requests[0].url.raw_path == b"/environments/a%2Fb"


async def test_a_run_id_segment_is_escaped(optimizer):
    await _tool(results, "get_result")(run_id="lin/2026 11?x")
    assert optimizer.requests[0].url.raw_path == b"/results/lin/2026%2011%3Fx"


@pytest.mark.parametrize(
    "run_id", ["../jobs/j1", "lin/..", "./2026", "lin", "lin/", "/2026", "a/b/c", ""]
)
async def test_a_run_id_that_is_not_env_slash_timestamp_is_refused_unsent(optimizer, run_id):
    with assert_raises_error(error_type="validation_error"):
        await _tool(results, "get_result")(run_id=run_id)
    assert optimizer.requests == []


_DRAFT_TOOLS = [("create_draft", {}), ("update_draft", {"job_id": "j1"})]
_NO_TARGET = {"environment_name": "lin", "preset": "phase"}


@pytest.mark.parametrize(("name", "kwargs"), _DRAFT_TOOLS)
@pytest.mark.parametrize("config", [_NO_TARGET, {**_NO_TARGET, "control_target": SESSION_TARGET}])
async def test_a_draft_is_for_the_sessions_control_target(optimizer, name, kwargs, config):
    given = dict(config)
    out = json.loads(await _tool(jobs, name)(config=config, **kwargs))
    (sent,) = optimizer.requests
    assert json.loads(sent.content) == {**_NO_TARGET, "control_target": SESSION_TARGET}
    assert config == given
    if name == "create_draft":
        assert out["control_target"] == SESSION_TARGET


@pytest.mark.parametrize(("name", "kwargs"), _DRAFT_TOOLS)
async def test_a_draft_for_another_target_is_refused_unsent(optimizer, name, kwargs):
    assert SESSION_TARGET != "live"
    with assert_raises_error(error_type="validation_error") as ctx:
        await _tool(jobs, name)(config={**_NO_TARGET, "control_target": "live"}, **kwargs)
    assert optimizer.requests == []
    assert ctx["envelope"]["details"] == {"named": "live", "control_target": SESSION_TARGET}


@pytest.mark.parametrize(("headers", "revision"), [({"X-Config-Revision": "7"}, "7"), ({}, None)])
async def test_get_job_config_passes_the_revision_header_through(optimizer, headers, revision):
    config = {"environment_name": "lin", "control_target": "va"}
    optimizer.respond = lambda _r: httpx.Response(200, json=config, headers=headers)
    out = json.loads(await _tool(jobs, "get_job_config")(job_id="j1"))
    assert out == {"config": config, "revision": revision}


# Each row: the tool called, the service's answer, the error type, the relayed detail.
_REFUSALS = [
    (
        "get_job",
        httpx.Response(404, json={"detail": "Job j1 not found"}),
        "not_found",
        "Job j1 not found",
    ),
    (
        "read_observables",
        httpx.Response(422, json={"detail": [{"loc": ["names"]}]}),
        "validation_error",
        [{"loc": ["names"]}],
    ),
    ("get_job", httpx.Response(403, json={"detail": "forbidden"}), "optimizer_error", "forbidden"),
    (
        "update_draft",
        httpx.Response(409, json={"detail": "expected status 'created', got 'running'"}),
        "optimizer_conflict",
        "expected status 'created', got 'running'",
    ),
    ("get_job", httpx.Response(503, text="upstream down"), "optimizer_error", "upstream down"),
    ("list_models", httpx.Response(500, json={"detail": "boom"}), "optimizer_error", "boom"),
]

_KWARGS = {
    "get_job": (jobs, {"job_id": "j1"}),
    "read_observables": (environments, {"name": "lin", "names": ["q"]}),
    "list_models": (results, {}),
    "update_draft": (jobs, {"job_id": "j1", "config": {"control_target": SESSION_TARGET}}),
}


@pytest.mark.parametrize(
    ("name", "response", "error_type", "detail"),
    _REFUSALS,
    ids=[f"{r[1].status_code}-{r[0]}" for r in _REFUSALS],
)
async def test_a_non_2xx_is_typed_by_its_status(optimizer, name, response, error_type, detail):
    module, kwargs = _KWARGS[name]
    optimizer.respond = lambda _r: response
    with assert_raises_error(error_type=error_type) as ctx:
        await _tool(module, name)(**kwargs)
    assert ctx["envelope"]["details"] == {"status": response.status_code, "detail": detail}
    assert str(response.status_code) in ctx["envelope"]["error_message"]


async def test_a_2xx_body_that_is_not_json_is_an_error_envelope(optimizer):
    optimizer.respond = lambda _r: httpx.Response(200, text="<html>proxy</html>")
    with assert_raises_error(error_type="optimizer_error") as ctx:
        await _tool(jobs, "list_jobs")()
    assert ctx["envelope"]["details"]["status"] == 200
    assert "not JSON" in ctx["envelope"]["error_message"]


async def test_an_unreachable_service_is_optimizer_unreachable(optimizer):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    optimizer.respond = refuse
    with assert_raises_error(error_type="optimizer_unreachable") as ctx:
        await _tool(results, "list_models")()
    assert BASE_URL in ctx["envelope"]["error_message"]
    assert any("osprey status" in hint for hint in ctx["envelope"]["suggestions"])


async def test_a_read_timeout_says_the_service_may_still_be_working(optimizer):
    def hang(request):
        raise httpx.ReadTimeout("timed out", request=request)

    optimizer.respond = hang
    with assert_raises_error(error_type="optimizer_unreachable") as ctx:
        await _tool(environments, "read_observables")(name="lin", names=["q"])
    assert "may still be working" in ctx["envelope"]["error_message"]
    assert not any("osprey status" in hint for hint in ctx["envelope"]["suggestions"])


async def test_a_connect_timeout_is_unreachable(optimizer):
    def hang(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    optimizer.respond = hang
    with assert_raises_error(error_type="optimizer_unreachable") as ctx:
        await _tool(results, "list_models")()
    assert "Could not reach" in ctx["envelope"]["error_message"]


def test_the_client_outwaits_the_services_own_read_backstop():
    from osprey.interfaces.optimizer_web.app import _CLIENT_TIMEOUT
    from osprey.optimizer_connection import OPTIMIZER_TIMEOUT_S
    from osprey_optimizer.environments.interface import OP_TIMEOUT

    # Both clients of the service: the MCP server and the panel's sidecar.
    assert OPTIMIZER_TIMEOUT_S > OP_TIMEOUT
    assert _CLIENT_TIMEOUT.read == OPTIMIZER_TIMEOUT_S


# Every route the tools may write to is ungated: none depends on require_launch_token.
_UNGATED_WRITES = [
    ("POST", re.compile(r"/optimizations")),
    ("PUT", re.compile(r"/jobs/[^/]+/config")),
    ("POST", re.compile(r"/jobs/[^/]+/pause")),
    ("POST", re.compile(r"/jobs/[^/]+/cancel")),
]


@pytest.mark.parametrize(("module", "name", "kwargs"), [r[:3] for r in REQUESTS], ids=_IDS)
async def test_every_tool_sends_a_get_or_an_ungated_draft_or_stop(optimizer, module, name, kwargs):
    await _tool(module, name)(**kwargs)
    assert optimizer.requests
    for sent in optimizer.requests:
        assert sent.method == "GET" or any(
            sent.method == method and pattern.fullmatch(sent.url.path)
            for method, pattern in _UNGATED_WRITES
        ), f"{name} sent {sent.method} {sent.url.path}"


_STORED = {
    "id": "env-1",
    "revision": "r1",
    "name": "lin",
    "display_name": "Linac",
    "description": None,
    "valid": True,
    "error": None,
    "source": "stored",
}
_UNUSABLE = {**_STORED, "id": "env-2", "name": "old", "valid": False, "error": "not valid YAML"}


@pytest.mark.parametrize("listed", [[], [_STORED, _UNUSABLE]], ids=["empty", "stored"])
async def test_the_list_of_environments_reaches_the_agent_as_the_service_gives_it(
    optimizer, listed
):
    optimizer.respond = lambda _r: httpx.Response(200, json=listed)
    assert json.loads(await _tool(environments, "list_environments")()) == listed


# How the service changes environments: api/routers/environments.py of osprey-optimizer.
_ENVIRONMENT_CHANGES = [
    ("POST", "/environments"),
    ("PUT", "/environments/env-1"),
    ("DELETE", "/environments/env-1"),
    ("POST", "/environments/lin/copy"),
]


def _service_with_a_stored_environment(request: httpx.Request) -> httpx.Response:
    """Lists one, takes drafts, and refuses a change without the launch token."""
    if (request.method, request.url.path) == ("GET", "/environments"):
        return httpx.Response(200, json=[_STORED])
    if (request.method, request.url.path) == ("POST", "/optimizations"):
        return httpx.Response(201, json={"job_id": "j1", "status": "created"})
    if (request.method, request.url.path) in _ENVIRONMENT_CHANGES:
        if "X-Launch-Token" not in request.headers:
            return httpx.Response(403, json={"detail": "invalid or missing launch token"})
        return httpx.Response(200, json={})
    return httpx.Response(404, json={"detail": "no such route"})


async def test_the_agent_drafts_against_a_stored_environment(optimizer):
    optimizer.respond = _service_with_a_stored_environment
    (listed,) = json.loads(await _tool(environments, "list_environments")())
    config = {"environment_name": listed["name"], "objective_name": "q"}
    draft = json.loads(await _tool(jobs, "create_draft")(config=config))
    assert draft == {"job_id": "j1", "status": "created", "control_target": SESSION_TARGET}
    assert json.loads(optimizer.requests[-1].content)["environment_name"] == "lin"


@pytest.mark.parametrize(("method", "path"), _ENVIRONMENT_CHANGES)
async def test_a_change_to_an_environment_from_the_agents_server_is_refused(
    optimizer, monkeypatch, method, path
):
    """Its server sends no token and no identity, even with the token in its environment."""
    monkeypatch.setenv("OPTIMIZER_LAUNCH_TOKEN", "secret")
    optimizer.respond = _service_with_a_stored_environment
    with assert_raises_error(error_type="optimizer_error") as ctx:
        await server_context.request(method, path, json_body={"name": "x"})
    assert ctx["envelope"]["details"]["status"] == 403
    (sent,) = optimizer.requests
    assert not [name for name in sent.headers if name.startswith(("x-osprey", "x-launch"))]
    assert "secret" not in str(sent.headers)


# What the agent reads of a tool: the answer's fields it has to know about.
_DESCRIBED_FIELDS = [
    ("get_job", "interrupted_move"),
    ("cancel_job", "interrupted_move"),
    ("get_result", "interrupted_move"),
    ("get_job_config", "held_variables"),
    ("get_job_config", "max_steps"),
    ("get_job_config", "writes"),
    ("create_draft", "max_steps"),
    ("update_draft", "max_steps"),
    ("get_environment", "max_step"),
    ("get_environment", "max_steps"),
]


def _descriptions() -> dict[str, str]:
    return {tool.name: tool.description for tool in asyncio.run(mcp.list_tools())}


@pytest.mark.parametrize(("name", "field"), _DESCRIBED_FIELDS)
def test_a_tool_describes_the_field(name, field):
    assert f"``{field}``" in _descriptions()[name]


def test_the_described_fields_are_the_services_own():
    from osprey_optimizer.models.api import HistoricalRunDetails, JobResponse
    from osprey_optimizer.models.config import OptimizationConfig
    from osprey_optimizer.models.protocols import VariableMetadata
    from osprey_optimizer.models.state import KnobLeft, MoveReport

    assert "interrupted_move" in JobResponse.model_fields
    assert "interrupted_move" in HistoricalRunDetails.model_fields
    assert {"held_variables", "max_steps", "writes"} <= set(OptimizationConfig.model_fields)
    assert "max_step" in VariableMetadata.model_fields
    described = set(re.findall(r"``(\w+)``", _descriptions()["get_job"]))
    assert {*MoveReport.model_fields, *KnobLeft.model_fields} <= described


def test_the_cancel_tool_promises_no_evaluated_point():
    text = _descriptions()["cancel_job"]
    assert "last setpoints written, which can lie between two points" in text
    assert "evaluated" not in text


def test_the_job_tool_says_what_a_null_does_not():
    """A null last value is no proof that nothing landed, a null report none that no move stopped."""
    text = _descriptions()["get_job"]
    assert "null: no write of this move is known to have landed" in text
    assert "even a move of one write" in text
    assert "Null does not say that no move was stopped" in text
