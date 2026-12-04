"""The agent's request filing tool (``request_file``, D20).

The record is :class:`tests.requests.test_submit.FoldRecord`: what one login
writes to its spool folds into the requests its ``requests_list`` answers, with
the standing each login has. The tool files through ``requests.submit`` under
the login whose spool it is given, with origin ``agent``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from osprey.agent_record import contract as c
from osprey.apps.sdk import input_digest
from osprey.audit.call import call_scope
from osprey.mcp_server.control_system import target_state
from osprey.mcp_server.workspace import server as workspace_server
from osprey.mcp_server.workspace.tools import request_file as tool
from osprey.registry.mcp import REQUEST_TOOL_FULL_NAME
from osprey.requests import filing, submit
from osprey.requests import state as st
from osprey.requests.errors import RequestNotWritten
from tests._approval_stamp_fixture import ApprovalStamps, use_stamp_dir
from tests.requests.test_submit import ALICE, CARD, CAROL, FoldRecord, spool_lines


@pytest.fixture(autouse=True)
def _record_on(monkeypatch, tmp_path):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    use_stamp_dir(monkeypatch, tmp_path / "state")


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "spool"


def _as(monkeypatch, root: Path, login: str) -> FoldRecord:
    record = FoldRecord(root, login)
    monkeypatch.setattr(tool, "record_client", lambda: record)
    monkeypatch.setattr(tool, "spool_dir", lambda: root / login)
    return record


def _error(exc: pytest.ExceptionInfo) -> dict:
    return json.loads(str(exc.value))


_CALLS = iter(range(1_000_000))


async def _file(**kwargs):
    """Call the tool as a person confirmed it: the hook's stamp for exactly this input.

    The confirmation itself (D20) is covered by
    ``tests/hooks/test_request_tool_confirmation.py``; here every call carries one.
    """
    args = {"kind": st.KIND_MACHINE_DATA, "title": "Archive SR:BPM1:X"}
    args.update(kwargs)
    received = {"text": "", "subject_key": None, "facts": None, **args}
    try:
        digest = input_digest(received, tool.CONFIRM_OVER)
    except (TypeError, ValueError):
        digest = ""
    tool_use_id = f"toolu_request_{next(_CALLS)}"
    ApprovalStamps(target_state.state_dir()).ask(
        REQUEST_TOOL_FULL_NAME,
        tool_use_id=tool_use_id,
        permission_mode="default",
        **{tool.CONFIRM_FIELD: digest},
    )
    with call_scope(tool_use_id, "conv"):
        return json.loads(await tool.request_file(**args))


# ---------------------------------------------------------------------------
# Filing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_files_under_the_acting_login_with_origin_agent(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    answer = await _file(
        text="I needed the channel's history for the orbit study.",
        facts={"channel": "SR:BPM1:X", "window_h": 24, "tried_archiver": True},
        subject_key="SR:BPM1:X",
    )

    assert answer["state"] == st.STATE_WAITING
    assert answer["duplicate"] is False
    assert answer["kind"] == st.KIND_MACHINE_DATA
    [line] = spool_lines(root / ALICE)
    assert answer["request_id"] == c.spool_key(ALICE, line["entry_id"])
    body = line["body"]
    assert body["origin"] == tool.ORIGIN_AGENT == "agent"
    assert body["facts"] == {"channel": "SR:BPM1:X", "window_h": 24, "tried_archiver": True}
    assert body["subject_key"] == "SR:BPM1:X"
    assert body["title"] == "Archive SR:BPM1:X"


@pytest.mark.asyncio
async def test_a_waiting_request_of_the_same_subject_is_answered_not_filed_twice(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    first = await _file(subject_key="SR:BPM1:X")
    second = await _file(subject_key="SR:BPM1:X", title="Again")

    assert second["duplicate"] is True
    assert second["request_id"] == first["request_id"]
    assert len(spool_lines(root / ALICE)) == 1


@pytest.mark.asyncio
async def test_a_receiver_files_like_anyone(monkeypatch, root):
    _as(monkeypatch, root, CAROL)
    answer = await _file(kind=st.KIND_PROBLEM, title="The plot tool crashed")
    assert answer["state"] == st.STATE_WAITING


# ---------------------------------------------------------------------------
# Standing comes from the record, per D5
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_person_behind_the_login_files_nothing(monkeypatch, root):
    record = _as(monkeypatch, root, CARD)
    with pytest.raises(ToolError) as exc:
        await _file()
    assert _error(exc)["error_type"] == "not_a_person"
    assert spool_lines(root / CARD) == []
    # Standing was read from the record, drained, before anything was filed.
    [listing] = record.calls_to("requests_list")
    assert isinstance(listing["wait"], c.Drain)
    assert record.calls_to("request_get") == []


@pytest.mark.asyncio
async def test_an_unavailable_record_is_reported_and_nothing_filed(monkeypatch, root):
    record = _as(monkeypatch, root, ALICE)
    record.unavailable = "connection refused"
    with pytest.raises(ToolError) as exc:
        await _file()
    error = _error(exc)
    assert error["error_type"] == "record_unavailable"
    assert "not filed" in error["error_message"]
    assert spool_lines(root / ALICE) == []


# ---------------------------------------------------------------------------
# A filing that does not show is a failure the agent relays (D8)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_request_that_does_not_show_is_reported_as_not_confirmed(monkeypatch, root):
    record = _as(monkeypatch, root, ALICE)
    real_file = filing.file

    def hidden_file(*args, **kwargs):
        request_id = real_file(*args, **kwargs)
        record.hidden.add(request_id)
        return request_id

    monkeypatch.setattr(filing, "file", hidden_file)
    with pytest.raises(ToolError) as exc:
        await _file()
    error = _error(exc)
    assert error["error_type"] == "not_confirmed"
    [line] = spool_lines(root / ALICE)
    assert error["details"]["request_id"] == c.spool_key(ALICE, line["entry_id"])
    assert any("not confirmed" in s for s in error["suggestions"])
    assert len(record.calls_to("request_get")) == submit.READ_BACK_ATTEMPTS


@pytest.mark.asyncio
async def test_a_write_the_spool_did_not_store_is_reported(monkeypatch, root):
    _as(monkeypatch, root, ALICE)

    def unwritten(*_args, **_kwargs):
        raise RequestNotWritten("the filed event was not written")

    monkeypatch.setattr(filing, "file", unwritten)
    with pytest.raises(ToolError) as exc:
        await _file()
    assert _error(exc)["error_type"] == "not_written"


# ---------------------------------------------------------------------------
# What the tool cannot do
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_it_cannot_post_a_notice_even_for_a_receiver(monkeypatch, root):
    record = _as(monkeypatch, root, CAROL)
    with pytest.raises(ToolError) as exc:
        await _file(kind=st.KIND_NOTICE)
    assert _error(exc)["error_type"] == "not_permitted"
    assert record.calls == []
    assert spool_lines(root / CAROL) == []


def test_it_offers_no_reply_or_decision():
    """The tool has one verb: its parameters are a filing's, nothing else.

    The one extra parameter is the confirmation field the approval prompt sets (D20).
    """
    import inspect

    params = set(inspect.signature(tool.request_file).parameters)
    assert params == {"kind", "title", "text", "facts", "subject_key", tool.CONFIRM_FIELD}
    assert st.KIND_NOTICE not in tool.AGENT_KINDS
    assert set(tool.AGENT_KINDS) == set(st.KINDS) - {st.KIND_NOTICE}


@pytest.mark.asyncio
async def test_an_unknown_kind_is_refused(monkeypatch, root):
    record = _as(monkeypatch, root, ALICE)
    with pytest.raises(ToolError) as exc:
        await _file(kind="coffee")
    assert _error(exc)["error_type"] == "invalid_input"
    assert record.calls == []


# ---------------------------------------------------------------------------
# Bounded input (D20): anything larger is refused, never cut
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"title": ""},
        {"title": "   "},
        {"title": "t" * (tool.MAX_TITLE + 1)},
        {"text": "x" * (tool.MAX_TEXT + 1)},
        {"subject_key": "s" * (tool.MAX_SUBJECT_KEY + 1)},
        {"facts": {f"f{i}": i for i in range(tool.MAX_FACTS + 1)}},
        {"facts": {"value": "v" * (tool.MAX_FACT_VALUE + 1)}},
        {"facts": {"count": 10**tool.MAX_FACT_VALUE}},
        {"facts": {"count": -(10**tool.MAX_FACT_VALUE)}},
        {"facts": {"n" * (tool.MAX_FACT_NAME + 1): 1}},
        {"facts": {"Bad Name": 1}},
        {"facts": {"nested": {"a": 1}}},
        {"facts": {"listed": [1, 2]}},
        {"facts": {"nan": float("nan")}},
        {"facts": ["channel", "SR:BPM1:X"]},
        {"title": 7},
    ],
    ids=[
        "empty-title",
        "blank-title",
        "long-title",
        "long-text",
        "long-subject",
        "too-many-facts",
        "long-fact-value",
        "long-fact-int",
        "long-negative-fact-int",
        "long-fact-name",
        "bad-fact-name",
        "nested-fact",
        "list-fact",
        "nan-fact",
        "facts-not-a-mapping",
        "title-not-text",
    ],
)
@pytest.mark.asyncio
async def test_input_beyond_the_bounds_is_refused_before_the_record_is_asked(
    monkeypatch, root, kwargs
):
    record = _as(monkeypatch, root, ALICE)
    with pytest.raises(ToolError) as exc:
        await _file(**kwargs)
    assert _error(exc)["error_type"] == "invalid_input"
    assert record.calls == []
    assert spool_lines(root / ALICE) == []


@pytest.mark.asyncio
async def test_input_at_the_bounds_is_filed_whole(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    facts = {f"f{i}": "v" * tool.MAX_FACT_VALUE for i in range(tool.MAX_FACTS - 1)}
    facts["count"] = 10**tool.MAX_FACT_VALUE - 1
    await _file(
        title="t" * tool.MAX_TITLE,
        text="x" * tool.MAX_TEXT,
        subject_key="s" * tool.MAX_SUBJECT_KEY,
        facts=facts,
    )
    [line] = spool_lines(root / ALICE)
    assert line["body"]["title"] == "t" * tool.MAX_TITLE
    assert line["body"]["text"] == "x" * tool.MAX_TEXT
    assert line["body"]["facts"] == facts


# ---------------------------------------------------------------------------
# Registration follows the render (D5, D20)
# ---------------------------------------------------------------------------

_WALLED = {"enabled": True, "auth": {"method": "password"}}


@pytest.mark.parametrize(
    ("config", "offered"),
    [
        ({"modules": {"web_terminals": _WALLED}}, True),
        ({"requests": {"enabled": True}, "modules": {"web_terminals": _WALLED}}, True),
        ({"requests": {"enabled": False}, "modules": {"web_terminals": _WALLED}}, False),
        ({"modules": {"web_terminals": {"enabled": True}}}, False),
        # A login render: attached, so its own terminal tier is off, behind
        # the deployment's wall.
        ({"modules": {"web_terminals": {**_WALLED, "enabled": False}}}, True),
        ({}, False),
    ],
    ids=["walled", "on-walled", "requests-off", "no-wall", "attached-login", "no-terminals"],
)
@pytest.mark.asyncio
async def test_the_server_registers_the_tool_only_where_the_render_offers_it(config, offered):
    server = FastMCP("probe")
    assert workspace_server.register_request_tool(server, config) is offered
    names = {t.name for t in await server.list_tools()}
    assert (tool.TOOL_NAME in names) is offered
