"""The agent's request filing tool (``request_file``, D20).

The record is :class:`tests.requests.test_submit.FoldRecord`: what one login
writes to its spool folds into the requests its ``requests_list`` answers, with
the standing each login has. The tool files through ``requests.submit`` under
the login whose spool it is given, with origin ``agent``. It attaches no
session (D10), and a Machine data request with an asked value is classified
against the built limits at filing (D8), so it is checkable at a start exactly
when those limits refuse the value liftably.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from osprey.agent_record import contract as c
from osprey.apps.sdk import input_digest
from osprey.audit.call import call_scope
from osprey.interfaces.web_terminal.config_view import TerminalConfigView
from osprey.mcp_server.control_system import target_state
from osprey.mcp_server.workspace import server as workspace_server
from osprey.mcp_server.workspace.tools import request_file as tool
from osprey.registry.mcp import REQUEST_TOOL_FULL_NAME
from osprey.requests import filing, submit
from osprey.requests import state as st
from osprey.requests.errors import RequestNotWritten
from tests._approval_stamp_fixture import ApprovalStamps, use_stamp_dir
from tests._config_lookup import reset_config_caches  # noqa: F401 (fixture)
from tests.fixtures.web_terminal_render import terminal_render, write_terminal_render
from tests.requests.test_submit import ALICE, CARD, CAROL, FoldRecord, spool_lines


@pytest.fixture(autouse=True)
def _record_on(monkeypatch, tmp_path):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)
    use_stamp_dir(monkeypatch, tmp_path / "state")
    # No limits file unless a test writes one: nothing is liftable (D8).
    monkeypatch.setattr(tool, "built_limits", lambda: None)
    # No render unless a test gives one: no tier is read, so nothing writes.
    monkeypatch.setattr(tool, "rendered_config", lambda: None)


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

#: The real limits loader, taken before the autouse fixture stubs it per test.
_BUILT_LIMITS = tool.built_limits
#: The real render reader, taken before the autouse fixture stubs it per test.
_RENDERED_CONFIG = tool.rendered_config


#: A keyword :func:`_file` leaves out of the call, so the tool's default applies.
_OMIT = object()


async def _file(**kwargs):
    """Call the tool as a person confirmed it: the hook's stamp for exactly this input.

    The confirmation itself (D20) is covered by
    ``tests/hooks/test_request_tool_confirmation.py``; here every call carries one.
    """
    args = {"kind": st.KIND_MACHINE_DATA, "title": "Archive SR:BPM1:X"}
    args.update(kwargs)
    args = {name: value for name, value in args.items() if value is not _OMIT}
    received = {"title": "", "text": "", "subject_key": None, "facts": None, **args}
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

    assert answer["state"] == st.STATE_OPEN
    assert answer["say"].endswith(tool.CLOSES_BY_RECEIVER)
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
async def test_an_open_request_of_the_same_subject_is_answered_not_filed_twice(monkeypatch, root):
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
    assert answer["state"] == st.STATE_OPEN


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


def test_it_offers_no_reply_close_or_attach():
    """The tool has one verb: its parameters are a filing's, nothing else.

    The one extra parameter is the confirmation field the approval prompt sets
    (D20); there is no session to attach (D10).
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
# A Machine data request about a limit names what a change is prepared from
# ---------------------------------------------------------------------------


def test_the_asked_value_fact_is_named_as_a_refused_write_names_it():
    from osprey.requests.changes import ATTEMPTED_VALUE_FACT
    from osprey.requests.origins import offer

    refusal = {
        "reason": "limits_violation",
        "violations": [{"channel": "SR:HCM1:SP", "attempted_value": 14.0, "violation_type": "x"}],
    }
    offered = offer(refusal, tool=None)
    assert offered is not None
    assert tool.ATTEMPTED_VALUE_FACT == ATTEMPTED_VALUE_FACT == "attempted_value"
    assert tool.ATTEMPTED_VALUE_FACT in offered["facts"]


@pytest.mark.parametrize("value", [14, 14.5, -0.25, 0])
@pytest.mark.asyncio
async def test_a_limit_request_with_channel_and_number_is_filed(monkeypatch, root, value):
    _as(monkeypatch, root, ALICE)
    await _file(
        title="Raise the SR:HCM1:SP limit",
        subject_key="SR:HCM1:SP",
        facts={"channel": "SR:HCM1:SP", "attempted_value": value},
    )
    [line] = spool_lines(root / ALICE)
    assert line["body"]["subject_key"] == "SR:HCM1:SP"
    assert line["body"]["facts"]["attempted_value"] == value


@pytest.mark.asyncio
async def test_a_machine_data_request_with_no_asked_value_is_filed(monkeypatch, root):
    """Adding a channel to the limits names no value: nothing more is required."""
    _as(monkeypatch, root, ALICE)
    await _file(title="Add SR:HCM9:SP to the limits", facts={"channel": "SR:HCM9:SP"})
    [line] = spool_lines(root / ALICE)
    assert line["body"]["facts"] == {"channel": "SR:HCM9:SP"}


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"subject_key": "SR:HCM1:SP", "facts": {"attempted_value": "14"}}, "facts"),
        ({"subject_key": "SR:HCM1:SP", "facts": {"attempted_value": "14.5 A"}}, "facts"),
        ({"subject_key": "SR:HCM1:SP", "facts": {"attempted_value": True}}, "facts"),
        ({"subject_key": "SR:HCM1:SP", "facts": {"attempted_value": None}}, "facts"),
        ({"facts": {"attempted_value": 14}}, "subject_key"),
        ({"subject_key": "  ", "facts": {"attempted_value": 14}}, "subject_key"),
    ],
    ids=["numeric-string", "text", "bool", "null", "no-channel", "blank-channel"],
)
@pytest.mark.asyncio
async def test_a_limit_request_without_a_number_or_a_channel_is_refused(
    monkeypatch, root, kwargs, field
):
    record = _as(monkeypatch, root, ALICE)
    with pytest.raises(ToolError) as exc:
        await _file(**kwargs)
    error = _error(exc)
    assert error["error_type"] == "invalid_input"
    assert error["details"]["field"] == field
    assert record.calls == []
    assert spool_lines(root / ALICE) == []


@pytest.mark.asyncio
async def test_another_kind_keeps_its_facts_as_given(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    await _file(kind=st.KIND_PROBLEM, title="Odd reading", facts={"attempted_value": "n/a"})
    [line] = spool_lines(root / ALICE)
    assert line["body"]["facts"] == {"attempted_value": "n/a"}


def test_the_description_states_the_fact_name_rule_and_the_limit_facts():
    doc = tool.request_file.__doc__ or ""
    assert "lowercase letters, digits and underscores" in doc
    assert "attempted_value" in doc
    assert "subject_key" in doc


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


# ---------------------------------------------------------------------------
# No session is attached (D10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", tool.AGENT_KINDS)
@pytest.mark.asyncio
async def test_no_filing_attaches_a_session(monkeypatch, root, kind):
    _as(monkeypatch, root, ALICE)
    await _file(kind=kind, title=f"A {kind} request")
    [line] = spool_lines(root / ALICE)
    assert c.REQUEST_SESSION_FIELD not in line["body"]


# ---------------------------------------------------------------------------
# A Machine data request is classified against the built limits (D8)
# ---------------------------------------------------------------------------

_LIMITS_DB = {
    "SR:HCM1:SP": {"min_value": -10.0, "max_value": 10.0, "max_step": 0.5, "writable": True},
    "SR:HCM1:RB": {"min_value": -10.0, "max_value": 10.0, "writable": False},
}


def _real_limits(monkeypatch, tmp_path: Path, db: dict | None = _LIMITS_DB) -> None:
    """The tool reads a real limits file through the real loader."""
    from osprey_connectors.control_system import mapping_config_lookup

    path = tmp_path / "channel_limits.json"
    if db is not None:
        path.write_text(json.dumps(db), encoding="utf-8")
    config = {"control_system": {"limits_checking": {"database_path": str(path)}}}
    monkeypatch.setattr(tool, "built_limits", lambda: _BUILT_LIMITS(mapping_config_lookup(config)))


@pytest.mark.parametrize(
    ("subject", "value", "violation"),
    [
        ("SR:HCM1:SP", 14.5, "MAX_EXCEEDED"),
        ("SR:HCM1:SP", -12, "MIN_EXCEEDED"),
        ("SR:HCM1:RB", 1.0, "READ_ONLY_CHANNEL"),
        ("SR:HCM9:SP", 1.0, "UNLISTED_CHANNEL"),
    ],
)
@pytest.mark.asyncio
async def test_a_real_out_of_limits_filing_is_start_checkable(
    monkeypatch, root, tmp_path, subject, value, violation
):
    """The obligation: an out-of-limits value filed through the tool reads ``start``."""
    record = _as(monkeypatch, root, ALICE)
    _real_limits(monkeypatch, tmp_path)
    answer = await _file(
        title=f"Write {value} to {subject}",
        subject_key=subject,
        facts={tool.ATTEMPTED_VALUE_FACT: value},
    )

    assert answer["say"].endswith(tool.CLOSES_BY_START[st.KIND_MACHINE_DATA])
    [line] = spool_lines(root / ALICE)
    assert line["body"]["facts"] == {
        st.FACT_ASKED_VALUE: value,
        st.FACT_CHANNEL: subject,
        st.FACT_VIOLATION: violation,
    }
    [request] = st.fold(record.entries(), now=datetime.now(UTC)).values()
    assert st.checkable(request) == st.CHECK_START


@pytest.mark.parametrize("value", [9.9, 10.0, -10.0, 0])
@pytest.mark.asyncio
async def test_a_value_the_limits_admit_is_filed_but_not_checkable(
    monkeypatch, root, tmp_path, value
):
    """A step size is never judged at filing: 9.9 from any readback is admitted here."""
    _as(monkeypatch, root, ALICE)
    _real_limits(monkeypatch, tmp_path)
    answer = await _file(subject_key="SR:HCM1:SP", facts={tool.ATTEMPTED_VALUE_FACT: value})
    assert answer["say"].endswith(tool.CLOSES_BY_RECEIVER)
    [line] = spool_lines(root / ALICE)
    assert st.FACT_VIOLATION not in line["body"]["facts"]
    assert line["body"]["facts"][st.FACT_CHANNEL] == "SR:HCM1:SP"


@pytest.mark.asyncio
async def test_with_no_limits_file_nothing_is_liftable(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    answer = await _file(subject_key="SR:HCM1:SP", facts={tool.ATTEMPTED_VALUE_FACT: 99.0})
    assert answer["say"].endswith(tool.CLOSES_BY_RECEIVER)
    [line] = spool_lines(root / ALICE)
    assert st.FACT_VIOLATION not in line["body"]["facts"]


@pytest.mark.parametrize(
    "facts",
    [
        {tool.ATTEMPTED_VALUE_FACT: 9.0, "violation_type": "MAX_EXCEEDED"},
        {"violation_type": "UNLISTED_CHANNEL"},
    ],
    ids=["admitted-value", "no-asked-value"],
)
@pytest.mark.asyncio
async def test_the_agent_cannot_name_the_violation_itself(monkeypatch, root, tmp_path, facts):
    """Only the server's classification is filed; a claimed one makes nothing checkable."""
    _as(monkeypatch, root, ALICE)
    _real_limits(monkeypatch, tmp_path)
    answer = await _file(subject_key="SR:HCM1:SP", facts=facts)
    assert answer["say"].endswith(tool.CLOSES_BY_RECEIVER)
    [line] = spool_lines(root / ALICE)
    assert st.FACT_VIOLATION not in line["body"]["facts"]


@pytest.mark.asyncio
async def test_the_channel_fact_is_the_subject_key(monkeypatch, root, tmp_path):
    _as(monkeypatch, root, ALICE)
    _real_limits(monkeypatch, tmp_path)
    await _file(
        subject_key="SR:HCM1:SP",
        facts={"channel": "SR:OTHER", tool.ATTEMPTED_VALUE_FACT: 14.5},
    )
    [line] = spool_lines(root / ALICE)
    assert line["body"]["facts"][st.FACT_CHANNEL] == "SR:HCM1:SP"
    assert line["body"]["facts"][st.FACT_VIOLATION] == "MAX_EXCEEDED"


@pytest.mark.asyncio
async def test_another_kind_never_reads_the_limits(monkeypatch, root):
    _as(monkeypatch, root, ALICE)

    def unread():
        raise AssertionError("the limits were read for a request that names no asked value")

    monkeypatch.setattr(tool, "built_limits", unread)
    await _file(kind=st.KIND_PROBLEM, title="Odd", facts={tool.ATTEMPTED_VALUE_FACT: 1.0})
    await _file(title="Add a channel", facts={"channel": "SR:NEW"})
    assert len(spool_lines(root / ALICE)) == 2


@pytest.mark.parametrize("db", [None, {"SR:X": {"min_value": 0}}], ids=["missing", "malformed"])
def test_an_unreadable_limits_file_is_no_limits(tmp_path, db):
    from osprey_connectors.control_system import mapping_config_lookup

    path = tmp_path / "channel_limits.json"
    if db is not None:
        path.write_text(json.dumps(db), encoding="utf-8")
    config = {"control_system": {"limits_checking": {"database_path": str(path)}}}
    assert _BUILT_LIMITS(mapping_config_lookup(config)) is None


def test_no_configured_limits_file_is_no_limits():
    from osprey_connectors.control_system import mapping_config_lookup

    assert _BUILT_LIMITS(mapping_config_lookup({})) is None


def test_a_limits_file_is_read_by_channel(tmp_path):
    from osprey_connectors.control_system import mapping_config_lookup

    path = tmp_path / "channel_limits.json"
    path.write_text(json.dumps(_LIMITS_DB), encoding="utf-8")
    config = {"control_system": {"limits_checking": {"database_path": str(path)}}}
    limits = _BUILT_LIMITS(mapping_config_lookup(config))
    assert set(limits) == set(_LIMITS_DB)
    assert limits["SR:HCM1:SP"].max_value == 10.0


# ---------------------------------------------------------------------------
# The agent is told what closes a request
# ---------------------------------------------------------------------------


def test_the_description_says_who_closes_a_request():
    doc = " ".join((tool.request_file.__doc__ or "").split())
    assert "a receiver closes it" in doc
    # The answer carries a sentence for the person, never a code to relay.
    assert "say tells the person what was filed and what closes it" in doc
    assert "checkable" not in doc
    for retired in ("decide", "waiting", "accept", "until an admin answers", "live"):
        assert retired not in doc.lower(), retired


# ---------------------------------------------------------------------------
# Write access on this login
# ---------------------------------------------------------------------------


async def _write_access(**kwargs):
    args = {
        "kind": st.KIND_ACCESS,
        "title": "Write access for login alice",
        "text": "I run the orbit response measurement on Monday's study shift.",
        "subject_key": tool.WRITE_ACCESS,
    }
    args.update(kwargs)
    return await _file(**args)


@pytest.mark.asyncio
async def test_write_access_filed_by_the_agent_is_start_checkable(monkeypatch, root):
    """The same request a refused write offers: a start closes it once the tier writes."""
    record = _as(monkeypatch, root, ALICE)
    answer = await _write_access()

    assert answer["say"].endswith(tool.CLOSES_BY_START[st.KIND_ACCESS])
    [line] = spool_lines(root / ALICE)
    body = line["body"]
    assert body["origin"] == tool.ORIGIN_AGENT
    assert body["subject_key"] == st.SUBJECT_WRITE_ACCESS
    assert body["facts"] == {}
    [request] = st.fold(record.entries(), now=datetime.now(UTC)).values()
    assert st.checkable(request) == st.CHECK_START


@pytest.mark.parametrize(
    "facts",
    [
        {"channel": "BTS:MAG:HCM:04:CURRENT:SP", "requested_value_a": 2},
        {"current_tier": "never", "requested_tier": "asked"},
    ],
    ids=["a-value", "a-tier"],
)
@pytest.mark.asyncio
async def test_write_access_with_facts_is_refused_not_filed(monkeypatch, root, facts):
    """Write access is no value on a channel: one carrying facts is refused whole."""
    _as(monkeypatch, root, ALICE)
    with pytest.raises(ToolError) as exc:
        await _write_access(facts=facts)
    error = _error(exc)
    assert error["error_type"] == "invalid_input"
    assert "no facts" in error["error_message"]
    assert spool_lines(root / ALICE) == []


@pytest.mark.asyncio
async def test_the_answer_names_no_internal_word(monkeypatch, root):
    """What the agent relays is plain: no check code, no refusal reason, no tool id."""
    _as(monkeypatch, root, ALICE)
    answer = await _write_access()
    said = json.dumps(answer)
    for internal in ("checkable", "tier_never", "mcp__"):
        assert internal not in said


def test_the_description_says_how_to_ask_for_write_access():
    doc = " ".join((tool.request_file.__doc__ or "").split())
    assert 'subject_key "write_access"' in doc
    assert "never put a channel, a value or a tier in it" in doc
    assert "tier_never" not in doc


@pytest.mark.parametrize(
    ("request_json", "expected"),
    [
        ({"kind": "access", "checkable": "start"}, "CLOSES_BY_START_ACCESS"),
        ({"kind": "machine_data", "checkable": "start"}, "CLOSES_BY_START_MD"),
        ({"kind": "publish", "checkable": "canopy"}, "CLOSES_BY_REVIEW"),
        ({"kind": "problem", "checkable": None}, "CLOSES_BY_RECEIVER"),
    ],
)
def test_closes_line_per_check(request_json, expected):
    lines = {
        "CLOSES_BY_START_ACCESS": tool.CLOSES_BY_START[st.KIND_ACCESS],
        "CLOSES_BY_START_MD": tool.CLOSES_BY_START[st.KIND_MACHINE_DATA],
        "CLOSES_BY_REVIEW": tool.CLOSES_BY_REVIEW,
        "CLOSES_BY_RECEIVER": tool.CLOSES_BY_RECEIVER,
    }
    assert tool.closes_line(request_json) == lines[expected]


def _tiers(monkeypatch, tiers: dict[str, str]) -> None:
    """A render carrying the roster map, *tiers* staged (a host service's shape)."""
    render = {"control_system": {"login_tiers": tiers}}
    monkeypatch.setattr(tool, "rendered_config", lambda: render)


@pytest.mark.parametrize("tier", ["asked", "allowed"])
@pytest.mark.asyncio
async def test_write_access_on_a_terminal_whose_own_tier_writes_is_refused(monkeypatch, root, tier):
    """A terminal's render has no roster map; its own tier is the login's."""
    _as(monkeypatch, root, ALICE)
    monkeypatch.setattr(tool, "rendered_config", lambda: terminal_render(tier))
    with pytest.raises(ToolError) as exc:
        await _write_access()
    error = _error(exc)
    assert error["error_type"] == "already_writes"
    assert "control context" not in json.dumps(error)
    assert spool_lines(root / ALICE) == []


@pytest.mark.asyncio
async def test_write_access_on_a_terminal_that_writes_nothing_is_filed(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    monkeypatch.setattr(tool, "rendered_config", lambda: terminal_render("never"))
    answer = await _write_access()
    assert answer["state"] == st.STATE_OPEN


def _terminal_process(monkeypatch, tmp_path: Path, writes: str) -> Path:
    """The tool as a terminal's MCP server runs it: ``CONFIG_FILE`` names the render."""
    path = write_terminal_render(tmp_path / "build", writes)
    monkeypatch.setenv("CONFIG_FILE", str(path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tool, "rendered_config", _RENDERED_CONFIG)
    return path


@pytest.mark.usefixtures("reset_config_caches")
@pytest.mark.parametrize("writes", ["never", "asked", "allowed"])
def test_the_tool_reads_the_render_the_terminal_routes_read(monkeypatch, tmp_path, writes):
    """Same file, same reader: a direct filing and the agent's agree on the tier."""
    path = _terminal_process(monkeypatch, tmp_path, writes)
    render = tool.rendered_config()
    assert render == TerminalConfigView(path).render()
    assert render["control_system"]["writes"] == writes
    assert submit.roster_writes(render, ALICE) is (writes != "never")


@pytest.mark.usefixtures("reset_config_caches")
@pytest.mark.parametrize("writes", ["asked", "allowed"])
@pytest.mark.asyncio
async def test_write_access_from_a_terminal_process_that_writes_is_refused(
    monkeypatch, root, tmp_path, writes
):
    _as(monkeypatch, root, ALICE)
    _terminal_process(monkeypatch, tmp_path, writes)
    with pytest.raises(ToolError) as exc:
        await _write_access()
    assert _error(exc)["error_type"] == "already_writes"
    assert spool_lines(root / ALICE) == []


@pytest.mark.usefixtures("reset_config_caches")
@pytest.mark.asyncio
async def test_write_access_from_a_terminal_process_that_writes_nothing_is_filed(
    monkeypatch, root, tmp_path
):
    _as(monkeypatch, root, ALICE)
    _terminal_process(monkeypatch, tmp_path, "never")
    answer = await _write_access()
    assert answer["state"] == st.STATE_OPEN


@pytest.mark.parametrize("title", [None, "", "Write access for this login"])
@pytest.mark.asyncio
async def test_write_access_is_titled_by_the_login_whatever_the_agent_sends(
    monkeypatch, root, title
):
    """The agent need not name the login: the server titles write access."""
    _as(monkeypatch, root, ALICE)
    if title is None:
        answer = await _file(
            kind=st.KIND_ACCESS,
            title=_OMIT,
            text="For the study shift.",
            subject_key=tool.WRITE_ACCESS,
        )
    else:
        answer = await _write_access(title=title)
    assert answer["title"] == "Write access for login alice"
    [line] = spool_lines(root / ALICE)
    assert line["body"]["title"] == "Write access for login alice"


@pytest.mark.asyncio
async def test_any_other_request_still_needs_a_title(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    with pytest.raises(ToolError) as exc:
        await _file(kind=st.KIND_PROBLEM, title="", text="The plot is blank.")
    assert _error(exc)["error_type"] == "invalid_input"


@pytest.mark.parametrize("tier", ["asked", "allowed"])
@pytest.mark.asyncio
async def test_write_access_for_a_login_that_already_writes_is_refused(monkeypatch, root, tier):
    """A start would close it at once: it is refused, and the person is told why."""
    _as(monkeypatch, root, ALICE)
    _tiers(monkeypatch, {ALICE: tier})
    with pytest.raises(ToolError) as exc:
        await _write_access()
    error = _error(exc)
    assert error["error_type"] == "already_writes"
    assert "This login already writes" in error["error_message"]
    assert spool_lines(root / ALICE) == []


@pytest.mark.asyncio
async def test_write_access_files_for_a_login_whose_tier_a_sign_in_decides(monkeypatch, root):
    """Not on the staged map (decided at sign-in): filed as before."""
    _as(monkeypatch, root, ALICE)
    _tiers(monkeypatch, {"bob": "allowed"})
    answer = await _write_access()
    assert answer["state"] == st.STATE_OPEN
    assert len(spool_lines(root / ALICE)) == 1


@pytest.mark.asyncio
async def test_the_answer_says_what_was_filed_and_what_closes_it(monkeypatch, root):
    _as(monkeypatch, root, ALICE)
    first = await _write_access()
    again = await _write_access(text="Asked again.")

    assert first["say"] == (
        'Filed your Access request "Write access for login alice". '
        + tool.CLOSES_BY_START[st.KIND_ACCESS]
    )
    assert again["duplicate"] is True
    assert again["say"] == (
        'Your Access request "Write access for login alice" was already open, '
        "so no second one was filed. " + tool.CLOSES_BY_START[st.KIND_ACCESS]
    )
    assert "closes" not in first
    assert "checkable" not in first
