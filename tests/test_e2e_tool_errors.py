"""The shared tool-error check of the agentic e2e tests, on hand-built traces.

``tests/e2e/tool_errors.py`` fails a run on a tool error, save a refusal of the
agent's input that the same agent corrected. The envelopes below are the ones
:func:`osprey.mcp_server.errors.make_error` raises.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp.exceptions import ToolError

from osprey.mcp_server.errors import make_error
from tests.e2e.tool_errors import (
    assert_no_tool_errors,
    corrected_refusals,
    error_type,
    input_refusal,
    tool_error_count,
)

TOOL = "mcp__channel-finder__get_options"
OTHER = "mcp__controls__channel_read"


def _envelope(kind: str) -> str:
    """The text a tool answers with when it raises the *kind* envelope."""
    with pytest.raises(ToolError) as raised:
        make_error(kind, f"a {kind}", ["try again"])
    return str(raised.value)


def _trace(name: str = TOOL, *, result: str | None = "{}", **fields: Any) -> SimpleNamespace:
    base = {"input": {}, "parent_tool_use_id": None, "is_error": False}
    return SimpleNamespace(name=name, result=result, **{**base, **fields})


def _refused(name: str = TOOL, **fields: Any) -> SimpleNamespace:
    return _trace(name, result=_envelope("validation_error"), is_error=True, **fields)


def _run(*traces: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(tool_traces=list(traces))


def test_a_run_without_errors_passes():
    assert_no_tool_errors(_run(_trace(), _trace(OTHER)))


def test_the_error_type_is_read_from_the_envelope():
    assert error_type(_envelope("validation_error")) == "validation_error"
    assert error_type("Error: " + _envelope("internal_error")) == "internal_error"
    assert error_type(json.dumps({"error_type": "validation_error"})) is None
    for no_envelope in (None, "", "Connection closed", "{not json", "[1, 2]"):
        assert error_type(no_envelope) is None


def test_a_refusal_followed_by_a_successful_call_of_that_tool_passes():
    refused = _refused()
    run = _run(refused, _trace())

    assert input_refusal(refused)
    assert corrected_refusals(run.tool_traces) == [refused]
    assert_no_tool_errors(run)


def test_a_corrected_refusal_is_still_counted_as_a_tool_error():
    run = _run(_refused(), _refused(), _trace(), _trace(OTHER))

    assert_no_tool_errors(run)
    assert tool_error_count(run) == 2


def test_a_refusal_nothing_corrects_fails():
    last_call = _run(_trace(), _refused())
    other_tool_answers = _run(_refused(), _trace(OTHER))
    only_refused_again = _run(_refused(), _refused())

    for run in (last_call, other_tool_answers, only_refused_again):
        assert corrected_refusals(run.tool_traces) == []
        with pytest.raises(AssertionError, match=r"tool error\(s\)"):
            assert_no_tool_errors(run)


def test_a_refusal_is_corrected_only_by_the_agent_that_made_it():
    """A subagent's calls follow the main agent's in the list whatever their time."""
    run = _run(_refused(parent_tool_use_id="toolu_a"), _trace(parent_tool_use_id="toolu_b"))

    with pytest.raises(AssertionError, match=r"1 tool error\(s\)"):
        assert_no_tool_errors(run)
    assert_no_tool_errors(
        _run(_refused(parent_tool_use_id="toolu_a"), _trace(parent_tool_use_id="toolu_a"))
    )


@pytest.mark.parametrize(
    "kind", ["internal_error", "service_unavailable", "gallery_unreachable", "not_found"]
)
def test_an_envelope_of_another_type_fails_even_when_a_call_succeeds_later(kind):
    erred = _trace(result=_envelope(kind), is_error=True)

    assert not input_refusal(erred)
    with pytest.raises(AssertionError, match=kind):
        assert_no_tool_errors(_run(erred, _trace()))


@pytest.mark.parametrize(
    "text", [None, "MCP error -32000: Connection closed", "Traceback (most recent call last)"]
)
def test_an_error_that_is_no_envelope_fails(text):
    erred = _trace(result=text, is_error=True)

    with pytest.raises(AssertionError, match=r"1 tool error\(s\)"):
        assert_no_tool_errors(_run(erred, _trace()))


def test_a_validation_envelope_not_marked_as_an_error_is_no_refusal():
    assert not input_refusal(_trace(result=_envelope("validation_error")))


def test_an_exempt_trace_is_not_counted():
    erred = _trace(OTHER, result=_envelope("service_unavailable"), is_error=True)

    assert_no_tool_errors(_run(erred), exempt=lambda trace: trace.name == OTHER)
    with pytest.raises(AssertionError):
        assert_no_tool_errors(_run(erred), exempt=lambda trace: False)
