"""The shared tool-error check of the agentic e2e tests, on hand-built traces.

``tests/e2e/tool_errors.py`` fails a run on a fault of the stack and counts,
without failing it, what a working tool answers to the request it was handed.
The envelopes below are the ones :func:`osprey.mcp_server.errors.make_error`
raises.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp.exceptions import ToolError

from osprey.mcp_server.errors import make_error
from tests.e2e.tool_errors import (
    argument_validation_error,
    assert_no_tool_errors,
    error_type,
    harness_input_refusal,
    tool_answer,
    tool_error_count,
    viz_execution_error,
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


@pytest.mark.parametrize("kind", ["validation_error", "not_found"])
def test_what_a_working_tool_answers_does_not_fail_a_run(kind):
    """Refused input and a lookup that finds nothing, corrected later or not."""
    answered = _trace(result=_envelope(kind), is_error=True)

    assert tool_answer(answered)
    for run in (_run(answered, _trace()), _run(_trace(), answered), _run(answered, answered)):
        assert_no_tool_errors(run)


def test_the_place_of_a_refusal_among_parallel_calls_decides_nothing():
    """One refused call in a batch passes wherever the batch lists it."""
    batch = [_trace(), _trace(), _refused()]

    for rotation in range(len(batch)):
        assert_no_tool_errors(_run(*batch[rotation:], *batch[:rotation]))


def test_a_tool_answer_is_still_counted_as_a_tool_error():
    run = _run(_refused(), _refused(), _trace(), _trace(OTHER))

    assert_no_tool_errors(run)
    assert tool_error_count(run) == 2


@pytest.mark.parametrize(
    "kind", ["internal_error", "service_unavailable", "gallery_unreachable", "unreachable"]
)
def test_a_fault_of_the_stack_fails_even_when_a_call_succeeds_later(kind):
    erred = _trace(result=_envelope(kind), is_error=True)

    assert not tool_answer(erred)
    with pytest.raises(AssertionError, match=kind):
        assert_no_tool_errors(_run(erred, _trace()))


@pytest.mark.parametrize(
    "text", [None, "MCP error -32000: Connection closed", "Traceback (most recent call last)"]
)
def test_an_error_that_is_no_envelope_fails(text):
    erred = _trace(result=text, is_error=True)

    assert not tool_answer(erred)
    with pytest.raises(AssertionError, match=r"1 tool error\(s\)"):
        assert_no_tool_errors(_run(erred, _trace()))


def test_an_envelope_not_marked_as_an_error_is_no_tool_answer():
    assert not tool_answer(_trace(result=_envelope("validation_error")))


def test_an_exempt_trace_is_not_counted():
    erred = _trace(OTHER, result=_envelope("service_unavailable"), is_error=True)

    assert_no_tool_errors(_run(erred), exempt=lambda trace: trace.name == OTHER)
    with pytest.raises(AssertionError):
        assert_no_tool_errors(_run(erred), exempt=lambda trace: False)


VIZ = "mcp__osprey_workspace__create_static_plot"


def test_a_failed_plotting_script_is_exempt_only_on_a_viz_tool():
    """The agent's own code raising in the sandbox; any other fault still fails."""
    failed_code = _trace(VIZ, result=_envelope("execution_error"), is_error=True)

    assert viz_execution_error(failed_code)
    assert_no_tool_errors(_run(failed_code, _trace(VIZ)), exempt=viz_execution_error)
    for other in (
        _trace(OTHER, result=_envelope("execution_error"), is_error=True),
        _trace(VIZ, result=_envelope("internal_error"), is_error=True),
        _trace(VIZ, result="MCP error -32000: Connection closed", is_error=True),
    ):
        assert not viz_execution_error(other)
        with pytest.raises(AssertionError):
            assert_no_tool_errors(_run(other), exempt=viz_execution_error)
    assert not viz_execution_error(_trace(VIZ, result=_envelope("execution_error")))


#: FastMCP's answer to a call whose arguments do not fit the tool's signature.
BAD_ARGUMENTS = (
    "1 validation error for call[search_channels]\nlimit\n"
    "  Unexpected keyword argument [type=unexpected_keyword_argument, input_value=100]"
)


@pytest.mark.parametrize("prefix", ["", "Error: "])
def test_arguments_refused_by_the_tool_signature_are_a_tool_answer_only_on_an_mcp_tool(prefix):
    """The agent's input mistake; a crash or a non-MCP tool still fails."""
    refused = _trace(result=prefix + BAD_ARGUMENTS, is_error=True)

    assert argument_validation_error(refused)
    assert tool_answer(refused)
    assert_no_tool_errors(_run(refused, _trace()))
    assert tool_error_count(_run(refused, _trace())) == 1
    for other in (
        _trace("Agent", result=BAD_ARGUMENTS, is_error=True),
        _trace(result="Traceback (most recent call last):\n" + BAD_ARGUMENTS, is_error=True),
        _trace(result=_envelope("internal_error"), is_error=True),
        _trace(result="MCP error -32000: Connection closed", is_error=True),
    ):
        assert not argument_validation_error(other)
        with pytest.raises(AssertionError):
            assert_no_tool_errors(_run(other))
    assert not argument_validation_error(_trace(result=BAD_ARGUMENTS))


#: Claude Code's answer to a call that leaves out a required parameter, as a
#: Sonnet run of the logbook delegation test recorded it on the ``Agent`` tool.
MISSING_PARAMETER = (
    "<tool_use_error>InputValidationError: Agent failed due to the following issue:\n"
    "The required parameter `description` is missing</tool_use_error>"
)


def test_an_input_claude_code_refuses_is_a_tool_answer():
    """The tool never ran and the agent was told why; other harness errors still fail."""
    refused = _trace("Agent", result=MISSING_PARAMETER, is_error=True)

    assert harness_input_refusal(refused)
    assert tool_answer(refused)
    assert_no_tool_errors(_run(refused, _trace()))
    assert tool_error_count(_run(refused, _trace())) == 1
    for other in (
        _trace(
            "Agent",
            result="<tool_use_error>Agent type 'x' not found</tool_use_error>",
            is_error=True,
        ),
        _trace(result="it said " + MISSING_PARAMETER, is_error=True),
        _trace(result=_envelope("internal_error"), is_error=True),
    ):
        assert not harness_input_refusal(other)
        with pytest.raises(AssertionError):
            assert_no_tool_errors(_run(other))
    assert not harness_input_refusal(_trace("Agent", result=MISSING_PARAMETER))
