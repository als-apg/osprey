"""The tool-error check every agentic run shares.

A tool result marked as an error is one of two things.

A fault of the stack fails the run: an envelope such as ``internal_error`` or
``service_unavailable``, an unreachable service, and an error that is no
envelope at all (a crash, a transport or protocol failure). The run was not
measured on a working system.

A tool answer does not: a working tool told the agent that its input is
refused (``validation_error``) or that what it looked up does not exist
(``not_found``). Both envelopes come from
:func:`osprey.mcp_server.errors.make_error`. Claude Code refusing a call whose
input does not fit the tool's schema (:func:`harness_input_refusal`), and an
MCP tool refusing arguments that do not fit its signature
(:func:`argument_validation_error`), are the same answer one layer up. The call
cost the agent a step, so it stays a tool error in the run's metrics (:func:`tool_error_count`), but
pass or fail is decided by the test's own result checks.

An envelope type is a tool answer only when :data:`TOOL_ANSWERS` names it, and
the two refusals above are the only other tool answers. Beyond that, the only
way to excuse an error is a named predicate that reads a single trace and is
pinned by its own unit test, so the check cannot be widened by a pattern no
test holds.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

#: The envelope types with which a working tool answers the request it was
#: handed: the input is refused, or what was looked up does not exist.
TOOL_ANSWERS = frozenset({"validation_error", "not_found"})


def error_type(result: str | None) -> str | None:
    """The ``error_type`` of the error envelope *result* carries, or ``None``."""
    if not result:
        return None
    start = result.find("{")
    if start < 0:
        return None
    try:
        payload, _end = json.JSONDecoder().raw_decode(result[start:])
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("error") is not True:
        return None
    kind = payload.get("error_type")
    return kind if isinstance(kind, str) else None


#: How Claude Code answers a call whose input does not fit the tool's schema (a
#: required parameter left out, a value of the wrong type). The tool never ran.
_HARNESS_INPUT_REFUSAL = "<tool_use_error>InputValidationError:"


def harness_input_refusal(trace: Any) -> bool:
    """Whether *trace* is Claude Code refusing a call whose input does not fit the tool's schema.

    The check runs before the tool does, for built-in and MCP tools alike, and
    the agent is told which parameter is wrong. That is the input refused, like
    ``validation_error``, not a fault of the stack.
    """
    return bool(trace.is_error) and (trace.result or "").lstrip().startswith(_HARNESS_INPUT_REFUSAL)


#: How FastMCP answers when the arguments of a call do not fit the tool's
#: signature: pydantic's report for ``validate_call``, raised before the tool body runs.
_ARGUMENT_REPORT = re.compile(r"(?:Error: )?\d+ validation errors? for call\[\w+\]")


def argument_validation_error(trace: Any) -> bool:
    """Whether *trace* is an MCP tool refusing arguments that do not fit its signature.

    FastMCP checks the arguments against the tool's typed signature before the
    tool runs and answers with pydantic's report (an unexpected keyword, a value
    of the wrong type), not an OSPREY envelope. That is the agent's input
    mistake, like ``validation_error``, not a fault of the stack.
    """
    return (
        bool(trace.is_error)
        and str(trace.name).startswith("mcp__")
        and _ARGUMENT_REPORT.match(trace.result or "") is not None
    )


def tool_answer(trace: Any) -> bool:
    """Whether *trace* is a working tool's answer rather than a fault of the stack."""
    return bool(trace.is_error) and (
        error_type(trace.result) in TOOL_ANSWERS
        or harness_input_refusal(trace)
        or argument_validation_error(trace)
    )


def tool_error_count(result: Any) -> int:
    """How many tool results of *result* are errors, tool answers included."""
    return sum(1 for trace in result.tool_traces if trace.is_error)


def assert_no_tool_errors(result: Any, exempt: Callable[[Any], bool] | None = None) -> None:
    """Assert no tool trace of *result* is a fault of the stack.

    A tool answer (:func:`tool_answer`) is not counted. ``exempt`` is a
    predicate over one trace; a trace it accepts is not counted either.
    """
    errors = [
        t
        for t in result.tool_traces
        if t.is_error and not tool_answer(t) and not (exempt is not None and exempt(t))
    ]
    assert len(errors) == 0, f"{len(errors)} tool error(s): " + "; ".join(
        f"{t.name}: {t.result[:200] if t.result else 'N/A'}" for t in errors
    )


#: The workspace tools that run an agent's plotting code in the sandbox.
WORKSPACE_VIZ_TOOLS = frozenset(
    {
        "mcp__osprey_workspace__create_static_plot",
        "mcp__osprey_workspace__create_interactive_plot",
        "mcp__osprey_workspace__create_dashboard",
        "mcp__osprey_workspace__create_document",
    }
)


def viz_execution_error(trace: Any) -> bool:
    """Whether *trace* is a workspace viz tool reporting that the agent's code failed.

    The tool ran the code it was handed and answers ``execution_error`` when
    that code raised: a bug in the agent's plotting code, which it may fix in a
    later call, not a fault of the stack. Whether a plot was made in the end is
    the test's own result check.
    """
    return (
        bool(trace.is_error)
        and trace.name in WORKSPACE_VIZ_TOOLS
        and error_type(trace.result) == "execution_error"
    )
