"""The tool-error check every agentic run shares.

A tool result marked as an error fails the run, with one exception: a refusal
the agent corrected. A tool that refuses the input it was handed answers with
the ``validation_error`` envelope (:func:`osprey.mcp_server.errors.make_error`);
when the same agent then calls that tool again and it answers, the refusal cost
a tool call and is not a fault of the run. Such a refusal is still a tool error
in the run's metrics (:func:`tool_error_count`); it only does not decide pass
or fail, which the test's own result checks do.

Every other error fails: an envelope of any other type (``internal_error``,
``service_unavailable``, an unreachable service), an error that is no envelope
(a crash, a transport or protocol failure), and a refusal no successful call
of that tool follows.

Beyond that, the only way to excuse an error is a named predicate that reads a
single trace and is pinned by its own unit test, so the check cannot be widened
by a pattern no test holds.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

#: The envelope types with which a tool refuses the input it was handed.
INPUT_REFUSALS = frozenset({"validation_error"})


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


def input_refusal(trace: Any) -> bool:
    """Whether *trace* is a tool's refusal of the input the agent handed it."""
    return bool(trace.is_error) and error_type(trace.result) in INPUT_REFUSALS


def corrected_refusals(traces: Iterable[Any]) -> list[Any]:
    """The input refusals among *traces* the agent corrected.

    A refusal is corrected when a later call of the same tool by the same agent
    (the same ``parent_tool_use_id``) is not an error. Calls are compared within
    one agent because a subagent's calls are appended after the main agent's,
    so order across agents says nothing.
    """
    traces = list(traces)
    corrected = []
    for index, trace in enumerate(traces):
        if not input_refusal(trace):
            continue
        parent = getattr(trace, "parent_tool_use_id", None)
        if any(
            later.name == trace.name
            and getattr(later, "parent_tool_use_id", None) == parent
            and not later.is_error
            for later in traces[index + 1 :]
        ):
            corrected.append(trace)
    return corrected


def tool_error_count(result: Any) -> int:
    """How many tool results of *result* are errors, corrected refusals included."""
    return sum(1 for trace in result.tool_traces if trace.is_error)


def assert_no_tool_errors(result: Any, exempt: Callable[[Any], bool] | None = None) -> None:
    """Assert no tool trace of *result* is an error the agent did not correct.

    A corrected input refusal (:func:`corrected_refusals`) is not counted.
    ``exempt`` is a predicate over one trace; a trace it accepts is not counted
    either.
    """
    corrected = {id(trace) for trace in corrected_refusals(result.tool_traces)}
    errors = [
        t
        for t in result.tool_traces
        if t.is_error and id(t) not in corrected and not (exempt is not None and exempt(t))
    ]
    assert len(errors) == 0, f"{len(errors)} tool error(s): " + "; ".join(
        f"{t.name}: {t.result[:200] if t.result else 'N/A'}" for t in errors
    )
