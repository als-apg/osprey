"""MCP tool: pyaml_apply — write one stored pyAML correction to the control target.

The tool is registered on the ``python`` server when the render records a pyAML
view, through :func:`register`. One call:

1. refuses when the session's posture refuses writes, before anything is read;
2. reads the correction record ``pyaml_correct`` stored under the name given
   (:func:`~._pyaml_correction.load_record`) and resolves its model's view;
3. renders the write script (:func:`~._pyaml_correction.build_apply_script`)
   and runs it through :func:`~._execution_gates.run_gated_execution` in
   ``readwrite`` mode, carrying the approved target and view digest the
   approval hook set, whose prompt lists every setpoint of the record with its
   value before and after. ``pyaml_apply`` is governed like ``pyaml_measure``:
   every call runs only on the hook's record of it. The script refuses, before
   any write, a view that is not the record's, and a record whose starting
   setpoints the machine no longer holds, each within its settle bound; it
   then writes every setpoint as one batch through the connector, inside the
   target's run lock, and waits for each readback to settle.

Every result lists the setpoints the call moved with their values before the
call (``moved``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, NoReturn

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.mcp_server.python_executor.tools._execution_gates import (
    enforce_posture_clamp,
    require_protected_paths,
    run_gated_execution,
)
from osprey.mcp_server.python_executor.tools._pyaml_correction import (
    APPLY_TAG,
    ApplyScript,
    build_apply_script,
    load_record,
    result_line,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_args import resolve_model_view

logger = logging.getLogger("osprey.mcp_server.tools.pyaml_apply")

__all__ = ["TOOL_NAME", "pyaml_apply", "register"]

#: The tool's name as the agent knows it (``mcp__python__pyaml_apply``).
TOOL_NAME = "pyaml_apply"

#: A correction writes setpoints, so it always runs in write mode.
_EXECUTION_MODE = "readwrite"

#: The rendered config's file name in the render root.
_CONFIG_FILE = "config.yml"


def register(server: Any) -> None:
    """Add ``pyaml_apply`` to ``server``."""
    server.tool(pyaml_apply, name="pyaml_apply")


def _refuse(message: str, suggestion: str) -> NoReturn:
    make_error("validation_error", message, [suggestion])


def _moved(line: dict[str, Any]) -> list[dict[str, Any]]:
    pairs = line.get("moved") or []
    return [
        {"address": str(pair[0]), "before": pair[1]}
        for pair in pairs
        if isinstance(pair, list) and len(pair) == 2
    ]


async def pyaml_apply(
    record: str,
    approved_target: str | None = None,
    approved_view_sha256: str | None = None,
) -> str:
    """Write a correction ``pyaml_correct`` computed to the control target.

    Writes every setpoint of the record as one batch inside the control
    target's run lock, in read-write mode and only on the approval hook's
    record of the call, then waits for each readback to settle. Refuses,
    before any write, when the pyAML view changed since the correction was
    computed or a setpoint no longer reads its starting value within its
    settle bound; compute the correction again then.

    Args:
        record: The correction record's name, as ``pyaml_correct`` returned it.
        approved_target: Set by the approval hook; a value you pass is
            overwritten.
        approved_view_sha256: Set by the approval hook; a value you pass is
            overwritten.

    Returns:
        JSON: ``record``, ``tool``, ``model``, ``completed``, ``moved`` (each
        ``{address, before}``, the value before the call) and, for a run that
        did not complete, ``error``.
    """
    from osprey.mcp_server.python_executor.tools._response_builder import (
        SUBSYSTEM,
        _note_writes,
        _raise_failure,
    )
    from osprey.utils.config_paths import resolve_config_dir

    enforce_posture_clamp(_EXECUTION_MODE, tool=TOOL_NAME)
    protected_entries = await require_protected_paths(
        tool=TOOL_NAME, execution_mode=_EXECUTION_MODE
    )
    stored = load_record(record)
    config_dir = resolve_config_dir()
    if config_dir is None:
        _refuse("no rendered config.yml to read the pyAML view from", "Run `osprey build`.")
    view = resolve_model_view(stored["model"], config_path=Path(config_dir) / _CONFIG_FILE)
    script = build_apply_script(
        ApplyScript(
            record=stored,
            render_root=str(view.render_root),
            view_path=view.view_path,
            approved_view_sha256=approved_view_sha256,
        )
    )
    exec_result, _patterns = await run_gated_execution(
        tool=TOOL_NAME,
        code=script,
        description=f"pyaml_apply {stored['tool']} on {view.model}, record {record}",
        execution_mode=_EXECUTION_MODE,
        notify=notify_agent_activity_async,
        approved_target=approved_target,
        approved_view_sha256=approved_view_sha256,
        code_review=False,
        protected_entries=protected_entries,
    )
    _note_writes(exec_result)

    line = result_line(exec_result.stdout, APPLY_TAG)
    payload: dict[str, Any] = {"tool": TOOL_NAME, "record": record}
    if line is None:
        written = list(exec_result.written_channels)
        payload["written_channels"] = written
        if exec_result.success:
            make_error(
                "execution_error",
                "The correction script ended without a result.",
                ["Report this; the correction script and its reader disagree."],
                details={**payload, "subsystem": SUBSYSTEM, "kind": "script_error"},
            )
        attempted = (
            f"It attempted writes to {', '.join(written)}, left where the run stopped."
            if written
            else "It attempted no writes."
        )
        _raise_failure(exec_result, f"{attempted}\n{exec_result.stderr or ''}".rstrip(), payload)
        raise AssertionError("unreachable: _raise_failure always raises")
    if "refused" in line:
        _refuse(
            str(line["refused"]),
            "Nothing was written; run pyaml_correct again and apply the new record.",
        )
    result: dict[str, Any] = {
        "record": record,
        "tool": stored["tool"],
        "model": stored["model"],
        "completed": bool(line.get("completed")),
        "moved": _moved(line),
    }
    if line.get("error"):
        result["error"] = str(line["error"])
    return json.dumps(result)
