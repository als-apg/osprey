"""MCP tool: pyaml_correct — compute one pyAML correction and store it as a record.

The tool is registered on the ``python`` server when the render records a pyAML
view, through :func:`register`. One call:

1. resolves the model to its pyAML view and checks the request: the correction,
   the target, and the present values, which a chromaticity correction takes
   from the call (``measured``, the result of ``pyaml_measure chromaticity``)
   because pyAML reads the chromaticity by stepping the RF;
2. renders the compute script
   (:func:`~._pyaml_correction.build_correct_script`) and runs it through
   :func:`~._execution_gates.run_gated_execution` in ``readonly`` mode. A
   readonly run holds no run lock, so pyAML's writes refuse
   (:data:`pyaml_cs_osprey._run.OUTSIDE_A_RUN`), and the sandbox's connector
   refuses every write; the run reads the tune monitor and the setpoints;
3. stores what the script printed as a correction record
   (:func:`~._pyaml_correction.store_record`) and returns it with its name,
   which ``pyaml_apply`` takes.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Literal, NoReturn

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.mcp_server.python_executor.tools._execution_gates import (
    enforce_posture_clamp,
    require_protected_paths,
    run_gated_execution,
)
from osprey.mcp_server.python_executor.tools._pyaml_correction import (
    CORRECT_TAG,
    CORRECTIONS,
    RECORD_FIELDS,
    CorrectScript,
    build_correct_script,
    finite_pair,
    result_line,
    store_record,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_args import resolve_model_view

logger = logging.getLogger("osprey.mcp_server.tools.pyaml_correct")

__all__ = ["TOOL_NAME", "pyaml_correct", "register"]

#: The tool's name as the agent knows it (``mcp__python__pyaml_correct``).
TOOL_NAME = "pyaml_correct"

#: The compute step only reads, so it always runs readonly.
_EXECUTION_MODE = "readonly"

#: The rendered config's file name in the render root.
_CONFIG_FILE = "config.yml"


def register(server: Any) -> None:
    """Add ``pyaml_correct`` to ``server``."""
    server.tool(pyaml_correct, name="pyaml_correct")


def _refuse(message: str, suggestion: str) -> NoReturn:
    make_error("validation_error", message, [suggestion])


def _checked_record(line: dict[str, Any]) -> dict[str, Any]:
    """The printed record, refused unless every field is there and every number finite."""
    from osprey.mcp_server.python_executor.tools._response_builder import SUBSYSTEM

    missing = [name for name in RECORD_FIELDS if name not in line]
    rows = line.get("setpoints")
    numbers = [*(line.get("present") or []), *(line.get("predicted") or [])]
    if isinstance(rows, list):
        for row in rows:
            numbers.extend(row.get(key) for key in ("before", "after") if isinstance(row, dict))
    finite = all(
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        for value in numbers
    )
    if missing or not isinstance(rows, list) or not rows or not finite:
        make_error(
            "execution_error",
            "The correction script printed no usable record.",
            ["Report this; the correction script and its reader disagree."],
            details={"tool": TOOL_NAME, "subsystem": SUBSYSTEM, "kind": "script_error"},
        )
    return {name: line[name] for name in RECORD_FIELDS}


async def pyaml_correct(
    tool: Literal["tune", "chromaticity"],
    target: list[float],
    model: str | None = None,
    measured: list[float] | None = None,
) -> str:
    """Compute one pyAML correction and store it as a record; nothing is written.

    Runs read-only: it reads the setpoints (and for a tune correction the tune
    monitor), computes the strength change pyAML's correction tool proposes
    from the view's response matrix, and stores the proposal as a correction
    record. Show the numbers, then pass the record to ``pyaml_apply``.

    Args:
        tool: ``tune`` moves the tune quadrupoles, ``chromaticity`` the
            chromaticity sextupoles.
        target: The horizontal and vertical values to correct to.
        model: The model corrected; omit when exactly one model has a pyAML view.
        measured: The present chromaticity ``[x, y]``, from a ``pyaml_measure``
            ``chromaticity`` result; required for ``chromaticity``, refused for
            ``tune``, which reads the tune monitor.

    Returns:
        JSON: ``record`` (the name ``pyaml_apply`` takes), ``tool``, ``model``,
        ``view_sha256``, ``array``, ``present``, ``present_from``, ``target``,
        ``predicted`` and ``setpoints``, one entry per magnet with ``magnet``,
        ``address``, ``before`` and ``after`` (the setpoint in its channel's
        unit), ``strength_before`` and ``strength_after`` (in
        ``strength_unit``).
    """
    from osprey.mcp_server.python_executor.tools._response_builder import (
        SUBSYSTEM,
        _raise_failure,
    )
    from osprey.utils.config_paths import resolve_config_dir

    enforce_posture_clamp(_EXECUTION_MODE, tool=TOOL_NAME)
    protected_entries = await require_protected_paths(
        tool=TOOL_NAME, execution_mode=_EXECUTION_MODE
    )
    if tool not in CORRECTIONS:
        _refuse(f"tool must be one of {', '.join(CORRECTIONS)}; got {tool!r}", "Pass tool 'tune'.")
    checked_target = finite_pair(target, "target")
    if tool == "chromaticity" and measured is None:
        _refuse(
            "a chromaticity correction needs the present chromaticity, and pyAML reads it "
            "by stepping the RF",
            "Run pyaml_measure chromaticity and pass its chromaticity as measured.",
        )
    if tool == "tune" and measured is not None:
        _refuse(
            "a tune correction reads the present tune from the tune monitor",
            "Omit measured for tool 'tune'.",
        )
    checked_measured = None if measured is None else finite_pair(measured, "measured")

    config_dir = resolve_config_dir()
    if config_dir is None:
        _refuse("no rendered config.yml to read the pyAML view from", "Run `osprey build`.")
    view = resolve_model_view(model, config_path=Path(config_dir) / _CONFIG_FILE)
    script = build_correct_script(
        CorrectScript(
            tool=tool,
            model=view.model,
            render_root=str(view.render_root),
            view_path=view.view_path,
            target=checked_target,
            measured=checked_measured,
        )
    )
    exec_result, _patterns = await run_gated_execution(
        tool=TOOL_NAME,
        code=script,
        description=f"pyaml_correct {tool} on {view.model}",
        execution_mode=_EXECUTION_MODE,
        notify=notify_agent_activity_async,
        code_review=False,
        protected_entries=protected_entries,
    )
    line = result_line(exec_result.stdout, CORRECT_TAG)
    if line is None:
        payload: dict[str, Any] = {"tool": TOOL_NAME}
        if exec_result.success:
            make_error(
                "execution_error",
                "The correction script ended without a result.",
                ["Report this; the correction script and its reader disagree."],
                details={**payload, "subsystem": SUBSYSTEM, "kind": "script_error"},
            )
        _raise_failure(exec_result, exec_result.stderr or "", payload)
        raise AssertionError("unreachable: _raise_failure always raises")
    if "refused" in line:
        _refuse(str(line["refused"]), "Nothing was written; the correction was not computed.")
    record = _checked_record(line)
    name = store_record(record)
    return json.dumps({"record": name, **record})
