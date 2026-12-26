"""MCP tool: pyaml_measure_preview — what a measurement would write to shared supplies.

The tool is registered on the ``python`` server when the render records a pyAML
view, through :func:`register`. A measurement that steps a strength of a magnet
set from shared supplies writes every supply of the magnet, and its first step
moves each to pyAML's split of the magnet's strengths. Such a measurement is
two calls, as a correction is (``pyaml_correct``, ``pyaml_apply``). One call
here:

1. resolves the request exactly as ``pyaml_measure`` does
   (:func:`~._pyaml_measure_args.resolve_measure_args`);
2. renders the measurement script as a preview
   (:func:`~._pyaml_measure_script.build_measure_script`) and runs it through
   :func:`~._execution_gates.run_gated_execution` in ``readonly`` mode: the
   script sizes every step and refuses what the measurement would refuse, then
   prints each shared supply with the setpoint it holds and the one the first
   step's split gives it, and steps nothing;
3. stores what the script printed as a preview record
   (:func:`~._pyaml_correction.store_record`, the store correction records
   are in) and returns it with its name, which ``pyaml_measure`` takes as
   ``record``. The approval prompt of that call shows the record's numbers.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Literal

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.mcp_server.python_executor.tools._execution_gates import (
    enforce_posture_clamp,
    require_protected_paths,
    run_gated_execution,
)
from osprey.mcp_server.python_executor.tools._pyaml_correction import (
    PREVIEW_FIELDS,
    PREVIEW_TOOL,
    result_line,
    store_record,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_args import (
    MeasureArgs,
    resolve_measure_args,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_script import (
    PREVIEW_TAG,
    build_measure_script,
)

logger = logging.getLogger("osprey.mcp_server.tools.pyaml_measure_preview")

__all__ = ["TOOL_NAME", "pyaml_measure_preview", "register", "request_of"]

#: The tool's name as the agent knows it (``mcp__python__pyaml_measure_preview``).
TOOL_NAME = "pyaml_measure_preview"

#: A preview only reads, so it always runs readonly.
_EXECUTION_MODE = "readonly"

#: The rendered config's file name in the render root.
_CONFIG_FILE = "config.yml"


def request_of(args: MeasureArgs) -> dict[str, Any]:
    """The stepping a resolved request asks for, as a preview record states it."""
    return {
        "modulation": args.modulation,
        "by": args.by,
        "correctors": None if args.correctors is None else list(args.correctors),
    }


def register(server: Any) -> None:
    """Add ``pyaml_measure_preview`` to ``server``."""
    server.tool(pyaml_measure_preview, name="pyaml_measure_preview")


def _checked_record(line: dict[str, Any], args: MeasureArgs) -> dict[str, Any]:
    """The printed preview as a record, refused unless every supply has two finite setpoints.

    The record carries the request as resolved, so the measurement that names
    it is held to the same stepping.
    """
    from osprey.mcp_server.python_executor.tools._response_builder import SUBSYSTEM

    record = {"tool": PREVIEW_TOOL, **line, **request_of(args)}
    rows = record.get("shared_supplies")
    usable = (
        all(name in record for name in PREVIEW_FIELDS)
        and isinstance(rows, list)
        and bool(rows)
        and all(
            isinstance(row, dict)
            and isinstance(row.get("address"), str)
            and all(
                isinstance(row.get(key), int | float)
                and not isinstance(row.get(key), bool)
                and math.isfinite(row[key])
                for key in ("before", "after")
            )
            for row in rows
        )
    )
    if not usable:
        make_error(
            "execution_error",
            "The preview script printed no usable record.",
            ["Report this; the measurement script and its reader disagree."],
            details={"tool": TOOL_NAME, "subsystem": SUBSYSTEM, "kind": "script_error"},
        )
    return {name: record[name] for name in PREVIEW_FIELDS}


async def pyaml_measure_preview(
    kind: str,
    model: str | None = None,
    correctors: list[str] | None = None,
    modulation: Literal["bipolar", "unipolar"] | None = None,
    by: Literal["magnet", "group"] | None = None,
) -> str:
    """Compute what a measurement would write to shared supplies; nothing is written.

    A magnet set from shared supplies has no setpoint per strength: pyAML sets
    one of its strengths by writing every supply of the magnet, and the first
    step moves each to pyAML's split of the magnet's strengths. Runs
    read-only with the arguments the measurement will take, sizes its steps,
    and stores each such supply's present setpoint and the one that split
    gives it as a preview record. Show the numbers, then pass the record to
    ``pyaml_measure`` with the same arguments. A measurement that writes no
    shared supply needs no preview and is refused here.

    Args:
        kind: The measurement kind, as ``pyaml_measure`` takes it.
        model: The model measured; omit when exactly one model has a pyAML view.
        correctors: Corrector device ids to step; omit for every corrector.
        modulation: As ``pyaml_measure`` takes it.
        by: As ``pyaml_measure`` takes it.

    Returns:
        JSON: ``record`` (the name ``pyaml_measure`` takes), ``tool``
        (``measure``), ``kind``, ``model``, ``view_sha256``, ``modulation``,
        ``by`` and ``correctors`` as resolved, ``deltas`` (the step of each
        corrector) and ``shared_supplies``, one entry per shared supply
        the measurement writes with ``address``, ``before`` and ``after`` (the
        setpoint in its channel's unit).
    """
    from osprey.mcp_server.python_executor.tools._response_builder import (
        SUBSYSTEM,
        _raise_failure,
    )
    from osprey.mcp_server.python_executor.tools.pyaml_measure import (
        _description,
        _refuse,
        _script,
        _timeout,
    )
    from osprey.utils.config_paths import resolve_config_dir
    from osprey_connectors.workspace import load_osprey_config

    enforce_posture_clamp(_EXECUTION_MODE, tool=TOOL_NAME)
    protected_entries = await require_protected_paths(
        tool=TOOL_NAME, execution_mode=_EXECUTION_MODE
    )
    config_dir = resolve_config_dir()
    if config_dir is None:
        _refuse("no rendered config.yml to read the pyAML view from", "Run `osprey build`.")
    args = resolve_measure_args(
        kind,
        model,
        correctors,
        modulation,
        by,
        config_path=Path(config_dir) / _CONFIG_FILE,
        timeout=_timeout(load_osprey_config()),
    )
    script = build_measure_script(_script(args, None, preview=True))
    exec_result, _patterns = await run_gated_execution(
        tool=TOOL_NAME,
        code=script,
        description=f"preview of {_description(args)}",
        execution_mode=_EXECUTION_MODE,
        notify=notify_agent_activity_async,
        code_review=False,
        protected_entries=protected_entries,
    )
    line = result_line(exec_result.stdout, PREVIEW_TAG)
    if line is None:
        payload: dict[str, Any] = {"tool": TOOL_NAME}
        if exec_result.success:
            make_error(
                "execution_error",
                "The preview script ended without a result.",
                ["Report this; the measurement script and its reader disagree."],
                details={**payload, "subsystem": SUBSYSTEM, "kind": "script_error"},
            )
        _raise_failure(exec_result, exec_result.stderr or "", payload)
        raise AssertionError("unreachable: _raise_failure always raises")
    if "refused" in line:
        _refuse(str(line["refused"]), "Nothing was written; no preview was stored.")
    record = _checked_record(line, args)
    name = store_record(record)
    return json.dumps({"record": name, **record})
