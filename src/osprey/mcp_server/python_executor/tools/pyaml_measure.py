"""MCP tool: pyaml_measure — run one pyAML measurement on the control target.

The tool is registered on the ``python`` server when the render records a
pyAML view, through :func:`register`; importing this module registers nothing.
The ``kind`` the tool advertises lists the kinds of the render's facts table
``measurement_kinds`` that some measured model's measurement file lists, read
once at server start, so a kind a deployment package registers is callable by
name like a built-in one. That literal is deployment-wide, so the tool's
description lists each model's own kinds; a kind asked of a model whose file
does not list it is refused naming the model.

One call:

1. refuses when the session's posture refuses writes, before anything is read;
2. resolves the arguments against the render
   (:func:`~._pyaml_measure_args.resolve_measure_args`) and each corrector
   device to its pyAML magnet names through the view's one name mapping;
3. renders the measurement script (:func:`~._pyaml_measure_script.build_measure_script`)
   and runs it through :func:`~._execution_gates.run_gated_execution` in
   ``readwrite`` mode, so it meets every gate ``execute`` meets, carrying the
   approved target and view digest the approval hook set. ``pyaml_measure``
   is governed: every call runs only on the hook's record, a person's at
   ``asked`` or the write switch's at ``allowed``, bound to the view the
   record names (:func:`~osprey.mcp_server.python_executor.executor._check_approved_call`);
4. notes who the run wrote as and which channels it attempted on the call's
   audit record, then parses what the script printed, names every row, column
   and step by its device id and, where it has one, its address, and copies a completed run's saved
   measurement, read from the run's own execution folder under its fixed
   name, into the artifact store.

The response is a summary: names, shape, steps used and the view's digest,
never the matrix itself, which ``data_file`` and ``artifact_id`` point at.
Every result lists the setpoints the call moved with their values before the
call (``moved``), which of them were last written back to that value
(``restored``) and what it did not measure (``missing``), each mapped to
the text that stopped the run; a completed run's ``missing`` is ``{}``. A run that ends without a result
line, killed at its timeout above all, fails naming the channels it attempted
(``written_channels``).
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NoReturn

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.mcp_server.python_executor.tools._execution_gates import (
    enforce_posture_clamp,
    require_protected_paths,
    run_gated_execution,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_args import (
    TIMEOUT_KEY,
    MeasureArgs,
    resolve_measure_args,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_result import (
    MeasureResultError,
    label_result,
    measure_labels,
    parse_measure_result,
)
from osprey.mcp_server.python_executor.tools._pyaml_measure_script import (
    MeasureScript,
    build_measure_script,
)

logger = logging.getLogger("osprey.mcp_server.tools.pyaml_measure")

__all__ = ["TOOL_NAME", "pyaml_measure", "register"]

#: The tool's name as the agent knows it (``mcp__python__pyaml_measure``).
TOOL_NAME = "pyaml_measure"

#: A measurement steps setpoints, so it always runs in write mode.
_EXECUTION_MODE = "readwrite"

#: The rendered config's file name in the render root.
_CONFIG_FILE = "config.yml"

#: The measurement-file keys the script waits and averages by, with the value
#: an unstated key takes.
_SETTLE_KEYS: dict[str, float | int] = {
    "sleep_between_step": 0.0,
    "n_avg_meas": 1,
    "sleep_between_meas": 0.0,
}


def register(server: Any, render_root: Path) -> None:
    """Add ``pyaml_measure`` to ``server``, its ``kind`` listing the render's kinds.

    Args:
        server: The FastMCP server to register on; nothing else is touched.
        render_root: The directory holding the rendered ``config.yml``, whose
            facts name the kinds.
    """
    server.tool(advertised(render_root), name="pyaml_measure")


def advertised(render_root: Path) -> Any:
    """:func:`pyaml_measure` with its ``kind`` annotated by the render's kinds.

    ``kind`` lists the kinds some measured model lists
    (:func:`~._pyaml_measure_args.offered_kinds`), and the description adds
    each model's own (:func:`~._pyaml_measure_args.model_kinds`), so no model
    is offered a kind its measurement file leaves out. A render where no model
    lists a kind advertises ``kind`` as a string; the resolver refuses every
    value it is given.

    Raises:
        FacilityFileError: The render has no usable facts file and its facility
            file cannot be read or carries a header this reader does not read;
            registration refuses, and the message names the rebuild.
    """
    from osprey.facility.views.facts import read_facts
    from osprey.mcp_server.python_executor.tools._pyaml_measure_args import (
        model_kinds,
        offered_kinds,
    )

    facts = read_facts(Path(render_root), "")
    named = offered_kinds(facts)

    @functools.wraps(pyaml_measure)
    async def measure(*args: Any, **kwargs: Any) -> str:
        return await pyaml_measure(*args, **kwargs)

    signature = inspect.signature(pyaml_measure)
    annotation: Any = Literal.__getitem__(named) if named else str
    parameters = [
        parameter.replace(annotation=annotation) if parameter.name == "kind" else parameter
        for parameter in signature.parameters.values()
    ]
    measure.__signature__ = signature.replace(parameters=parameters)  # type: ignore[attr-defined]
    measure.__annotations__ = {**pyaml_measure.__annotations__, "kind": annotation}
    measure.__doc__ = _described(model_kinds(facts))
    return measure


#: The sentence of :func:`pyaml_measure`'s docstring the per-model kinds follow.
_KINDS_ANCHOR = "the pyaml-tools skill.\n"


def _described(per_model: dict[str, tuple[str, ...]]) -> str:
    """:func:`pyaml_measure`'s docstring with each measured model's own kinds listed."""
    doc = pyaml_measure.__doc__ or ""
    lines = [
        "",
        "    Each model measures only the kinds its measurement file lists; a kind",
        "    asked of any other model is refused:",
        "",
        *(f"    - {model}: {', '.join(own) or 'none'}" for model, own in per_model.items()),
    ]
    head, anchor, tail = doc.partition(_KINDS_ANCHOR)
    if not anchor:
        return doc + "\n".join(lines) + "\n"
    return head + anchor + "\n".join(lines) + "\n" + tail


def _refuse(message: str, suggestion: str) -> NoReturn:
    make_error("validation_error", message, [suggestion])


def _timeout(config: dict[str, Any]) -> object:
    """The configured sandbox timeout, defaulted the way the executor defaults it.

    An explicit null stays null, so the resolver refuses it by name; the
    executor refuses the same value too.
    """
    from osprey.utils.execution_method import DEFAULT_EXECUTION_TIMEOUT_SECONDS

    section, key = TIMEOUT_KEY.split(".")
    block = config.get(section) or {}
    return block.get(key, DEFAULT_EXECUTION_TIMEOUT_SECONDS)


def _facility(render_root: Path) -> dict[str, Any]:
    """The render's facility document, refused before any write when it cannot be read."""
    from osprey_facility import FACILITY_FILE
    from osprey_facility.errors import FacilityFileError
    from osprey_facility.reading import load_facility

    path = render_root / FACILITY_FILE
    remedy = "Run `osprey build`; the facility file is written by the build."
    try:
        return load_facility(path)
    except FileNotFoundError:
        _refuse(f"{path} does not exist", remedy)
    except FacilityFileError as exc:
        _refuse(str(exc), remedy)


def _script(
    args: MeasureArgs,
    approved_view_sha256: str | None,
    *,
    preview: bool = False,
    record_supplies: list[dict[str, Any]] | None = None,
) -> MeasureScript:
    """The script inputs: the request plus the names and waits the render states."""
    from osprey.facility.views.pyaml import view_names
    from osprey_facility.records import FacilityRecords

    document = _facility(args.render_root)
    record: dict[str, Any] = next(
        (entry for entry in document.get("models") or [] if entry.get("name") == args.model), {}
    )
    measurement = record.get("measurement") or {}
    names = None
    if args.correctors is not None:
        mapping = view_names(FacilityRecords(document), args.model)
        stepped = _array_members(args, mapping.arrays)
        names = []
        for wanted in args.correctors:
            found = [
                name
                for (device, _), name in mapping.magnets.items()
                if device == wanted and name in stepped
            ]
            if not found:
                _refuse(
                    f"{wanted} is no magnet of {args.model}'s corrector arrays",
                    f"Use the corrector devices of {args.model}'s pyAML view.",
                )
            names.extend(found)
    waits = {key: measurement.get(key, default) for key, default in _SETTLE_KEYS.items()}
    return MeasureScript(
        kind=args.kind,
        model=args.model,
        modulation=args.modulation,
        by=args.by,
        corrector_names=names,
        render_root=str(args.render_root),
        view_path=args.view_path,
        approved_view_sha256=approved_view_sha256,
        settle=float(waits["sleep_between_step"]),
        n_avg_meas=int(waits["n_avg_meas"]),
        sleep_between_meas=float(waits["sleep_between_meas"]),
        plan=args.plan,
        shared_supplies=args.shared_supplies,
        preview=preview,
        record_supplies=record_supplies,
    )


def _preview_supplies(record: str | None, args: MeasureArgs) -> list[dict[str, Any]] | None:
    """The ``shared_supplies`` of the preview record a call named, refused unless it is of this call."""
    from osprey.mcp_server.python_executor.tools._pyaml_correction import load_record

    if record is None:
        return None
    stored = load_record(record, preview=True)
    again = "Run pyaml_measure_preview with the arguments of this call and pass its record."
    from osprey.mcp_server.python_executor.tools.pyaml_measure_preview import request_of

    asked_for = {"kind": args.kind, "model": args.model, **request_of(args)}
    for key, asked in asked_for.items():
        if stored[key] != asked:
            _refuse(f"preview record {record} is of {key} {stored[key]}, not {asked}", again)
    if stored["view_sha256"] != args.view_sha256:
        _refuse(
            f"the pyAML view of {args.model} changed since preview record {record} was computed",
            again,
        )
    rows = stored["shared_supplies"]
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        _refuse(f"preview record {record} is not a preview record", again)
    return rows


def _array_members(args: MeasureArgs, arrays: Mapping[str, str]) -> set[str]:
    """The magnets of the arrays the kind's corrector roles name, as the view lists them.

    A device that steers both planes has one magnet per plane; a step of it
    writes the plane of each array it is a member of and no other, which is
    what the approval prompt lists for it.
    """
    from osprey_connectors import yaml_loader

    configuration = yaml_loader.safe_load(args.config_path.read_text(encoding="utf-8")) or {}
    wanted = {arrays[role] for role in args.corrector_roles if role in arrays}
    return {
        str(member)
        for array in configuration.get("arrays") or []
        if str(array.get("name")) in wanted
        for member in array.get("elements") or []
    }


def _description(args: MeasureArgs) -> str:
    text = f"pyaml_measure {args.kind} on {args.model}, {args.modulation}"
    if args.by is not None:
        text += f", by {args.by}"
    if args.correctors:
        text += f", {len(args.correctors)} correctors"
    return text


def _raise_unparsed(
    exec_result: Any,
    error: MeasureResultError,
    kind: str,
    folder: Path | None,
    supplies: list[dict[str, Any]] | None = None,
) -> NoReturn:
    """Raise the envelope for a run that left no usable result line.

    The script saves its measurement only after the run completed, so a saved
    file in the run's folder means the setpoints moved and the data is kept:
    the envelope names that file and never reads as a refusal. A failed run
    could not list its setpoints, so its envelope names the channels it
    attempted (``written_channels``) and says it does not know which were
    written back; for a run on a preview record it also names each shared
    supply as the record has it (``shared_supplies``: address, before, after, unit).
    """
    from osprey.mcp_server.python_executor.tools._response_builder import (
        SUBSYSTEM,
        _raise_failure,
    )

    payload: dict[str, Any] = {"tool": TOOL_NAME, "parse_error": str(error)}
    saved = _measurement_file(kind, folder)
    message = f"The measurement script ended without a usable result: {error}"
    if saved is not None and saved.is_file():
        payload["data_file"] = str(saved)
        message = f"{message.rstrip('.')}. The measurement completed; its data is saved at {saved}."
    if exec_result.success:
        make_error(
            "execution_error",
            message,
            ["Report this; the measurement script and its parser disagree."],
            details={**payload, "subsystem": SUBSYSTEM, "kind": "script_error"},
        )
    written = list(exec_result.written_channels)
    payload["written_channels"] = written
    held = ""
    if supplies:
        # A killed run wrote nothing back; the record says where the shared supplies were.
        payload["shared_supplies"] = [
            {key: row.get(key) for key in ("address", "before", "after", "unit")}
            for row in supplies
        ]
        held = "\nBefore the run the shared supplies held: " + ", ".join(
            f"{row.get('address')} {row.get('before')!r}" for row in supplies
        )
    stderr = exec_result.stderr or ""
    _raise_failure(exec_result, f"{_attempted(written)}{held}\n{stderr}".rstrip(), payload)
    raise AssertionError("unreachable: _raise_failure always raises")


#: How many attempted channels a failure names before it gives only their count.
_MAX_NAMED_CHANNELS = 20


def _attempted(channels: list[str]) -> str:
    """The sentence a failed run's envelope says about the channels it attempted."""
    if not channels:
        return "The run ended before it could list its setpoints; it attempted no writes."
    named = (
        ", ".join(channels) if len(channels) <= _MAX_NAMED_CHANNELS else f"{len(channels)} channels"
    )
    return (
        "The run ended before it could list its setpoints; it attempted writes to "
        f"{named}, and did not report which it wrote back."
    )


def _measurement_file(kind: str, folder: Path | None) -> Path | None:
    """Where the script of a ``kind`` run in ``folder`` saves its measurement."""
    if folder is None:
        return None
    return Path(folder).resolve() / f"pyaml_measure_{kind}.json"


def _save_measurement(result: dict[str, Any], args: MeasureArgs, folder: Path | None) -> None:
    """Copy a completed run's saved measurement into the artifact store.

    The file read is the one the run's own execution folder holds under the
    script's fixed name, never a path the script printed: a printed
    ``data_file`` naming any other path is refused, nothing is read or saved,
    and the result says so under ``data_file_refused``.
    """
    printed = result.get("data_file")
    if not printed:
        return
    path = _measurement_file(args.kind, folder)
    if path is None or str(printed) != str(path):
        result["data_file"] = None
        result["data_file_refused"] = (
            f"measurement file not saved: the run named {printed}, "
            f"not pyaml_measure_{args.kind}.json in its own execution folder"
        )
        return
    try:
        from osprey.stores.artifact_manifest import read_collected_file
        from osprey.stores.artifact_store import get_artifact_store

        entry = get_artifact_store().save_file(
            file_content=read_collected_file(path),
            filename=path.name,
            artifact_type="json",
            title=f"pyAML {args.kind} measurement of {args.model}",
            description=_description(args),
            mime_type="application/json",
            tool_source=TOOL_NAME,
            metadata={
                "kind": args.kind,
                "model": args.model,
                "modulation": args.modulation,
                "by": args.by,
                "sha256": result.get("sha256"),
            },
        )
    except Exception:
        logger.warning("Could not save %s to the artifact store", path, exc_info=True)
        return
    result["artifact_id"] = entry.id


async def pyaml_measure(
    kind: str,
    model: str | None = None,
    correctors: list[str] | None = None,
    modulation: Literal["bipolar", "unipolar"] | None = None,
    by: Literal["magnet", "group"] | None = None,
    record: str | None = None,
    approved_target: str | None = None,
    approved_view_sha256: str | None = None,
) -> str:
    """Measure a response matrix or the chromaticity with pyAML on the control target.

    Steps setpoints on the machine inside the control target's run lock, so
    every call runs in read-write mode and only on the approval hook's record
    of it, bound to the pyAML view the record names. A measurement
    pyAML's own tool runs writes the setpoint it was stepping back to its
    value before the measurement when it stops or fails; one OSPREY steps
    itself (unipolar ``orm`` and ``dispersion``, ``trm`` and ``crm`` by
    group) and every killed run leave each setpoint where it stopped. Every
    result lists the
    setpoints the call moved with their values before the call (``moved``)
    and which of them were last written back to that value (``restored``).
    The model's pyAML
    view is ``data/pyaml/<model>/configuration.yaml``; each step is sized so
    no setpoint's largest single write exceeds half its limits.yaml max_step.

    The kinds this deployment measures, and what each steps, are listed in
    the pyaml-tools skill.

    Args:
        kind: The measurement kind; one of the kinds the measured model lists.
        model: The model measured; omit when exactly one model has a pyAML view.
        correctors: Corrector device ids to step, for a kind that steps
            correctors; omit for every corrector.
        modulation: ``bipolar`` steps each setting to both sides of its present
            value, ``unipolar`` to one; omit for bipolar, or for unipolar with
            ``by`` ``group``.
        by: ``magnet`` steps one magnet per column, ``group`` steps every magnet
            of the group by the same integrated strength as one column (a
            kind that takes ``by`` only); group stepping is unipolar and refuses
            ``bipolar``; omit for magnet.
        record: The preview record's name, as ``pyaml_measure_preview``
            returned it; required when the measurement writes shared supplies
            of a magnet, refused otherwise.
        approved_target: Set by the approval hook; a value you pass is
            overwritten.
        approved_view_sha256: Set by the approval hook; a value you pass is
            overwritten.

    Returns:
        JSON summary: ``kind``, ``model``, ``completed``, ``sha256`` of the view,
        ``modulation`` (and ``by``), the steps used by device id or group, and for
        a completed run ``rows`` and ``columns`` named by device id and, where
        one exists, address (a corrector set from shared supplies has none),
        ``shape``, ``data_file`` and ``artifact_id``; a ``data_file`` that is not
        the run's own measurement file is answered as ``null`` with
        ``data_file_refused``; every result has ``moved``, each entry
        ``{address, device, before}``, ``restored``, the addresses of
        ``moved`` whose last write put ``before`` back (every other one is
        where the run left it), ``resplit``, each shared supply of a matrix
        magnet the first step moved to pyAML's split as
        ``{address, device, before, after}`` (the run writes each back when
        it completes, stops or fails), ``timed_out`` (``true``, only for a run the execution timeout
        stopped), ``not_restored``, present when a setpoint of ``moved`` is not
        back: each such address mapped to why, so it and ``restored`` cover
        ``moved``, and ``missing``:
        ``{}`` for a
        completed run; for a stopped run each device not measured,
        or the kind when none is left, mapped to the first line of what
        stopped the run, or ``null`` when nothing raised.
    """
    from osprey.mcp_server.python_executor.tools._response_builder import _note_writes
    from osprey.utils.config_paths import resolve_config_dir
    from osprey_connectors.workspace import load_osprey_config

    enforce_posture_clamp(_EXECUTION_MODE, tool=TOOL_NAME)
    protected_entries = await require_protected_paths(
        tool=TOOL_NAME, execution_mode=_EXECUTION_MODE
    )

    config_dir = resolve_config_dir()
    if config_dir is None:
        _refuse("no rendered config.yml to read the pyAML view from", "Run `osprey build`.")
    config = load_osprey_config()
    args = resolve_measure_args(
        kind,
        model,
        correctors,
        modulation,
        by,
        config_path=Path(config_dir) / _CONFIG_FILE,
        timeout=_timeout(config),
    )
    supplies = _preview_supplies(record, args)
    script = build_measure_script(_script(args, approved_view_sha256, record_supplies=supplies))

    exec_result, _patterns = await run_gated_execution(
        tool=TOOL_NAME,
        code=script,
        description=_description(args),
        execution_mode=_EXECUTION_MODE,
        notify=notify_agent_activity_async,
        approved_target=approved_target,
        approved_view_sha256=approved_view_sha256,
        code_review=False,
        protected_entries=protected_entries,
    )
    _note_writes(exec_result)

    try:
        result = parse_measure_result(
            exec_result.stdout, args.kind, matrix=args.matrix, scalar=args.plan.get("scalar")
        )
    except MeasureResultError as error:
        _raise_unparsed(exec_result, error, args.kind, exec_result.execution_folder, supplies)

    if "refused" in result:
        make_error(
            "validation_error",
            result["refused"],
            ["Nothing was stepped; the measurement refused before any setpoint moved."],
            details={"kind": args.kind, "model": args.model},
        )

    labelled = label_result(result, measure_labels(args.render_root, args.model, args.config_path))
    from osprey.mcp_server.python_executor.executor import FAILURE_KIND_TIMEOUT

    if exec_result.failure_kind == FAILURE_KIND_TIMEOUT:
        # Stopped by the execution timeout, not by a person: the same call would stop again.
        labelled["timed_out"] = True
    _save_measurement(labelled, args, exec_result.execution_folder)
    return json.dumps(labelled)
