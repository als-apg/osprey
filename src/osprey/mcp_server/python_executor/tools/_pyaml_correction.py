"""What ``pyaml_correct`` and ``pyaml_apply`` share: the correction record and the two scripts.

A correction is two calls. ``pyaml_correct`` runs the compute step of one pyAML
correction tool in a readonly sandbox (:func:`build_correct_script`) and stores
what it proposes as a correction record (:func:`store_record`). ``pyaml_apply``
reads the record back (:func:`load_record`) and writes it in a readwrite sandbox
under the control target's run lock (:func:`build_apply_script`).

The record is a JSON object (:data:`RECORD_FIELDS`):

* ``tool``: the correction, one of :data:`CORRECTIONS`;
* ``model``, ``view_sha256``: the model and the digest of the pyAML view the
  compute step loaded;
* ``array``: the pyAML magnet array the correction writes;
* ``present``, ``target``, ``predicted``: the horizontal and vertical values
  before, asked for, and predicted by the view's response matrix after;
* ``present_from``: ``"tune monitor"`` when the compute step read ``present``,
  ``"measured"`` when the call passed it;
* ``setpoints``: one entry per magnet of the array, in array order:
  ``magnet`` (its pyAML name), ``address``, ``before`` and ``after`` (the
  setpoint in its channel's unit), ``strength_before`` and ``strength_after``
  (the integrated strength pyAML works in, in ``strength_unit``);
* ``strength_unit``.

``pyaml_measure_preview`` stores a second kind of record the same way, for
a measurement that writes shared supplies (:data:`PREVIEW_FIELDS`);
``pyaml_measure`` reads it back.

A record is stored under the sha256 of its bytes, in :data:`CORRECTIONS_DIR` of
the acting identity's state directory, where the approval hook reads it for its
prompt. The name is the digest, so a call naming a record names exactly the
numbers stored under it: :func:`load_record` refuses bytes whose digest is not
the name.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from osprey.mcp_server.errors import make_error
from osprey.mcp_server.python_executor.tools._pyaml_view_script import VIEW_PRELUDE, literals
from osprey_connectors.safety_file import SHARED_FILE_MODE, atomic_replace

__all__ = [
    "APPLY_TAG",
    "CORRECTIONS",
    "CORRECTIONS_DIR",
    "CORRECT_TAG",
    "PRESENT_FROM_MEASURED",
    "PRESENT_FROM_MONITOR",
    "PREVIEW_FIELDS",
    "PREVIEW_TOOL",
    "RECORD_FIELDS",
    "ApplyScript",
    "CorrectScript",
    "build_apply_script",
    "build_correct_script",
    "finite_pair",
    "load_record",
    "result_line",
    "store_record",
]

#: The corrections ``pyaml_correct`` computes, each named as pyAML's tool holder
#: names its default tool (``sr.live.tool.tune``).
CORRECTIONS = ("tune", "chromaticity")

#: The directory of the acting identity's state directory records are stored in.
#: Restated in ``osprey_approval.py`` (``_PYAML_CORRECTIONS_DIR``), which the
#: approval prompt reads records from; ``tests/hooks/test_approval_hook.py``
#: pins the two equal.
CORRECTIONS_DIR = "pyaml_corrections"

#: The tags of the two scripts' one result line.
CORRECT_TAG = "OSPREY_PYAML_CORRECT"
APPLY_TAG = "OSPREY_PYAML_APPLY"

#: Where a record's ``present`` came from.
PRESENT_FROM_MONITOR = "tune monitor"
PRESENT_FROM_MEASURED = "measured"

#: The fields every record holds.
RECORD_FIELDS = (
    "tool",
    "model",
    "view_sha256",
    "array",
    "present",
    "present_from",
    "target",
    "predicted",
    "setpoints",
    "strength_unit",
)

#: The fields of the record ``pyaml_measure_preview`` stores for a measurement
#: that writes shared supplies: ``tool`` is :data:`PREVIEW_TOOL`, ``kind``,
#: ``model`` and ``view_sha256`` name the measurement and the view it was
#: computed on, ``modulation``, ``by`` and ``correctors`` are the request as
#: resolved (``correctors`` the device ids given, or ``None`` for every
#: corrector), ``deltas`` is the step of each corrector, and ``shared_supplies`` has
#: one entry per shared supply the measurement writes: ``address``, ``before``
#: (the setpoint it holds) and ``after`` (the setpoint pyAML's split of its
#: magnet's present strengths gives it), in the channel's ``unit`` (``""``
#: where the channel states none).
PREVIEW_FIELDS = (
    "tool",
    "kind",
    "model",
    "view_sha256",
    "modulation",
    "by",
    "correctors",
    "deltas",
    "shared_supplies",
)

#: The ``tool`` of a preview record.
PREVIEW_TOOL = "measure"

#: A record's name: the sha256 of its bytes, in lowercase hex.
_RECORD_NAME = re.compile(r"[0-9a-f]{64}")


def _refuse(message: str, suggestion: str) -> NoReturn:
    make_error("validation_error", message, [suggestion])


def _directory() -> Path:
    from osprey.mcp_server.control_system.target_state import state_dir

    return state_dir() / CORRECTIONS_DIR


def store_record(record: Mapping[str, Any]) -> str:
    """Store ``record`` under the digest of its bytes; the digest.

    The bytes are the record as sorted, indented JSON with every value finite,
    so one record is always stored under one name.
    """
    data = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    name = hashlib.sha256(data).hexdigest()
    directory = _directory()
    directory.mkdir(parents=True, exist_ok=True)
    atomic_replace(directory / f"{name}.json", data, mode=SHARED_FILE_MODE)
    return name


def load_record(name: object, *, preview: bool = False) -> dict[str, Any]:
    """The record stored under ``name``: a correction, or with ``preview`` a measurement preview.

    Raises:
        fastmcp.exceptions.ToolError: A ``validation_error`` envelope when
            ``name`` is not a record name, no record is stored under it, its
            bytes do not hash to it, or it is not a record of the kind asked for.
    """
    fields: tuple[str, ...]
    if preview:
        what, source, fields = "preview", "pyaml_measure_preview", PREVIEW_FIELDS
        again = "Call pyaml_measure_preview again and measure with the record it returns."
    else:
        what, source, fields = "correction", "pyaml_correct", RECORD_FIELDS
        again = "Call pyaml_correct again and apply the record it returns."
    if not isinstance(name, str) or not _RECORD_NAME.fullmatch(name):
        _refuse(f"record {name!r} is not a {what} record's name", again)
    path = _directory() / f"{name}.json"
    try:
        data = path.read_bytes()
    except OSError:
        _refuse(f"no {what} record {name} is stored", again)
    if hashlib.sha256(data).hexdigest() != name:
        _refuse(f"{what} record {name} differs from the one {source} stored", again)
    try:
        record = json.loads(data)
    except ValueError:
        _refuse(f"{what} record {name} is not JSON", again)
    if not isinstance(record, dict) or any(key not in record for key in fields):
        _refuse(f"{what} record {name} is not a {what} record", again)
    if preview and record["tool"] != PREVIEW_TOOL:
        _refuse(f"{what} record {name} is not a {what} record", again)
    return record


def result_line(stdout: str, tag: str) -> dict[str, Any] | None:
    """The JSON object of the last ``<tag> <json>`` line of ``stdout``, else ``None``."""
    found: dict[str, Any] | None = None
    for line in (stdout or "").splitlines():
        head, _, body = line.partition(" ")
        if head != tag:
            continue
        try:
            value = json.loads(body)
        except ValueError:
            continue
        if isinstance(value, dict):
            found = value
    return found


def finite_pair(value: object, name: str) -> list[float]:
    """``value`` as two finite numbers, refusing anything else, naming ``name``."""
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 2:
        _refuse(f"{name} must be two numbers, horizontal then vertical", f"Pass {name} as [x, y].")
    pair: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float) or not math.isfinite(item):
            _refuse(
                f"{name} must be two finite numbers; got {list(value)!r}", f"Pass {name} as [x, y]."
            )
        pair.append(float(item))
    return pair


# --- the compute step ---------------------------------------------------------------


@dataclass(frozen=True)
class CorrectScript:
    """What the compute script is rendered from.

    Attributes:
        tool: The correction, one of :data:`CORRECTIONS`.
        model: The model corrected.
        render_root: The directory holding the rendered ``config.yml``.
        view_path: The configuration's path under the render, as the facts
            record states it.
        target: The horizontal and vertical values asked for.
        measured: The present values the call passed, or ``None`` to read
            them from the tune monitor.
    """

    tool: str
    model: str
    render_root: str
    view_path: str
    target: Sequence[float]
    measured: Sequence[float] | None


def build_correct_script(script: CorrectScript) -> str:
    """Render the compute script; it runs readonly and writes nothing."""
    names: Mapping[str, object] = {
        "TOOL": script.tool,
        "MODEL": script.model,
        "RENDER_ROOT": script.render_root,
        "VIEW_PATH": script.view_path,
        "APPROVED_VIEW": None,
        "TARGET": [float(x) for x in script.target],
        "MEASURED": None if script.measured is None else [float(x) for x in script.measured],
        "PRESENT_FROM": PRESENT_FROM_MONITOR if script.measured is None else PRESENT_FROM_MEASURED,
        "RESULT_TAG": CORRECT_TAG,
    }
    header = "# pyaml_correct: generated by osprey; every value below is a JSON literal.\n"
    return header + literals(names) + _CORRECT_BODY


_CORRECT_BODY = (
    VIEW_PRELUDE
    + r'''

def magnets_of(tool):
    """The magnet array the correction moves."""
    return tool.quadrupoles if TOOL == "tune" else tool.sextupoles


def present_of(tool):
    """The present values: the tune monitor's reading, or the measured values passed."""
    if MEASURED is not None:
        return np.asarray(MEASURED, dtype=float)
    return np.asarray([finite(v, "the tune monitor's reading") for v in tool.readback()])


def main():
    root = execution_root()
    try:
        copy, digest = copy_view(root)
        holder = Accelerator.load(str(copy)).live
        try:
            tool = getattr(holder.tool, TOOL)
        except Exception:
            refuse(
                f"the pyAML view of {MODEL} has no {TOOL} correction; "
                "the notes of `osprey build` say why"
            )
        present = present_of(tool)
        dk = np.asarray(tool.correct(np.asarray(TARGET, dtype=float) - present), dtype=float)
        array = magnets_of(tool)
        magnets = list(array)
        strengths = np.asarray(array.strength.get(), dtype=float)
        if dk.shape != strengths.shape:
            refuse(f"the {TOOL} correction moves {dk.size} magnets; {array.get_name()} has {strengths.size}")
        after = strengths + dk
        rows = []
        for magnet, before_k, after_k in zip(magnets, strengths, after):
            model, reference = setpoint_of(magnet)
            address = reference.address
            rows.append(
                {
                    "magnet": magnet.get_name(),
                    "address": address,
                    "strength_before": finite(before_k, f"the strength of {address}"),
                    "strength_after": finite(after_k, f"the corrected strength of {address}"),
                    "after": setpoint_value(model, reference, after_k),
                }
            )
        readings = osprey.runtime.read_channels([row["address"] for row in rows])
        for row, reading in zip(rows, readings):
            row["before"] = finite(reading, f"the setpoint {row['address']}")
        matrix = np.asarray(tool.response_matrix, dtype=float)
        predicted = present + matrix @ dk
    except Refused as refusal:
        print(RESULT_TAG, json.dumps({"tool": TOOL, "refused": str(refusal)}), flush=True)
        return
    result = {
        "tool": TOOL,
        "model": MODEL,
        "view_sha256": digest,
        "array": array.get_name(),
        "present": [float(v) for v in present],
        "present_from": PRESENT_FROM,
        "target": [float(v) for v in TARGET],
        "predicted": [finite(v, "the predicted value") for v in predicted],
        "setpoints": rows,
        "strength_unit": str(array.strength.unit()),
    }
    print(RESULT_TAG, json.dumps(result), flush=True)


main()
'''
)


# --- the write ----------------------------------------------------------------------


@dataclass(frozen=True)
class ApplyScript:
    """What the write script is rendered from.

    Attributes:
        record: The correction record, as :func:`load_record` read it.
        render_root: The directory holding the rendered ``config.yml``.
        view_path: The configuration's path under the render.
        approved_view_sha256: The view digest the approval prompt showed, or
            ``None`` when nobody was asked.
    """

    record: Mapping[str, Any]
    render_root: str
    view_path: str
    approved_view_sha256: str | None


def build_apply_script(script: ApplyScript) -> str:
    """Render the write script; it runs readwrite under the target's run lock."""
    record = script.record
    names: Mapping[str, object] = {
        "MODEL": str(record["model"]),
        "RENDER_ROOT": script.render_root,
        "VIEW_PATH": script.view_path,
        "APPROVED_VIEW": script.approved_view_sha256,
        "RECORD_VIEW": str(record["view_sha256"]),
        "ARRAY": str(record["array"]),
        "SETPOINTS": [dict(row) for row in record["setpoints"]],
        "RESULT_TAG": APPLY_TAG,
    }
    header = "# pyaml_apply: generated by osprey; every value below is a JSON literal.\n"
    return header + literals(names) + _APPLY_BODY


_APPLY_BODY = (
    VIEW_PRELUDE
    + r'''
from pyaml_cs_osprey.device import settling
from pyaml_cs_osprey.run_tool import run_tool


def json_value(value):
    """A recorded setpoint value as JSON: a finite number, else its spelling."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return value if math.isfinite(number) else repr(number)
    return str(value)


def pairs(moved):
    """``[address, before]`` for every setpoint the call moved, in first-write order."""
    return [[str(address), json_value(before)] for address, before in moved.items()]


def first_line(exc):
    for line in str(exc).splitlines():
        if line.strip():
            return line.strip()
    return type(exc).__name__


def written_values(array):
    """The setpoint value pyAML writes for each row, checked against the row.

    Each row's address is its magnet's setpoint, and the value its
    ``strength_after`` writes there is its ``after`` within the setpoint's
    bound; any row that disagrees refuses the record before anything is written.
    """
    after = {row["address"]: finite(row["after"], f"the setpoint {row['address']}") for row in SETPOINTS}
    bounds = bounds_of(after)
    disagree = []
    for magnet, row in zip(array, SETPOINTS):
        model, reference = setpoint_of(magnet)
        if reference.address != row["address"]:
            disagree.append(
                f"{row['magnet']} is set at {reference.address}, the record names {row['address']}"
            )
            continue
        strength = finite(row["strength_after"], f"the corrected strength of {row['address']}")
        value = setpoint_value(model, reference, strength)
        if not agrees(bounds, row["address"], after[row["address"]], value):
            disagree.append(
                f"{row['address']} would be written {value!r}, the record shows {after[row['address']]!r}"
            )
    return disagree


def stale():
    """Each setpoint that no longer holds the record's starting value, as a sentence.

    A setpoint holds it when it reads within its settle bound of it, the rule
    :func:`agrees` states.
    """
    addresses = [row["address"] for row in SETPOINTS]
    before = {row["address"]: float(row["before"]) for row in SETPOINTS}
    bounds = bounds_of(before)
    readings = osprey.runtime.read_channels(addresses)
    moved = []
    for address, reading in zip(addresses, readings):
        held = before[address]
        number = finite(reading, f"the setpoint {address}")
        if not agrees(bounds, address, held, number):
            moved.append(f"{address} reads {number!r}, the record started from {held!r}")
    return moved


def main():
    root = execution_root()
    try:
        copy, digest = copy_view(root)
        if digest != RECORD_VIEW:
            refuse(f"the pyAML view of {MODEL} changed since the correction was computed")
        holder = Accelerator.load(str(copy)).live
        try:
            array = holder.magnet.get_array(ARRAY)
        except Exception:
            refuse(f"the pyAML view of {MODEL} has no magnet array {ARRAY}")
        names = [magnet.get_name() for magnet in array]
        if names != [row["magnet"] for row in SETPOINTS]:
            refuse(f"the magnets of {ARRAY} are not the ones the correction was computed for")
        disagree = written_values(array)
        if disagree:
            refuse(
                "the record's setpoints are not what its strengths write: " + "; ".join(disagree)
            )
        moved = stale()
        if moved:
            refuse(
                "the machine moved since the correction was computed: " + "; ".join(moved)
            )
        strengths = np.asarray([float(row["strength_after"]) for row in SETPOINTS], dtype=float)
    except Refused as refusal:
        print(RESULT_TAG, json.dumps({"refused": str(refusal)}), flush=True)
        return
    try:
        with settling():
            run = run_tool(array.strength.set, strengths)
    except BaseException as exc:
        result = {
            "completed": False,
            "moved": pairs(getattr(exc, "moved_setpoints", None) or {}),
            "error": first_line(exc),
        }
        print(RESULT_TAG, json.dumps(result), flush=True)
        raise
    print(
        RESULT_TAG,
        json.dumps({"completed": run.completed, "moved": pairs(run.moved)}),
        flush=True,
    )


main()
'''
)
