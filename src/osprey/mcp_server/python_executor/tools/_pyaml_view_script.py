"""What every pyAML sandbox script shares: its literal header and its view prelude.

A script the ``pyaml_measure``, ``pyaml_correct`` and ``pyaml_apply`` tools run is
one self-contained text: a header of JSON literals the tool renders
(:func:`literals`), :data:`VIEW_PRELUDE`, then the script's own body. The
prelude copies the model's pyAML view into the run's execution folder and
refuses, before any setpoint moves, unless the configuration's digest equals the
facts record's and, when the call was approved, the approved digest, and every
file the record lists equals its recorded digest. It names a magnet's one
setpoint and refuses a value that is not a finite number. A header names
``RENDER_ROOT``, ``MODEL``, ``VIEW_PATH`` and ``APPROVED_VIEW`` for it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

__all__ = ["VIEW_PRELUDE", "literal", "literals"]


def literal(value: object) -> str:
    """``value`` as a JSON literal that is also a Python literal of the same value.

    ``ensure_ascii`` keeps every string escape to ``\\" \\\\ \\n \\uXXXX``, all of
    which Python reads identically; ``None``, ``true`` and ``false`` are the JSON
    values Python spells differently, so a value holding one inside a container
    is embedded as ``json.loads`` of its JSON text.
    """
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    text = json.dumps(value, ensure_ascii=True)
    if isinstance(value, Mapping | list) and holds_json_word(value):
        return f"json.loads({json.dumps(text)})"
    return text


def holds_json_word(value: object) -> bool:
    """Whether a container holds ``None``, ``True`` or ``False`` anywhere."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, Mapping):
        return any(holds_json_word(item) for item in value.values())
    if isinstance(value, list | tuple):
        return any(holds_json_word(item) for item in value)
    return False


def literals(names: Mapping[str, object]) -> str:
    """``import json`` and one ``NAME = <literal>`` line per name, in order."""
    return "import json\n" + "".join(
        f"{name} = {literal(value)}\n" for name, value in names.items()
    )


VIEW_PRELUDE = r'''
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np

import osprey.runtime
from pyaml.accelerator import Accelerator
from pyaml_cs_osprey import units
from pyaml_cs_osprey.catalog import parse_reference

FACTS_FILE = "data/facility_facts.json"
VIEW_ROOT = "data/pyaml"


class Refused(Exception):
    """The call was refused before any setpoint moved."""


def refuse(message):
    raise Refused(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def execution_root():
    folder = globals().get("_execution_dir")
    if folder is None:
        refuse("no execution folder to copy the pyAML view into")
    root = Path(folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_name(name):
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and str(path) not in ("", ".")


def copy_view(root):
    """Copy the recorded view into ``root`` after checking every digest; the copy and its digest."""
    render = Path(RENDER_ROOT)
    try:
        facts = json.loads((render / FACTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        refuse(f"{FACTS_FILE} cannot be read: {exc}")
    record = (facts.get("measurement_models") or {}).get(MODEL)
    if not isinstance(record, dict) or record.get("path") != VIEW_PATH:
        refuse(f"{FACTS_FILE} records no pyAML view of {MODEL} at {VIEW_PATH}")
    source = render / VIEW_PATH
    if not source.resolve().is_relative_to((render / VIEW_ROOT).resolve()):
        refuse(f"the pyAML view of {MODEL} does not resolve under {VIEW_ROOT}/")
    target = root / "pyaml_view" / MODEL
    target.mkdir(parents=True, exist_ok=True)
    raw = source.read_bytes()
    digest = sha256(raw)
    if digest != record.get("sha256"):
        refuse(f"the pyAML view of {MODEL} differs from the one the build recorded")
    if APPROVED_VIEW is not None and digest != APPROVED_VIEW:
        refuse(f"the pyAML view of {MODEL} differs from the one the approval prompt showed")
    copy = target / source.name
    copy.write_bytes(raw)
    for name, expected in sorted((record.get("files") or {}).items()):
        if not safe_name(name):
            refuse(f"{FACTS_FILE} lists {name!r} outside the pyAML view of {MODEL}")
        data = (source.parent / name).read_bytes()
        if sha256(data) != expected:
            refuse(f"{name} of the pyAML view of {MODEL} differs from the one the build recorded")
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
    return copy, digest


def setpoint_of(magnet):
    """(model, setpoint reference) of a magnet driven by one power converter.

    A strength of a combined-function magnet is set by writing every channel
    of the magnet's model, so it has no one setpoint and is refused.
    """
    model = magnet.model
    devices = list(model.get_device_names())
    if len(devices) > 1:
        refuse(
            f"{magnet.get_name()} is a strength of a combined-function magnet, set by writing "
            f"{len(devices)} setpoints together; a correction does not set such a strength"
        )
    if len(devices) != 1:
        refuse(f"cannot tell which power converter of {magnet.get_name()} its strength moves")
    return model, parse_reference(devices[0])


def finite(value, what):
    """``value`` as a float, refusing unless it is a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        refuse(f"{what} is not a number: {value!r}")
    if not math.isfinite(number):
        refuse(f"{what} is not a finite number: {number!r}")
    return number


def bounds_of(values):
    """Each setpoint's settle bound: its tolerance, else on the simulator its motion band."""
    try:
        return osprey.runtime.settle_bounds(values)
    except (OSError, ValueError) as exc:
        refuse(f"the setpoints' bounds cannot be read: {exc}")


def agrees(bounds, address, expected, number):
    """Whether ``number`` is ``expected`` within the setpoint's bound.

    With no bound stated, the connector's comparison rule decides.
    """
    bound = bounds.get(address)
    if bound is None:
        return osprey.runtime.values_match(expected, number)
    return abs(number - expected) <= bound


def setpoint_value(model, reference, strength):
    """The setpoint value pyAML writes at ``reference`` for one magnet's ``strength``."""
    address = reference.address
    native = float(np.asarray(model.compute_hardware_values(np.array([strength])))[0])
    try:
        value = units.to_native(finite(native, f"the hardware value of {address}"), reference)
    except units.UnitError as exc:
        refuse(f"{address}: {exc}")
    return finite(value, f"the setpoint value of {address}")


'''
