"""The OSPREY facility description: facility.json, its schema, and the layers that build it.

The facility file is authored and imported sources built into one description.

``PN_LOCAL`` is the shape every identity ``code`` and model name must take, so a
code can name IRIs, status channels and the graph token without escaping.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from types import MappingProxyType
from typing import Any

__all__ = [
    "ADDRESS_KIND",
    "ADDRESS_SLOTS",
    "DEFAULT_ROLE",
    "FACILITY_FILE",
    "PN_LOCAL",
    "PYAT_DECK",
    "RECORD_FACTS",
    "STILL_ALL",
    "TEXTURE",
    "__version__",
    "fold_code",
    "wiring_addresses",
]

# The version comes from the package's own osprey-facility-v* calendar tags (see
# pyproject.toml): a built distribution answers from its own metadata, and a
# bare source tree — no dist installed, no build hook run — answers honestly
# that it is unbuilt.
try:
    __version__ = _dist_version("osprey-facility")
except PackageNotFoundError:  # pragma: no cover — source tree without an install
    __version__ = "0.0.0+unbuilt"

PN_LOCAL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: The facility file's name at the root of every render.
FACILITY_FILE = "facility.json"

#: The built-in model that holds every channel no other model wires.
TEXTURE = "texture"

#: The ``deck_format`` of an engine whose deck is a lattice file ``at.load_lattice`` reads.
PYAT_DECK = "pyat"

#: The role of a channel record that states none, as the schema's ``role`` slot defines it.
DEFAULT_ROLE = "readback"

#: The ``still`` value that stills every float reading of the scenario stating it.
STILL_ALL = "all"

_OUTSIDE_PN_LOCAL = re.compile(r"[^A-Za-z0-9_]")


def wiring_addresses(record: Mapping[str, Any]) -> list[str]:
    """Every channel address a wiring record names.

    Each input's ``address``, the addresses under its ``also`` and the channel
    its ``weight`` names, then each read's ``address`` and ``also``.

    Args:
        record: A wiring record, checked against the schema or not.

    Returns:
        The addresses in stated order, each once; an entry that is no string
        is left out.
    """
    from osprey_connectors.simulation.engines import record_addresses

    return record_addresses(record)


#: The channel slots a further address of a wired channel (under ``also``) states
#: for itself: its id, its place, its names, its label and its description, and
#: the provenance the build writes per row.
ADDRESS_SLOTS: tuple[str, ...] = (
    "id",
    "on",
    "endpoint_of",
    "names",
    "former_addresses",
    "label",
    "description",
    "provenance",
)

#: Every other channel slot is a fact of the wired channel, read under each of
#: its addresses from the entry's ``address``; each maps to the stop code a
#: further address stating it raises.
RECORD_FACTS: Mapping[str, str] = MappingProxyType(
    {
        "role": "pair-invalid",
        "value_type": "pair-invalid",
        "options": "pair-invalid",
        "shape": "pair-invalid",
        "element_type": "pair-invalid",
        "signal": "pair-invalid",
        "pair": "pair-invalid",
        "unit": "value-invalid",
        "precision": "value-invalid",
        "tolerance": "value-invalid",
        "tags": "value-invalid",
        "attributes": "value-invalid",
        "simulation": "behaviour-invalid",
        "timeout_s": "command-invalid",
        "start_window_s": "command-invalid",
        "idle": "command-invalid",
        "started_by": "command-invalid",
        "stopped_by": "command-invalid",
        "command": "command-invalid",
    }
)

#: The record facts that say what kind of channel an address is; the build
#: writes them on every address of a record, from the record.
ADDRESS_KIND: tuple[str, ...] = (
    "role",
    "value_type",
    "options",
    "shape",
    "element_type",
    "command",
)


def fold_code(name: str) -> str:
    """Fold a free-form name into a ``PN_LOCAL`` identity code.

    Every character outside ``[A-Za-z0-9_]`` becomes ``_``, and ``x`` is
    prefixed when the result is empty or starts with a digit, so the result
    always fully matches ``PN_LOCAL``.

    Args:
        name: The name to fold, such as a project name.

    Returns:
        The folded code, e.g. ``my proj`` -> ``my_proj``, ``1st-lab`` ->
        ``x1st_lab``, ``als.u`` -> ``als_u``.
    """
    code = _OUTSIDE_PN_LOCAL.sub("_", name)
    if not code or code[0].isdigit():
        code = "x" + code
    return code
