"""A configuration in the mml format, from one facility folder.

:func:`export_configuration` is the way back from
:func:`~osprey_facility.layers.mml.importer.import_mml`: it finds, under the
machine root of a facility, what the generator
(:mod:`~osprey_facility.layers.mml.generate`) forms a configuration from, and
gives every file of it. Where those inputs are is a fact of this layer's layout
and is stated here, once.

The inputs
----------

``mml-export/ownership/<ring>-<mode>-<part>.csv``
    The ownership table of one ring, mode and part: the owner and the fact of
    each value. One per part asked for; a part with no table is refused.
``imported/mml-only/<ring>-<mode>-form.csv``
    The form of the structs (field order, empty values, units). Read when it
    exists.
``mml-export/protection/<ring>-<mode>-owner-log.csv``
    The guard of protected values. Read when it exists.
``imported/mml-only/<ring>-<mode>-control-room.csv``
    The control-room values of part A, stated in the configuration and not
    applied. Read when it exists.

Every input is keyed by the ring and mode it is of, so the inputs of one ring
never reach the configuration of another. A form, guard or control-room file
under its unkeyed name (``imported/mml-only/form.csv``,
``mml-export/protection/owner-log.csv``, ``imported/mml-only/control-room.csv``)
is the input of no ring and is refused, whether or not keyed inputs are beside
it (:data:`KEYED_INPUTS`).

A generated fact path names the unkeyed, *logical* file (for example
``imported/mml-only/control-room.csv#path=<glob>/value``), so the owner rows of
every ring state the same path for the same fact. :func:`keyed_path` resolves a
logical path to the keyed file of a ring and mode.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType

from osprey_facility.layers.mml import generate, lattice

__all__ = ["KEYED_INPUTS", "export_configuration", "keyed_path"]

_OWNERSHIP = "mml-export/ownership/{ring}-{mode}-{part}.csv"
_FORM = "imported/mml-only/form.csv"
_GUARD = "mml-export/protection/owner-log.csv"
_CONTROL_ROOM = "imported/mml-only/control-room.csv"


def _keyed(logical: str) -> str:
    folder, _, name = logical.rpartition("/")
    return f"{folder}/{{ring}}-{{mode}}-{name}"


#: The logical path of each keyed input, and the template of its keyed file.
KEYED_INPUTS: Mapping[str, str] = MappingProxyType(
    {logical: _keyed(logical) for logical in sorted((_FORM, _GUARD, _CONTROL_ROOM))}
)


def keyed_path(path: str, ring: str, mode: str) -> str:
    """The keyed file of ``ring`` and ``mode`` for a logical path or fact path.

    ``path`` is a file path or a fact path (``<file>#<steps>``) relative to the
    machine root. A file of :data:`KEYED_INPUTS` becomes the keyed file of the ring
    and mode, the steps unchanged; any other path is returned as it is.
    """
    file, hash_, steps = path.partition("#")
    template = KEYED_INPUTS.get(file)
    if template is None:
        return path
    return template.format(ring=ring, mode=mode) + hash_ + steps


def export_configuration(
    facility: str | Path, ring: str, mode: str, parts: Iterable[str] = ()
) -> dict[str, bytes]:
    """Every file of the configuration of ``ring`` in ``mode``, by its path.

    ``facility`` is the machine root. ``parts`` names the parts to form, of
    :data:`~osprey_facility.layers.mml.generate.ALL_PARTS`; none names them all.
    The files are those of :func:`~osprey_facility.layers.mml.generate.export`,
    for :func:`~osprey_facility.layers.mml.generate.write_files` to write. Nothing
    is written here and nothing in the facility changes.

    The form, the guard and the control-room facts are those keyed by ``ring``
    and ``mode``; one that is not there is not read. The control-room owner rows
    state the logical path of their facts (:func:`keyed_path` resolves it).

    Raises :class:`~osprey_facility.layers.mml.generate.GenerateError` when a
    part is not one of the layer's, when a part has no ownership table (the
    table's path under the machine root is named), when an input is under its
    unkeyed name (the file is named), when the model does not state a value, or
    when a guarded value disagrees with its guard.
    """
    machine = Path(facility)
    asked = tuple(parts)
    unknown = sorted(set(asked) - set(generate.ALL_PARTS))
    if unknown:
        known = ", ".join(generate.ALL_PARTS)
        raise generate.GenerateError(f"no part {', '.join(unknown)}: the parts are {known}")
    tables: dict[str, Path] = {}
    for part in generate.ALL_PARTS:
        if asked and part not in asked:
            continue
        name = _OWNERSHIP.format(ring=ring, mode=mode, part=part)
        if not (machine / name).is_file():
            raise generate.GenerateError(
                f"no ownership table for ring {ring}, mode {mode}, part {part}: "
                f"{name} does not exist"
            )
        tables[part] = machine / name
    unkeyed = [logical for logical in KEYED_INPUTS if (machine / logical).exists()]
    if unkeyed:
        raise generate.GenerateError(
            f"{', '.join(unkeyed)}: an input is keyed by its ring and mode "
            f"({', '.join(KEYED_INPUTS[u] for u in unkeyed)}); a file under the unkeyed "
            "name is the input of no ring and is not read"
        )

    def present(logical: str) -> str | None:
        keyed = keyed_path(logical, ring, mode)
        return keyed if (machine / keyed).is_file() else None

    form, guard, room = (present(logical) for logical in (_FORM, _GUARD, _CONTROL_ROOM))
    return generate.export(
        machine,
        tables,
        form=machine / form if form else None,
        guard=machine / guard if guard else None,
        lattice=lattice.hook(machine / form if form else None),
        control_room_facts=room,
        control_room_stated=_CONTROL_ROOM if room else None,
    )
