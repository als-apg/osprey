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
``imported/mml-only/form.csv``
    The form of the structs (field order, empty values, units). Read when it
    exists.
``mml-export/protection/owner-log.csv``
    The guard of protected values. Read when it exists.
``imported/mml-only/control-room.csv``
    The control-room values of part A, stated in the configuration and not
    applied. Read when it exists.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from osprey_facility.layers.mml import generate, lattice

__all__ = ["export_configuration"]

_OWNERSHIP = "mml-export/ownership/{ring}-{mode}-{part}.csv"
_FORM = "imported/mml-only/form.csv"
_GUARD = "mml-export/protection/owner-log.csv"
_CONTROL_ROOM = "imported/mml-only/control-room.csv"


def export_configuration(
    facility: str | Path, ring: str, mode: str, parts: Iterable[str] = ()
) -> dict[str, bytes]:
    """Every file of the configuration of ``ring`` in ``mode``, by its path.

    ``facility`` is the machine root. ``parts`` names the parts to form, of
    :data:`~osprey_facility.layers.mml.generate.ALL_PARTS`; none names them all.
    The files are those of :func:`~osprey_facility.layers.mml.generate.export`,
    for :func:`~osprey_facility.layers.mml.generate.write_files` to write. Nothing
    is written here and nothing in the facility changes.

    Raises :class:`~osprey_facility.layers.mml.generate.GenerateError` when a
    part is not one of the layer's, when a part has no ownership table (the
    table's path under the machine root is named), when the model does not state
    a value, or when a guarded value disagrees with its guard.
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
    form = machine / _FORM if (machine / _FORM).is_file() else None
    guard = machine / _GUARD if (machine / _GUARD).is_file() else None
    return generate.export(
        machine,
        tables,
        form=form,
        guard=guard,
        lattice=lattice.hook(form),
        control_room_facts=_CONTROL_ROOM if (machine / _CONTROL_ROOM).is_file() else None,
    )
