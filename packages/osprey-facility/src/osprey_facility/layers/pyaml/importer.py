"""The pyaml layer's importer: a pyAML configuration written as record sources.

:func:`import_pyaml` reads one configuration through pyAML
(:func:`~osprey_facility.layers.pyaml.reading.read_configuration`), maps it
(:func:`~osprey_facility.layers.pyaml.mapping.map_configuration`) and prints
the report: what was mapped, what the facility file holds that pyAML leaves
empty, and each element, key or value it could not express. Anything in the
third group stops the import before a file is written, unless the caller
allows a partial import; then everything else is written and the third group
stays printed. It writes sources, never a view.

What is written, relative to ``facility/``:

* ``imported/pyaml/devices.yaml``, ``channels.yaml``, ``groups.yaml``: the
  records :mod:`~osprey_facility.layers.pyaml.mapping` derives, sorted by id.
* ``imported/pyaml/relations.yaml``, when the configuration holds a
  combined-function magnet: each of its strength devices ``part_of`` it.
* ``imported/pyaml/models.yaml``: one ``pyat`` model, named by the
  configuration's ``machine``, its ``deck`` and its ``wiring``.
* ``imported/pyaml/decks/<model>.json``: the design simulator's lattice at
  the configuration's energy, each wired element renamed so every wiring
  record's element names it alone: a single element after its device, a
  magnet's several elements ``<device>_<n>``, a cavity its own name where that
  is unique; an unwired element whose name a renamed one now carries gains
  ``_<position>``.
* the seed-once files of :mod:`~osprey_facility.layers.pyaml.seed`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from osprey_facility import source_tree
from osprey_facility.errors import ImportStop
from osprey_facility.layers.pyaml.mapping import Plan, Report, map_configuration
from osprey_facility.layers.pyaml.reading import read_configuration
from osprey_facility.wiring_join import records_by_quantity

__all__ = ["import_pyaml"]

#: The layer's name, under ``facility/imported/``.
_LAYER = "pyaml"

#: The engine every imported model runs on.
_ENGINE = "pyat"

#: Where the served decks are written, relative to ``facility/``.
_DECKS_DIR = source_tree.layer_entry(_LAYER, "decks")


def _plan_configuration(path: Path) -> tuple[Plan, Any]:
    """Read and map a configuration, writing nothing.

    Args:
        path: The configuration's top file.

    Returns:
        The plan and the design lattice it wires (``None`` without a simulator).

    Raises:
        ImportStop: ``configuration-invalid`` when pyAML cannot read it.
    """
    read = read_configuration(path)
    if read.deck is None:
        raise ImportStop(
            "configuration-invalid", [f"{read.path}: states no simulator"], layer=_LAYER
        )
    return map_configuration(read), read.deck


def import_pyaml(
    path: Path,
    facility_dir: Path,
    echo: Callable[[str], None] = print,
    *,
    allow_partial: bool = False,
    before_write: Callable[[], None] | None = None,
) -> list[Path]:
    """Import a pyAML configuration as the pyaml layer's record sources.

    Args:
        path: The configuration's top file.
        facility_dir: The ``facility`` directory.
        echo: Receives each line of the report, then each seeding line.
        allow_partial: Write what maps even when the report names an item
            the facility file cannot hold.
        before_write: Called once the import will write, before the first
            file is: a stop before it leaves the tree as it was.

    Returns:
        Every file written, in write order: the layer's records, the deck,
        then each seed-once file written because it did not exist.

    Raises:
        ImportStop: ``configuration-invalid`` when pyAML cannot read the
            configuration or it states no simulator; ``not-expressed`` when
            the report names an item the facility file cannot hold and
            ``allow_partial`` is false, before anything is written.
    """
    from osprey_facility.layers.pyaml.seed import seed_once

    plan, deck = _plan_configuration(path)
    for line in plan.report.lines():
        echo(line)
    if plan.report.unexpressed and not allow_partial:
        raise ImportStop("not-expressed", [_stop_line(plan.report)], layer=_LAYER)
    if before_write is not None:
        before_write()
    written = _write_records(plan, deck, facility_dir)
    seeded = seed_once(plan, facility_dir)
    for line in seeded.lines:
        echo(line)
    return [*written, *seeded.written]


def _stop_line(report: Report) -> str:
    gaps = ", ".join(f"{gap} {count}" for gap, count in report.gaps().items())
    return (
        f"{len(report.unexpressed)} items the facility file cannot hold ({gaps}); "
        "nothing was written; --allow-partial imports the rest"
    )


def _write_records(plan: Plan, deck: Any, facility_dir: Path) -> list[Path]:
    """Write the layer's record files and its deck, replacing what the layer held.

    Args:
        plan: The mapped records.
        deck: The design lattice the plan's wiring names elements of.
        facility_dir: The ``facility`` directory.

    Returns:
        Every file written, in write order.
    """
    layer = facility_dir / source_tree.layer_dir(_LAYER)
    layer.mkdir(parents=True, exist_ok=True)
    model: dict[str, Any] = {
        "name": plan.model,
        "engine": _ENGINE,
        "deck": f"{_DECKS_DIR}/{plan.model}.json",
        "wiring": [
            *records_by_quantity(plan.model, plan.wiring, plan.channels),
            *plan.records,
        ],
    }
    written = [
        _dump(_entry(facility_dir, "devices"), _sorted(plan.devices.values())),
        _dump(_entry(facility_dir, "channels"), _sorted(plan.channels.values())),
        _dump(_entry(facility_dir, "groups"), _sorted(plan.groups.values())),
        _dump(_entry(facility_dir, "models"), [model]),
    ]
    relations = _entry(facility_dir, "relations")
    if plan.relations:
        written.append(_dump(relations, _sorted(plan.relations)))
    else:
        relations.unlink(missing_ok=True)
    deck_path = _write_deck(_served(deck, plan.deck_names), facility_dir, plan.model)
    written.append(deck_path)
    for stale in sorted((facility_dir / _DECKS_DIR).glob("*.json")):
        if stale != deck_path:
            stale.unlink()
    return written


def _served(deck: Any, names: dict[int, str]) -> Any:
    """A copy of ``deck`` with each element at a position of ``names`` renamed."""
    served = deck.deepcopy()
    for position, name in names.items():
        served[position].FamName = name
    return served


def _write_deck(deck: Any, facility_dir: Path, model: str) -> Path:
    from osprey_facility.layers.mml.decks import deck_text

    path = facility_dir / _DECKS_DIR / f"{model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(deck_text(deck), encoding="utf-8")
    return path


def _sorted(rows: Any) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: str(row["id"]))


def _entry(facility_dir: Path, name: str) -> Path:
    return facility_dir / source_tree.layer_entry(_LAYER, name)


def _dump(path: Path, rows: list[dict[str, Any]]) -> Path:
    from osprey_connectors import yaml_loader

    text = yaml_loader.safe_dump(
        rows, sort_keys=False, default_flow_style=False, allow_unicode=True, width=100
    )
    path.write_text(text, encoding="utf-8")
    return path
