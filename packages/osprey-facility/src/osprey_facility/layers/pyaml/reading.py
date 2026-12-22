"""Read a pyAML configuration through pyAML itself.

:func:`read_configuration` loads the configuration with
``pyaml.configuration.fileloader.load``, which resolves every include and
template relative to the configuration's directory and imports no
control-system backend, so a host without EPICS or Tango reads it. The design
simulator is then built with pyAML's own factory, and each element's lattice
elements are found by the simulator's own selector (``lattice_names`` in any
of its forms, through the simulator's linker when one is configured). A curve
a magnet model names is read by pyAML's curve class, so a CSV file is read as
pyAML reads it.

What comes back is plain data: the configuration as loaded, the lattice, the
deck positions of each element and the points of each curve. Nothing past
this module imports pyAML or pyAT. pyAML and pyAT are imported inside the
functions that need them, so the facility package installs without them (the
``pyaml`` extra brings both).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "CatalogEntry",
    "Configuration",
    "DeckElement",
    "multipole_names",
    "read_configuration",
    "section_type",
]

#: The two keys a pyAML section names its type under.
_TYPE_KEY = "type"
_CLASS_KEY = "class"

#: The section types whose lattice elements the import reads.
_LOCATED = (
    "pyaml.magnet.hcorrector",
    "pyaml.magnet.vcorrector",
    "pyaml.magnet.quadrupole",
    "pyaml.magnet.sextupole",
    "pyaml.magnet.octupole",
    "pyaml.magnet.skewquad",
    "pyaml.magnet.skewsext",
    "pyaml.magnet.skewoctu",
    "pyaml.magnet.cfm_magnet",
    "pyaml.diagnostics.bpm",
)


def section_type(section: Mapping[str, Any]) -> str:
    """The module a pyAML section is built from, whichever way it names it.

    ``type: pyaml.magnet.quadrupole`` names the module; ``class:
    pyaml.magnet.quadrupole.Quadrupole`` names a class in it. Both read as
    ``pyaml.magnet.quadrupole``. A section stating ``type`` and a ``class``
    beside it names the module by ``type``.

    Args:
        section: One section of the configuration.

    Returns:
        The module path, or ``""`` when the section names none.
    """
    stated = section.get(_TYPE_KEY)
    if isinstance(stated, str) and stated:
        return stated
    named = section.get(_CLASS_KEY)
    if isinstance(named, str) and "." in named:
        return named.rsplit(".", 1)[0]
    return ""


@dataclass(frozen=True)
class CatalogEntry:
    """One entry of a control system's static catalog.

    Attributes:
        address: The channel the key stands for.
        unit: The unit the entry states, if any.
        low: The low edge of the entry's ``range``, if it states one.
        high: The high edge of the entry's ``range``, if it states one.
    """

    address: str
    unit: str | None
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class DeckElement:
    """What the import needs of one lattice element.

    Attributes:
        name: Its ``FamName``.
        length: Its length in metres.
        cavity: Whether it is an RF cavity.
    """

    name: str
    length: float
    cavity: bool


@dataclass
class Configuration:
    """What :func:`read_configuration` read.

    Attributes:
        path: The configuration file.
        document: The configuration as pyAML's loader returns it, every
            include resolved.
        energy: The beam energy the configuration states, in eV.
        deck: The design simulator's lattice (an ``at.Lattice``), its energy
            set to :attr:`energy`; ``None`` when no simulator is stated.
        simulator: The design simulator's section, or ``None``.
        devices: Every section under ``devices``, nested include lists read
            flat, in order.
        elements: Each lattice element, in deck order.
        catalog: Each static catalog key and what it stands for.
        positions: Each located element's deck positions, in deck order of
            the selector's result.
        unlocated: Each element whose lattice elements could not be found,
            with pyAML's reason.
        curves: Each magnet's curve as ``(hardware, value)`` points, by
            element name, for each magnet whose model names a curve.
        unread_curves: Each magnet whose curve or matrix pyAML could not
            read, with the reason.
        strength_curves: Each combined-function magnet's curves, one per
            multipole of its model, each as ``(pseudo current, value)`` points.
        matrices: Each combined-function magnet's matrix, one row per
            multipole and one column per power converter.
        arrays: Each array's members, every pattern resolved by pyAML's
            name matching against the configuration's element names.
        unresolved_arrays: Each array whose patterns pyAML could not
            resolve, with the reason.
    """

    path: Path
    document: dict[str, Any]
    energy: float
    deck: Any
    simulator: dict[str, Any] | None
    devices: list[dict[str, Any]] = field(default_factory=list)
    elements: list[DeckElement] = field(default_factory=list)
    catalog: dict[str, CatalogEntry] = field(default_factory=dict)
    positions: dict[str, tuple[int, ...]] = field(default_factory=dict)
    unlocated: dict[str, str] = field(default_factory=dict)
    curves: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    unread_curves: dict[str, str] = field(default_factory=dict)
    strength_curves: dict[str, list[list[tuple[float, float]]]] = field(default_factory=dict)
    matrices: dict[str, list[list[float]]] = field(default_factory=dict)
    arrays: dict[str, list[str]] = field(default_factory=dict)
    unresolved_arrays: dict[str, str] = field(default_factory=dict)


@contextmanager
def _rooted(directory: Path) -> Iterator[None]:
    """pyAML's relative paths resolved against ``directory`` for the block."""
    from pyaml.configuration.fileloader import ROOT

    previous = ROOT.get()
    ROOT.set(directory)
    try:
        yield
    finally:
        ROOT.set(previous)


def read_configuration(path: Path) -> Configuration:
    """Read a pyAML configuration, its lattice and its curves.

    Args:
        path: The configuration's top file (``.yaml``, ``.yml`` or ``.json``).

    Returns:
        What was read. A configuration that states no simulator has no deck.

    Raises:
        ImportStop: ``configuration-invalid`` when pyAML cannot load the
            file, its root is not an accelerator, its energy is no number or
            its design simulator cannot be built.
    """
    from osprey_facility.errors import ImportStop

    path = path.resolve()
    with _rooted(path.parent):
        from pyaml.configuration.fileloader import load

        try:
            document = load(path.name)
        except Exception as failure:  # any loader failure is the same stop
            raise ImportStop(
                "configuration-invalid", [f"{path}: {failure}"], layer="pyaml"
            ) from failure
        if not isinstance(document, dict) or section_type(document) != "pyaml.accelerator":
            raise ImportStop(
                "configuration-invalid",
                [f"{path}: the root is no pyaml.accelerator"],
                layer="pyaml",
            )
        try:
            energy = float(document.get("energy"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as failure:
            raise ImportStop(
                "configuration-invalid",
                [f"{path}: energy {document.get('energy')!r} is no number"],
                layer="pyaml",
            ) from failure
        simulators = [s for s in document.get("simulators") or [] if isinstance(s, dict)]
        simulator = simulators[0] if simulators else None
        devices = [d for d in _sections(document.get("devices")) if isinstance(d, dict)]
        read = Configuration(
            path=path,
            document=document,
            energy=energy,
            deck=None,
            simulator=simulator,
            devices=devices,
            catalog=_catalog(document),
        )
        if simulator is not None:
            built = _simulator(path, simulator)
            read.deck = built.get_lattice()
            read.deck.energy = energy
            read.elements = _deck_elements(read.deck)
            _locate(built, devices, read)
        _read_curves(devices, read)
        _expand_arrays(document, devices, read)
    return read


def multipole_names(section: Mapping[str, Any]) -> list[str]:
    """The element names a combined-function magnet's ``mapping`` gives its multipoles."""
    return [
        str(pair[1])
        for pair in section.get("mapping") or []
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]


def _deck_elements(deck: Any) -> list[DeckElement]:
    import at

    return [
        DeckElement(
            name=str(element.FamName),
            length=float(getattr(element, "Length", 0.0)),
            cavity=isinstance(element, at.RFCavity),
        )
        for element in deck
    ]


def _expand_arrays(
    document: Mapping[str, Any], devices: list[dict[str, Any]], read: Configuration
) -> None:
    """Each array's members, resolved as pyAML resolves an ``elements`` selector.

    The pool is every device's name and every name a combined-function
    magnet maps one of its multipoles to, which pyAML registers as elements
    of their own.
    """
    from pyaml.common.name_matching import resolve_names

    pool: list[str] = []
    for device in devices:
        if isinstance(device.get("name"), str):
            pool.append(device["name"])
        pool.extend(multipole_names(device))
    for array in _sections(document.get("arrays")):
        if not isinstance(array, dict) or not isinstance(array.get("name"), str):
            continue
        try:
            read.arrays[array["name"]] = list(resolve_names(pool, array.get("elements") or []))
        except Exception as failure:  # an unresolvable selector is a miss, not a stop
            read.unresolved_arrays[array["name"]] = str(failure)


def _sections(value: Any) -> Iterator[Any]:
    """Every section of a list, a nested list (one per include) read flat."""
    if isinstance(value, list):
        for item in value:
            yield from _sections(item)
    elif value is not None:
        yield value


def _catalog(document: Mapping[str, Any]) -> dict[str, CatalogEntry]:
    """Each key of every control system's static catalog."""
    entries: dict[str, CatalogEntry] = {}
    for control in document.get("controls") or []:
        catalog = control.get("catalog") if isinstance(control, dict) else None
        if not isinstance(catalog, dict):
            continue
        for entry in _sections(catalog.get("entries")):
            if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
                continue
            device = entry.get("device")
            if not isinstance(device, dict):
                device = {}
            address = device.get("attribute") or device.get("address") or entry["key"]
            unit = device.get("unit")
            low, high = _edges(device.get("range"))
            entries[entry["key"]] = CatalogEntry(
                address=str(address),
                unit=str(unit) if unit not in (None, "") else None,
                low=low,
                high=high,
            )
    return entries


def _edges(stated: Any) -> tuple[float | None, float | None]:
    if not isinstance(stated, (list, tuple)) or len(stated) != 2:
        return None, None
    return _number(stated[0]), _number(stated[1])


def _number(value: Any) -> float | None:
    import math

    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _simulator(path: Path, section: dict[str, Any]) -> Any:
    """The design simulator, built by pyAML's factory."""
    from pyaml.configuration.factory import PyAMLFactory

    from osprey_facility.errors import ImportStop

    try:
        return PyAMLFactory().build(dict(section))
    except Exception as failure:  # any build failure is the same stop
        raise ImportStop(
            "configuration-invalid",
            [f"{path}: simulator {section.get('name')!r} cannot be built: {failure}"],
            layer="pyaml",
        ) from failure


def _locate(simulator: Any, devices: list[dict[str, Any]], read: Configuration) -> None:
    """Each located device's deck positions, through the simulator's own selector."""
    from pyaml.common.element import Element

    ring = simulator.get_lattice()
    position_of = {id(element): index for index, element in enumerate(ring)}
    for device in devices:
        name = device.get("name")
        if section_type(device) not in _LOCATED or not isinstance(name, str):
            continue
        try:
            found = simulator.get_at_elems(Element(name, device.get("lattice_names")))
        except Exception as failure:  # pyAML's selector errors are all one miss
            read.unlocated[name] = str(failure)
            continue
        read.positions[name] = tuple(position_of[id(element)] for element in found)


def _read_curves(devices: list[dict[str, Any]], read: Configuration) -> None:
    """The points of every curve, and the rows of every matrix, a magnet model names."""
    from pyaml.configuration.factory import PyAMLFactory

    for device in devices:
        model = device.get("model")
        name = device.get("name")
        if not isinstance(model, dict) or not isinstance(name, str):
            continue
        curve = model.get("curve")
        curves = model.get("curves")
        matrix = model.get("matrix")
        try:
            if isinstance(curve, dict):
                points = PyAMLFactory().build(dict(curve)).get_curve()
                read.curves[name] = [(float(x), float(y)) for x, y in points]
            if isinstance(curves, list) and all(isinstance(one, dict) for one in curves):
                read.strength_curves[name] = [
                    [(float(x), float(y)) for x, y in PyAMLFactory().build(dict(one)).get_curve()]
                    for one in curves
                ]
            if isinstance(matrix, dict):
                rows = PyAMLFactory().build(dict(matrix)).get_matrix()
                read.matrices[name] = [[float(value) for value in row] for row in rows]
        except Exception as failure:  # an unreadable curve is a miss, not a stop
            read.unread_curves[name] = str(failure)
