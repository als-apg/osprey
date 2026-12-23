"""A scenario's ``errors``, resolved from where they are stated to a model and its error targets.

A scenario states an error where it physically sits, never by model:

* ``channels``: ``{<address>: {<field>: <value>}}``, a readout error on a
  reading or a supply error on a setpoint;
* ``devices``: ``{<device>: {<field>: <value>}}``, an error on every lattice
  element of the device together; on a device whose one element is a monitor,
  ``roll`` is the monitor's;
* ``elements``: ``{<place>: {<element>: {<field>: <value>}}}``, one lattice
  element, named under a place because one element name can sit in several
  models;
* ``places``: ``{<place>: {<field>: <value>}}``, an error of the lattice of the
  one model the place holds whole.

The build resolves each to an error target of one model: a record address, an
element name, or ``lattice``. The unit of a scenario conflict is the target,
so a device error and an element error on one of its elements meet, and a
readout error on a reading and the roll of its monitor do not. Each target
must be on the model's error roster, the list its engine declares through the
plug-in's ``error_variables(wiring, settings)``; a roster slot's ``scope`` is
``address``, ``element``, ``"monitor"`` (a monitor's roll, keyed by
the monitor element) or ``lattice``.

:func:`scenario_errors` is the resolution the simulator view writes;
:func:`check_scenario_errors` is the compute stage's check of every scenario
against the rosters. Both read the finished document, its wiring slots filled.
An error on a model this deployment does not simulate resolves like any other:
the view marks it inactive.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from osprey_facility import source_tree, wiring_addresses
from osprey_facility.errors import FacilityBuildError
from osprey_facility.records import FacilityRecords
from osprey_facility.scenarios import ErrorRoster, _roster_refused, _value_errors, error_roster

__all__ = [
    "BLOCKS",
    "check_scenario_errors",
    "scenario_errors",
]

#: The blocks of ``errors``, one per kind of location.
BLOCKS = ("channels", "devices", "elements", "places")

#: The roster scope of a monitor's roll, keyed by the monitor element.
_MONITOR_SCOPE = "monitor"

#: The key of a model's lattice error target.
_LATTICE = "lattice"

#: The element errors a monitor never carries; ``roll`` on a monitor is its own.
_ELEMENT_FIELDS = ("dx", "dy", "roll")

_ROLL = "roll"


@dataclass
class _Resolved:
    """One scenario's errors by model: targets, where each was stated, and the stops."""

    targets: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    stated: dict[str, set[str]] = field(default_factory=dict)
    reached: dict[tuple[str, str], str] = field(default_factory=dict)
    stops: list[FacilityBuildError] = field(default_factory=list)


class _Facility:
    """What resolving an error reads of one document, gathered once."""

    def __init__(self, document: Mapping[str, Any], *, check: bool) -> None:
        self.check = check
        self.records = FacilityRecords(document)
        self.channels = {
            str(c["id"]): c for c in document.get("channels") or [] if isinstance(c, dict)
        }
        self.models = {
            str(m["name"]): m for m in document.get("models") or [] if isinstance(m, dict)
        }
        self.devices = {
            str(d["id"]): d for d in document.get("devices") or [] if isinstance(d, dict)
        }
        self.places = {str(p["id"]) for p in document.get("places") or [] if isinstance(p, dict)}
        self._rosters: dict[str, ErrorRoster | None] = {}
        # Each wired element: (model, element, device, place).
        self.wired: list[tuple[str, str, str | None, str | None]] = []
        # The places of every channel a model with a lattice wires: (model, place).
        self.wired_places: set[tuple[str, str]] = set()
        for name, model in self.models.items():
            records = [r for r in model.get("wiring") or [] if isinstance(r, dict)]
            for record in records:
                on = record.get("on")
                node = {"on": on} if isinstance(on, dict) else None
                for element, device in _wired_elements(record, node):
                    self.wired.append((name, element, device, self._place(device, node)))
            # A model that binds no element (an injection chain) has no lattice to
            # place, so the channels it wires lead no place to it.
            if not any("element" in r or r.get("slices") for r in records):
                continue
            for record in records:
                for address in wiring_addresses(record):
                    channel = self.channels.get(str(address))
                    at = self._place(_on(channel, "device"), channel)
                    if at is not None:
                        self.wired_places.add((name, at))
        for name, _, _, at in self.wired:
            if at is not None:
                self.wired_places.add((name, at))
        self.device_elements: dict[str, list[tuple[str, str]]] = {}
        for name, element, device, _ in self.wired:
            if device is not None:
                held = self.device_elements.setdefault(device, [])
                if (name, element) not in held:
                    held.append((name, element))

    def _place(self, device: str | None, channel: Mapping[str, Any] | None) -> str | None:
        if device is not None:
            place = self.devices.get(device, {}).get("place")
            return None if place is None else str(place)
        on = channel.get("on") if channel is not None else None
        place = on.get("place") if isinstance(on, dict) else None
        return None if place is None else str(place)

    def roster(self, model: str) -> ErrorRoster | None:
        if model not in self._rosters:
            self._rosters[model] = error_roster(self.models[model], self.channels)
        return self._rosters[model]

    def models_at(self, place: str) -> list[str]:
        """The models with a lattice whose wired channels lie at or under ``place``, sorted."""
        return sorted({name for name, at in self.wired_places if _at_or_under(at, place)})

    def places_of(self, model: str) -> list[str]:
        """The places of the channels ``model`` wires, sorted."""
        return sorted({at for name, at in self.wired_places if name == model})

    def whole_place(self, model: str) -> str | None:
        """The deepest place every wired device of ``model`` lies at or under.

        ``None`` when they share no place, or when the deepest place they share
        is no place of the facility.
        """
        places = self.places_of(model)
        if not places:
            return None
        common = places[0].split("/")
        for place in places[1:]:
            parts = place.split("/")
            size = 0
            while size < min(len(common), len(parts)) and common[size] == parts[size]:
                size += 1
            common = common[:size]
        whole = "/".join(common)
        return whole if whole in self.places else None


def scenario_errors(
    document: Mapping[str, Any], scenario: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """A scenario's errors by model, as the simulator view writes them.

    Args:
        document: The finished facility document.
        scenario: One of its scenarios.

    Returns:
        ``{model: {targets: {<target>: {<field>: <value>}}, stated: [...]}}``,
        models and targets sorted; ``stated`` lists each location the scenario
        stated an error of the model at, ``<block>.<id>`` (``elements.<place>.
        <element>``), sorted. Empty when the scenario states no errors.

    Raises:
        FacilityBuildError: an error that resolves to no target, or two that
            reach one target; the build refuses these before any view is written.
    """
    resolved = _resolve(_Facility(document, check=False), scenario)
    if resolved.stops:
        # The build refuses these first; a view never carries part of a scenario's errors.
        raise resolved.stops[0]
    return {
        model: {
            "targets": {key: dict(sorted(fields.items())) for key, fields in sorted(by.items())},
            "stated": sorted(resolved.stated[model]),
        }
        for model, by in sorted(resolved.targets.items())
    }


def check_scenario_errors(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """Check every scenario's errors against the rosters of the models they resolve to.

    A model whose engine refuses to declare its errors at all is one
    ``engine-invalid`` stop on the model, whether or not a scenario names it,
    and no error of it is judged. The engine's optional
    ``scenario_stops(wiring, errors)`` sees a scenario's targets on its model,
    ``{<target>: {<field>: <value>}}``; each refusal it returns is an
    ``engine-invalid`` stop carrying the plug-in's remedy.

    Args:
        document: The combined document, its wiring slots filled.

    Returns:
        Every stop, in scenario order and, within one, in block and id order.
    """
    facility = _Facility(document, check=True)
    errors = [
        _roster_refused(facility.models[name], roster)
        for name in sorted(facility.models)
        if (roster := facility.roster(name)) is not None and roster.refusal is not None
    ]
    for scenario in document.get("scenarios") or []:
        if not isinstance(scenario, dict) or not isinstance(scenario.get("errors"), dict):
            continue
        resolved = _resolve(facility, scenario)
        errors.extend(resolved.stops)
        if resolved.stops:
            continue
        files = _files(scenario)
        for model, targets in sorted(resolved.targets.items()):
            roster = facility.roster(model)
            if roster is None or roster.refusal is not None:
                continue
            for target, detail, remedy in roster.stops(targets):
                where = resolved.reached.get((model, target), target)
                errors.append(
                    _error("engine-invalid", scenario, files, f"`errors.{where}`: {detail}", remedy)
                )
    return _once_per_missing_engine(errors)


def _once_per_missing_engine(errors: list[FacilityBuildError]) -> list[FacilityBuildError]:
    """``errors`` with one ``engine-missing`` stop per model, however many errors reach it."""
    seen: set[str | None] = set()
    kept = []
    for error in errors:
        if error.kind == "engine-missing":
            if error.record_id in seen:
                continue
            seen.add(error.record_id)
        kept.append(error)
    return kept


# -- resolution ---------------------------------------------------------------------------


def _resolve(facility: _Facility, scenario: Mapping[str, Any]) -> _Resolved:
    resolved = _Resolved()
    errors = scenario.get("errors")
    if not isinstance(errors, Mapping):
        return resolved
    files = _files(scenario)
    stated: list[tuple[str, Iterator[tuple[str, str, str, Any]], Any]] = []
    for address, fields in _items(errors.get("channels")):
        stated.append((f"channels.{address}", _channel(facility, address), fields))
    for device, fields in _items(errors.get("devices")):
        stated.append((f"devices.{device}", _device(facility, device), fields))
    for place, elements in _items(errors.get("elements")):
        for element, fields in _items(elements):
            stated.append(
                (f"elements.{place}.{element}", _element(facility, place, element), fields)
            )
    for place, fields in _items(errors.get("places")):
        stated.append((f"places.{place}", _place(facility, place), fields))
    for where, found, fields in stated:
        if not isinstance(fields, Mapping):
            resolved.stops.append(
                _error(
                    "value-invalid",
                    scenario,
                    files,
                    f"`errors.{where}` is {fields!r}, not a map of error fields",
                    _not_a_map_remedy(fields),
                )
            )
            continue
        _take(facility, resolved, scenario, files, where, found, fields)
    return resolved


def _take(
    facility: _Facility,
    resolved: _Resolved,
    scenario: Mapping[str, Any],
    files: list[str],
    where: str,
    found: Iterator[tuple[str, str, str, Any]],
    fields: Mapping[str, Any],
) -> None:
    """Record the targets one stated location reaches, or its stop."""
    try:
        reached = list(found)
    except _Refused as refused:
        resolved.stops.append(_error(refused.kind, scenario, files, refused.detail, refused.remedy))
        return
    if not reached:
        return
    if facility.check:
        stop = _judge(facility, scenario, files, where, reached, fields)
        if stop is not None:
            resolved.stops.append(stop)
            return
    for model, key, _, _ in reached:
        earlier = resolved.reached.get((model, key))
        if earlier is not None and earlier != where:
            resolved.stops.append(
                _error(
                    "value-invalid",
                    scenario,
                    files,
                    f"`errors.{earlier}` and `errors.{where}` both reach {key} of model {model}",
                    f"state the errors of {key} once",
                )
            )
            return
    for model, key, _, _ in reached:
        resolved.reached[(model, key)] = where
        target = resolved.targets.setdefault(model, {}).setdefault(key, {})
        target.update({str(name): value for name, value in fields.items()})
        resolved.stated.setdefault(model, set()).add(where)


class _Refused(Exception):
    """A stated location that resolves to no target."""

    def __init__(self, kind: str, detail: str, remedy: str) -> None:
        super().__init__(detail)
        self.kind, self.detail, self.remedy = kind, detail, remedy


# Each resolver yields (model, target key, kind of location, extra) per target.


def _channel(facility: _Facility, address: str) -> Iterator[tuple[str, str, str, Any]]:
    if address not in facility.channels:
        return
    model = facility.records.wiring_model(address)
    if model is None:
        raise _Refused(
            "value-invalid",
            f"`errors.channels.{address}` names {address}, which no model wires",
            "state an error on a channel a model wires; the value of a channel no model "
            "wires is an override, under `overrides`",
        )
    yield model, facility.records.record_address(address), "channel", address


def _device(facility: _Facility, device: str) -> Iterator[tuple[str, str, str, Any]]:
    if device not in facility.devices:
        return
    elements = facility.device_elements.get(device, [])
    if not elements:
        raise _Refused(
            "value-invalid",
            f"`errors.devices.{device}` names device {device}, which has no lattice element "
            "a model wires",
            "state the error on a channel of the device under `errors.channels`, or wire the "
            "device's element",
        )
    models = sorted({model for model, _ in elements})
    if len(models) > 1:
        raise _Refused(
            "value-invalid",
            f"`errors.devices.{device}` reaches elements of models {' and '.join(models)}",
            "state the error per element under `errors.elements.<place>`",
        )
    for model, element in elements:
        yield model, element, "device", device


def _element(facility: _Facility, place: str, element: str) -> Iterator[tuple[str, str, str, Any]]:
    if place not in facility.places:
        return
    model = _one_model(facility, f"elements.{place}", place)
    yield model, element, "element", place


def _place(facility: _Facility, place: str) -> Iterator[tuple[str, str, str, Any]]:
    if place not in facility.places:
        return
    model = _one_model(facility, f"places.{place}", place)
    outside = [at for at in facility.places_of(model) if not _at_or_under(at, place)]
    if outside:
        whole = facility.whole_place(model)
        if whole is None:
            remedy = (
                f"no place holds the whole lattice of model {model}, whose devices lie at "
                f"{', '.join(facility.places_of(model))}; state the error per element under "
                "`errors.elements.<place>`, or add a place that holds them all"
            )
        else:
            remedy = (
                f"state it under `errors.places.{whole}`, the place that holds the whole lattice"
            )
        raise _Refused(
            "value-invalid",
            f"`errors.places.{place}` names place {place}, which holds only part of model "
            f"{model}'s lattice: its devices also lie at {', '.join(outside)}",
            remedy,
        )
    yield model, _LATTICE, "place", place


def _one_model(facility: _Facility, where: str, place: str) -> str:
    models = facility.models_at(place)
    if not models:
        raise _Refused(
            "value-invalid",
            f"`errors.{where}` names place {place}, at or under which no model wires a device",
            "name the place of a wired device",
        )
    if len(models) > 1:
        raise _Refused(
            "value-invalid",
            f"`errors.{where}` names place {place}, which leads to models {' and '.join(models)}",
            "name a place under it that leads to one model",
        )
    return models[0]


def _not_a_map_remedy(value: Any) -> str:
    """The fix for a bare value under ``errors``: a channel fault, or a start value."""
    from osprey_connectors.simulation.channel_faults import CHANNEL_FAULTS

    if isinstance(value, str) and value in CHANNEL_FAULTS:
        return (
            f"list the channel under `channel_faults.{value}`; an error is `{{<field>: <value>}}`"
        )
    return "state a start value under `overrides`, and an error as `{<field>: <value>}`"


# -- the roster ---------------------------------------------------------------------------


def _judge(
    facility: _Facility,
    scenario: Mapping[str, Any],
    files: list[str],
    where: str,
    reached: list[tuple[str, str, str, Any]],
    fields: Mapping[str, Any],
) -> FacilityBuildError | None:
    """The first stop of one stated location's fields against its model's roster."""
    model = reached[0][0]
    roster = facility.roster(model)
    if roster is None:
        from osprey_facility.validate import engine_missing

        # No plug-in here: the model is not simulated in this deployment, so
        # its errors are accepted unjudged, unless a bound route lacks it.
        return engine_missing(facility.models[model])
    if roster.refusal is not None:
        return None
    monitors = {s.address for s in roster.slots.values() if _scope(s) == _MONITOR_SCOPE}
    keys = [key for _, key, _, _ in reached]
    kind = reached[0][2]
    for name in sorted(fields, key=str):
        name = str(name)
        slot = f"errors.{where}.{name}"
        if kind == "element" and name == _ROLL and keys[0] in monitors:
            return _error(
                "value-invalid",
                scenario,
                files,
                f"`{slot}` states the roll of the monitor {keys[0]} by its element",
                f"state a monitor's roll on its device: {_monitor_roll_at(facility, model, keys[0])}",
            )
        if kind == "device" and len(keys) > 1:
            on_monitor = [key for key in keys if key in monitors]
            if name == _ROLL and on_monitor and len(on_monitor) < len(keys):
                others = [key for key in keys if key not in monitors]
                return _error(
                    "value-invalid",
                    scenario,
                    files,
                    f"`{slot}` reaches the monitor {', '.join(on_monitor)} and the element "
                    f"{', '.join(others)}",
                    f"state the roll of {', '.join(others)} under "
                    f"`errors.elements.{_place_of(facility, reached)}`; a monitor takes a roll "
                    "only on a device that holds no other wired element",
                )
            lacking = [key for key in keys if name not in roster.fields(key)]
            if lacking:
                return _error(
                    "value-invalid",
                    scenario,
                    files,
                    f"`{slot}`: element {', '.join(lacking)} of device {reached[0][3]} carries "
                    f"no `{name}`",
                    f"state `{name}` per element under "
                    f"`errors.elements.{_place_of(facility, reached)}`",
                )
        for key in keys:
            error = roster.fields(key).get(name)
            if error is None:
                return _unknown(
                    facility, roster, scenario, files, slot, reached, key, name, monitors
                )
        error = roster.fields(keys[0])[name]
        refused = list(_value_errors(str(scenario.get("name")), files, slot, fields[name], error))
        if refused:
            return refused[0]
    return None


def _unknown(
    facility: _Facility,
    roster: ErrorRoster,
    scenario: Mapping[str, Any],
    files: list[str],
    slot: str,
    reached: list[tuple[str, str, str, Any]],
    key: str,
    name: str,
    monitors: set[str],
) -> FacilityBuildError:
    model, _, kind, _ = reached[0]
    fields = roster.fields(key)
    if kind == "channel":
        element = roster.element(key)
        if name == _ROLL and element in monitors:
            return _error(
                "value-invalid",
                scenario,
                files,
                f"`{slot}` is not an error field of {key}",
                f"state `roll` on the monitor's device: {_monitor_roll_at(facility, model, element)}",
            )
    elif key in monitors and name in _ELEMENT_FIELDS:
        return _error(
            "value-invalid",
            scenario,
            files,
            f"`{slot}` is an element error on the monitor {key}",
            "a monitor takes readout errors: `roll` on its device, the others on "
            "its readings under `errors.channels`",
        )
    elif key == _LATTICE and not fields:
        return _error(
            "value-invalid",
            scenario,
            files,
            f"`{slot}`: model {model} declares no lattice error",
            f"remove `{slot.rsplit('.', 1)[0]}`; model {model} declares no lattice error",
        )
    elif not fields and name in _ELEMENT_FIELDS and (readings := _readings_of(roster, key)):
        return _error(
            "value-invalid",
            scenario,
            files,
            f"`{slot}`: the monitor {key} carries errors only on its readings",
            f"a monitor read only turn by turn carries no `{name}`; state its readout errors "
            f"under `errors.channels`: {', '.join(readings)}",
        )
    elif not fields:
        names = sorted({s.address for s in roster.slots.values() if _scope(s) == "element"})
        remedy = f"name a lattice element of model {model} that carries errors"
        closest = difflib.get_close_matches(key, names, n=3)
        if closest:
            remedy += f"; closest: {', '.join(closest)}"
        return _error(
            "value-invalid",
            scenario,
            files,
            f"`{slot}`: {key} carries no error of model {model}",
            remedy,
        )
    if fields:
        remedy = f"use one of {', '.join(sorted(fields))}"
    else:
        remedy = f"remove `{name}`; {key} carries no errors"
    target = "the lattice of model " + model if key == _LATTICE else key
    return _error(
        "value-invalid", scenario, files, f"`{slot}` is not an error field of {target}", remedy
    )


# -- helpers ------------------------------------------------------------------------------


def _wired_elements(
    record: Mapping[str, Any], channel: Mapping[str, Any] | None
) -> Iterator[tuple[str, str | None]]:
    """Each element a wiring record names, with the device it belongs to."""
    on = channel.get("on") if channel is not None else None
    own = on.get("device") if isinstance(on, dict) else None
    if "element" in record:
        yield str(record["element"]), None if own is None else str(own)
    for piece in record.get("slices") or []:
        device = piece.get("device", own)
        yield str(piece["element"]), None if device is None else str(device)


def _on(channel: Mapping[str, Any] | None, key: str) -> str | None:
    """The ``on.<key>`` of a channel record, as a string."""
    on = channel.get("on") if channel is not None else None
    value = on.get(key) if isinstance(on, dict) else None
    return None if value is None else str(value)


def _monitor_roll_at(facility: _Facility, model: str, element: str) -> str:
    """Where a monitor's roll is stated: its device's entry, or what that needs."""
    devices = sorted(
        device
        for device, held in facility.device_elements.items()
        if (model, element) in held and len(held) == 1
    )
    if devices:
        return f"`errors.devices.{devices[0]}`"
    return f"`errors.devices.<device>`, on a device whose one wired element is {element}"


def _readings_of(roster: ErrorRoster, element: str) -> list[str]:
    """The readings that carry an element's errors when the element itself carries none."""
    return sorted(
        {
            str(slot.address)
            for slot in roster.slots.values()
            if getattr(slot, "element", None) == element and slot.address != element
        }
    )


def _place_of(facility: _Facility, reached: list[tuple[str, str, str, Any]]) -> str:
    device = reached[0][3]
    place = facility.devices.get(str(device), {}).get("place")
    return "<place>" if place is None else str(place)


def _scope(slot: Any) -> str | None:
    return getattr(slot, "scope", None)


def _at_or_under(place: str, named: str) -> bool:
    return place == named or place.startswith(f"{named}/")


def _items(block: Any) -> list[tuple[str, Any]]:
    if not isinstance(block, Mapping):
        return []
    return sorted(((str(key), value) for key, value in block.items()), key=lambda kv: kv[0])


def _files(scenario: Mapping[str, Any]) -> list[str]:
    return [source_tree.keyed_file("scenarios", str(scenario.get("name")))]


def _error(
    kind: str, scenario: Mapping[str, Any], files: list[str], detail: str, remedy: str
) -> FacilityBuildError:
    return FacilityBuildError(
        kind, str(scenario.get("name")), files, remedy, record_kind="scenario", detail=detail
    )
