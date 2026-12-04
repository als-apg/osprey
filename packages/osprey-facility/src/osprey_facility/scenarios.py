"""The faults a scenario writes into a model, and the logbook it narrates.

A scenario faults a model in two spellings, both under ``faults.<model>``:

* by channel address, ``{<address>: {<fault field>: <value>}}``;
* by the engine's own fault name, ``{<engine variable>: <value>}``.

An engine may also declare faults keyed by something other than a channel --
the pyat engine's element errors, ``<element>/dx`` and the like, keyed by the
served deck element's name, and its ring-length error,
``lattice/circumference_error``, keyed by the word ``lattice``. Those take
the engine-name spelling, or the map spelling with the element or ``lattice``
in place of the address, ``{<element>: {dx: ...}}``.

The engine plug-in names what a model built from a wiring declares through
``fault_variables(wiring, settings)``: fault name -> a slot carrying ``address``,
``field``, ``value_range`` and ``options``. A plug-in is reached through the
``osprey_connectors.simulation.engines`` entry-point group, never by import. Every value
is coerced as a float and must lie inside its slot's ``value_range`` or equal
one of its ``options``.

A scenario's ``logbook`` block reads as :class:`ScenarioLogEntry` records
through :func:`scenario_logbook`; each entry's ``when`` is ``{days_ago,
time}``, resolved against the activation anchor when the entry is seeded.
An entry's ``attachments`` list names its pictures, each item one of
``{path: <picture file>}`` or ``{plot: <plot spec .json>}``, relative to the
scenario's own directory ``simulation/scenarios/<name>/``.

A scenario's ``sessions`` block parses through
:func:`~osprey_facility.sessions.parse_sessions`;
:func:`check_scenario_sessions` checks it against the facility. The tool
steps' server names are the framework's to check
(:mod:`osprey.registry.scenario_servers`); the build runs that check beside
these through its ``extra_checks``.

A scenario's ``requests`` block parses through
:func:`~osprey_facility.scenario_requests.parse_requests`; a malformed block
stops the build. :data:`REQUEST_KINDS` is the kinds a request may be.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterator, Mapping, Set
from datetime import time
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any

from osprey_connectors.relative_time import RelativeTimestamp
from osprey_connectors.simulation.logbook import ScenarioLogEntry, parse_log_attachments
from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError, exact_number, quoted_slots
from osprey_facility.scenario_requests import REQUEST_KINDS, parse_requests
from osprey_facility.sessions import SessionTurn, parse_sessions

__all__ = [
    "REQUEST_KINDS",
    "FaultRoster",
    "ScenarioLogEntry",
    "check_scenario_attachments",
    "check_scenario_engines",
    "check_scenario_events",
    "check_scenario_sessions",
    "engine_plugin",
    "fault_roster",
    "map_fault_errors",
    "scenario_logbook",
]


def scenario_logbook(
    scenario: Mapping[str, Any], directory: Path | None = None
) -> tuple[ScenarioLogEntry, ...]:
    """The entries a scenario's ``logbook`` block narrates, in block order.

    Args:
        scenario: One scenario record: its ``name`` and, when stated, its
            ``logbook`` list.
        directory: The scenario's own directory, which its entries'
            ``attachments`` resolve against; needed only when an entry
            attaches a picture.

    Returns:
        The entries; empty when the scenario states no logbook. A shipped
        picture is its absolute path inside ``directory``, a plot spec its
        parsed spec.

    Raises:
        ValueError: An entry is malformed, or attaches a picture with no
            ``directory`` given; the message names the scenario, the entry and
            the key.
    """
    name = str(scenario.get("name"))
    raw = scenario.get("logbook") or []
    if not isinstance(raw, list):
        raise ValueError(f"Scenario {name!r} logbook: must be a list of entries")
    return tuple(_log_entry(name, item, directory) for item in raw)


def _log_entry(scenario: str, raw: Any, directory: Path | None) -> ScenarioLogEntry:
    prefix = f"Scenario {scenario!r} logbook"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}: each entry must be a mapping")
    entry_id = raw.get("entry_id")
    if not isinstance(entry_id, str) or not entry_id:
        raise ValueError(f"{prefix}: 'entry_id' must be a non-empty string, got {entry_id!r}")
    prefix = f"{prefix} entry {entry_id!r}"

    def text(key: str) -> str:
        value = raw.get(key)
        if not isinstance(value, str):
            raise ValueError(f"{prefix}: {key!r} must be a string, got {value!r}")
        return value

    def strings(key: str) -> tuple[str, ...]:
        value = raw.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{prefix}: {key!r} must be a list of strings, got {value!r}")
        return tuple(value)

    loto_tag = raw.get("loto_tag")
    if loto_tag is not None and not isinstance(loto_tag, str):
        raise ValueError(f"{prefix}: 'loto_tag' must be a string or null, got {loto_tag!r}")
    extra = raw.get("extra", {})
    if not isinstance(extra, Mapping):
        raise ValueError(f"{prefix}: 'extra' must be a mapping, got {extra!r}")
    attachments = raw.get("attachments", [])
    if attachments and directory is None:
        raise ValueError(f"{prefix}: 'attachments' resolve against the scenario's directory")
    return ScenarioLogEntry(
        entry_id=entry_id,
        when=_relative_timestamp(prefix, raw.get("when")),
        author=text("author"),
        title=text("title"),
        text=text("text"),
        tags=strings("tags"),
        categories=strings("categories"),
        loto_tag=loto_tag,
        extra=dict(extra),
        attachments=(
            parse_log_attachments(prefix, attachments, directory) if directory is not None else ()
        ),
    )


def _relative_timestamp(prefix: str, raw: Any) -> RelativeTimestamp:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}: 'when' must be a mapping with 'days_ago' and 'time'")
    days_ago = raw.get("days_ago")
    if isinstance(days_ago, bool) or not isinstance(days_ago, int) or days_ago < 0:
        raise ValueError(f"{prefix}: 'days_ago' must be a non-negative integer, got {days_ago!r}")
    raw_time = raw.get("time")
    if not isinstance(raw_time, str):
        raise ValueError(f"{prefix}: 'when.time' must be an 'HH:MM:SS' string, got {raw_time!r}")
    try:
        parsed = time.fromisoformat(raw_time)
    except ValueError:
        raise ValueError(
            f"{prefix}: 'when.time' must be a valid 'HH:MM:SS' time of day, got {raw_time!r}"
        ) from None
    if parsed.tzinfo is not None:
        raise ValueError(
            f"{prefix}: 'when.time' is local time and must not carry a timezone offset, "
            f"got {raw_time!r}"
        )
    return RelativeTimestamp(days_ago=days_ago, time=parsed)


class FaultRoster:
    """The faults one model's engine declares, by fault name and by address.

    Attributes:
        engine: The engine's name.
        slots: Fault name -> slot (``address``, ``field``, ``value_range``,
            ``options``, ``element``).
        refusal: The engine's own words when it refused to declare the
            model's faults (the roster then has no slot), else ``None``.
    """

    def __init__(
        self,
        engine: str,
        slots: Mapping[str, Any],
        *,
        wiring: list[dict[str, Any]] | None = None,
        scenario_stops: Any = None,
        refusal: str | None = None,
    ) -> None:
        self.engine = engine
        self.slots = dict(slots)
        self.refusal = refusal
        self._wiring = list(wiring or [])
        self._scenario_stops = scenario_stops

    def stops(self, faults: Mapping[str, Any]) -> list[tuple[str, str, str]]:
        """The engine's refusals of one scenario's faults on this model.

        Args:
            faults: The scenario's faults on the model, by key, channel-keyed
                ones included.

        Returns:
            ``(fault, detail, remedy)`` per refusal; none when the plug-in
            states no ``scenario_stops``.
        """
        if self._scenario_stops is None:
            return []
        return [
            (str(fault), str(detail), str(remedy))
            for fault, detail, remedy in self._scenario_stops(self._wiring, dict(faults))
        ]

    def fields(self, address: str) -> dict[str, Any]:
        """The fault fields ``address`` carries, each with its slot."""
        return {slot.field: slot for slot in self.slots.values() if slot.address == address}

    def element(self, address: str) -> str | None:
        """The element ``address`` is wired to, as its fault slots name it."""
        for slot in self.slots.values():
            if slot.address == address and getattr(slot, "element", None) is not None:
                return str(slot.element)
        return None

    def sibling(self, address: str, field: str) -> str | None:
        """The address on the same element that carries ``field``, if another does."""
        element = self.element(address)
        if element is None:
            return None
        for slot in self.slots.values():
            if (
                slot.field == field
                and slot.address != address
                and getattr(slot, "element", None) == element
            ):
                return str(slot.address)
        return None


def engine_plugin(name: str) -> ModuleType | None:
    """The engine plug-in registered under ``name``, loaded.

    The plug-in is resolved through the engines entry-point group
    (:data:`osprey_connectors.simulation.engines.ENGINE_GROUP`); no engine code
    is imported by name.

    Args:
        name: The engine name, a model record's ``engine``.

    Returns:
        The plug-in module; ``None`` when nothing is registered under ``name``.
    """
    from osprey_connectors.simulation.engines import ENGINE_GROUP

    engines = metadata.entry_points(group=ENGINE_GROUP)
    if name not in engines.names:
        return None
    plugin: ModuleType = engines[name].load()
    return plugin


def fault_roster(
    model: Mapping[str, Any], channels: Mapping[str, Mapping[str, Any]]
) -> FaultRoster | None:
    """The faults ``model``'s engine declares for its wiring and settings.

    A wiring record without a ``direction`` takes ``write`` when its channel
    is a setpoint, else ``read``.

    Args:
        model: The model record.
        channels: Every channel record, by address.

    Returns:
        The roster; ``None`` when no plug-in is registered under the model's
        engine name. A plug-in without ``fault_variables`` declares no faults;
        one without ``scenario_stops`` refuses no scenario. A plug-in whose
        ``fault_variables`` raises ``ValueError`` refuses the model: the
        roster has no slot and carries the text as its ``refusal``.
    """
    name = str(model.get("engine"))
    plugin = engine_plugin(name)
    if plugin is None:
        return None
    wiring = [
        {**record, "direction": record.get("direction", _direction(channels, record))}
        for record in model.get("wiring") or []
        if isinstance(record, dict)
    ]
    declare = getattr(plugin, "fault_variables", None)
    refusal = None
    try:
        slots = declare(wiring, model.get("settings")) if declare is not None else {}
    except ValueError as exc:
        slots, refusal = {}, str(exc)
    return FaultRoster(
        name,
        slots,
        wiring=wiring,
        scenario_stops=getattr(plugin, "scenario_stops", None),
        refusal=refusal,
    )


def _direction(channels: Mapping[str, Mapping[str, Any]], record: Mapping[str, Any]) -> str:
    channel = channels.get(str(record.get("address")), {})
    return "write" if channel.get("role") == "setpoint" else "read"


def _error(kind: str, name: str, files: list[str], detail: str, remedy: str) -> FacilityBuildError:
    return FacilityBuildError(kind, name, files, remedy, record_kind="scenario", detail=detail)


def _value_errors(
    name: str, files: list[str], slot: str, value: Any, fault: Any
) -> Iterator[FacilityBuildError]:
    """Coerce one fault value as a float and hold it to its slot's range or options."""
    from osprey_connectors.simulation.values import coerce

    try:
        number = coerce(value, "float", None, None)
    except ValueError as exc:
        yield _error(
            "value-invalid", name, files, f"`{slot}`: {exc}", f"write a float value for `{slot}`"
        )
        return
    options = getattr(fault, "options", None)
    if options is not None:
        if number in options:
            return
        listing = ", ".join(f"{o:g}" for o in options)
        yield _error(
            "seed-invalid",
            name,
            files,
            f"`{slot}` {number:g} is not one of {listing}",
            f"write one of {listing}",
        )
        return
    bounds = fault.value_range
    if bounds is None:
        return
    low, high = bounds
    if low <= number <= high:
        return
    yield _error(
        "seed-invalid",
        name,
        files,
        f"`{slot}` {exact_number(number)} lies {'below' if number < low else 'above'} its range "
        f"[{exact_number(low)}, {exact_number(high)}]",
        f"write a value inside [{exact_number(low)}, {exact_number(high)}]",
    )


def map_fault_errors(
    name: str,
    files: list[str],
    model: str,
    address: str,
    value: Mapping[str, Any],
    roster: FaultRoster,
) -> list[FacilityBuildError]:
    """Check a ``{<fault field>: <value>}`` map a scenario writes on one address.

    Args:
        name: The scenario's name.
        files: The scenario's file.
        model: The model the map sits under.
        address: The faulted channel's address.
        value: The map.
        roster: The model's fault roster.

    Returns:
        One stop per field that is not a fault field of ``address``, whose
        value is not a float, or whose value lies outside its range or is not
        one of its options.
    """
    errors: list[FacilityBuildError] = []
    fields = roster.fields(address)
    for field_name in sorted(value, key=str):
        field = str(field_name)
        slot = f"faults.{model}.{address}.{field}"
        fault = fields.get(field)
        if fault is None:
            errors.append(_unknown_field(name, files, slot, address, field, fields, roster))
            continue
        errors.extend(_value_errors(name, files, slot, value[field_name], fault))
    return errors


def _unknown_field(
    name: str,
    files: list[str],
    slot: str,
    address: str,
    field: str,
    fields: Mapping[str, Any],
    roster: FaultRoster,
) -> FacilityBuildError:
    detail = f"{slot} is not a fault field of {address}"
    sibling = roster.sibling(address, field)
    if sibling is not None:
        remedy = f"move `{field}` to {sibling}, which carries it for {roster.element(address)}"
    elif fields:
        remedy = f"use one of {', '.join(sorted(fields))}"
    else:
        remedy = f"write a value for {address} itself; it carries no fault fields"
    return _error("value-invalid", name, files, detail, remedy)


def check_scenario_attachments(
    document: Mapping[str, Any], facility_dir: Path
) -> list[FacilityBuildError]:
    """Check every file a scenario's logbook entries attach.

    Each item of an entry's ``attachments`` is one of ``{path: <picture>}`` or
    ``{plot: <plot spec .json>}``, relative to ``simulation/scenarios/<name>/``. A path
    that leaves that directory, an item of another shape, a picture whose
    suffix or bytes are not an accepted image, or a plot spec that is not a
    valid ``.json`` spec is ``value-invalid``; a named file that does not
    exist is ``reference-missing``.

    Args:
        document: The combined document.
        facility_dir: The ``facility`` directory the scenarios came from.

    Returns:
        Every stop, in scenario, entry and item order.
    """
    errors: list[FacilityBuildError] = []
    for scenario in document.get("scenarios") or []:
        if not isinstance(scenario, dict) or not isinstance(scenario.get("logbook"), list):
            continue
        name = str(scenario.get("name"))
        files = [source_tree.keyed_file("scenarios", name)]
        root = (facility_dir / source_tree.keyed_dir("scenarios", name)).resolve()
        for entry in scenario["logbook"]:
            if not isinstance(entry, dict):
                continue
            slot = f"logbook.{entry.get('entry_id')}.attachments"
            items = entry.get("attachments", [])
            if not isinstance(items, list):
                errors.append(
                    _error(
                        "value-invalid",
                        name,
                        files,
                        f"`{slot}` must be a list, got {items!r}",
                        f"write `{slot}` as a list of `path` or `plot` items",
                    )
                )
                continue
            for item in items:
                errors.extend(_attachment_errors(name, files, slot, root, item))
    return errors


def _attachment_errors(
    name: str, files: list[str], slot: str, root: Path, item: Any
) -> Iterator[FacilityBuildError]:
    """The stops of one attachment item of a scenario's logbook entry."""
    from osprey_connectors.simulation.logbook import (
        IMAGE_SIGNATURES,
        SIGNATURE_BYTES,
        matches_signature,
        parse_plot_spec,
    )

    where = f"{source_tree.keyed_dir('scenarios', name)}/"
    if not isinstance(item, Mapping) or len(item) != 1 or next(iter(item)) not in ("path", "plot"):
        yield _error(
            "value-invalid",
            name,
            files,
            f"`{slot}` item {item!r} is not one of `path` or `plot`",
            f"write each item of `{slot}` as `path: <picture>` or `plot: <plot spec .json>`",
        )
        return
    ((key, rel),) = item.items()
    if not isinstance(rel, str) or not rel:
        yield _error(
            "value-invalid",
            name,
            files,
            f"`{slot}` {key} must be a non-empty path, got {rel!r}",
            f"name a file inside {where}",
        )
        return
    path = (root / rel).resolve()
    if Path(rel).is_absolute() or not path.is_relative_to(root):
        yield _error(
            "value-invalid",
            name,
            files,
            f"`{slot}` {key} {rel} leaves {where}",
            f"name a file inside {where}",
        )
        return
    if key == "plot" and path.suffix.lower() != ".json":
        yield _error(
            "value-invalid",
            name,
            files,
            f"`{slot}` plot {rel} is not a .json plot spec",
            "name a .json plot spec, or attach the picture as `path`",
        )
        return
    signatures = IMAGE_SIGNATURES.get(path.suffix.lower()) if key == "path" else None
    if key == "path" and signatures is None:
        accepted = ", ".join(sorted(IMAGE_SIGNATURES))
        yield _error(
            "value-invalid",
            name,
            files,
            f"`{slot}` path {rel} is not a picture (accepted: {accepted})",
            f"attach a picture with one of the suffixes {accepted}",
        )
        return
    if not path.is_file():
        yield _error(
            "reference-missing",
            name,
            files,
            f"`{slot}` names {where}{rel}, which does not exist",
            f"add {where}{rel} or correct `{slot}`",
        )
        return
    if signatures is not None:
        with path.open("rb") as handle:
            head = handle.read(SIGNATURE_BYTES)
        if not any(matches_signature(head, signature) for signature in signatures):
            yield _error(
                "value-invalid",
                name,
                files,
                f"`{slot}` path {rel} does not hold {path.suffix.lower()} image data",
                f"replace {where}{rel} with a {path.suffix.lower()} picture",
            )
        return
    try:
        parse_plot_spec(json.loads(path.read_text(encoding="utf-8")), f"plot spec {rel}")
    except (ValueError, UnicodeDecodeError) as exc:
        yield _error(
            "value-invalid",
            name,
            files,
            f"`{slot}` plot {rel} is not a valid plot spec: {exc}",
            f"correct {where}{rel}",
        )


#: The keys that place an archiver event; an event states exactly one.
_EVENT_POSITIONS = ("at", "at_offset", "at_time", "at_when")

#: The keys each archiver event shape carries besides its position.
_EVENT_VALUE_KEYS: dict[str, tuple[str, ...]] = {
    "burst": ("amplitude", "decay_s"),
    "loss": ("amount",),
    "ramp": ("to",),
    "spike": ("amplitude", "width"),
    "step": ("to",),
}

#: The optional slow tail of a ``burst``: both keys or neither.
_BURST_TAIL = ("tail_share", "tail_decay_s")

#: The keys that hold a duration or a size, read as greater than 0.
_EVENT_POSITIVE = ("width", "decay_s", "tail_decay_s", "amount")

#: The keys holding a window fraction, read on the closed interval 0 to 1.
_EVENT_FRACTIONS = ("at", "until")

#: The ``ramp`` end key each position key pairs with.
_RAMP_UNTIL = {"at": "until", "at_offset": "until_offset"}

#: The optional ``step`` end key each position key pairs with; a daily
#: ``at_time`` step has none.
_STEP_UNTIL = {"at": "until", "at_offset": "until_offset", "at_when": "until_when"}


def check_scenario_events(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """Check every event of every scenario's ``archiver`` entries.

    An event has a known shape (``step``, ``ramp``, ``spike``, ``burst``,
    ``loss``) and that shape's keys, exactly one position key (``at``, ``at_offset``, ``at_time``,
    ``at_when``), a number wherever the archive reads one, and a shape other
    than ``step`` only on a ``float`` channel. A ``ramp`` is placed by ``at``
    with ``until`` or by ``at_offset`` with ``until_offset``. A ``step`` may
    end, on a ``float`` channel only, by the key its position pairs with
    (``until``, ``until_offset``, ``until_when``), later than its start; a
    daily ``at_time`` step never ends. ``at`` and
    ``until`` lie from 0 to 1, a ``width``, ``decay_s``, ``tail_decay_s`` and
    ``amount`` are greater than 0, a ``burst`` states ``tail_share`` (above 0,
    below 1) and ``tail_decay_s`` together or neither, ``at_time`` is
    an ``HH:MM[:SS]`` time of day, ``at_when`` is ``{days_ago: <int>, time:
    HH:MM[:SS]}``, and a ``to`` coerces to the channel's value type, options
    and shape. An entry naming no channel is left to the reference check.
    Each malformed event is one ``value-invalid``.

    Args:
        document: The combined document.

    Returns:
        Every stop, in scenario, entry and event order.
    """
    from osprey_connectors.simulation.values import DEFAULT_VALUE_TYPE

    channels = {str(c["id"]): c for c in document.get("channels") or [] if isinstance(c, dict)}
    shapes = ", ".join(f"`{shape}`" for shape in sorted(_EVENT_VALUE_KEYS))
    errors: list[FacilityBuildError] = []
    for scenario in document.get("scenarios") or []:
        if not isinstance(scenario, dict) or not isinstance(scenario.get("archiver"), list):
            continue
        name = str(scenario.get("name"))
        files = [source_tree.keyed_file("scenarios", name)]
        for entry in scenario["archiver"]:
            if not isinstance(entry, dict) or str(entry.get("channel")) not in channels:
                continue
            address = str(entry["channel"])
            channel = channels[address]
            value_type = channel.get("value_type") or DEFAULT_VALUE_TYPE
            events = entry.get("events", [])
            if not isinstance(events, list):
                errors.append(
                    _error(
                        "value-invalid",
                        name,
                        files,
                        f"{files[0]} `archiver` events of channel {address} are not a list",
                        f"write the events of channel {address} as a list",
                    )
                )
                continue
            for index, event in enumerate(events, start=1):
                where = f"{files[0]} `archiver` event {index} of channel {address}"
                problem = _event_problem(event, channel, value_type, shapes)
                if problem is not None:
                    detail, remedy = problem
                    errors.append(_error("value-invalid", name, files, f"{where} {detail}", remedy))
    errors.extend(check_scenario_sessions(document))
    errors.extend(_check_scenario_requests(document))
    return errors


def _check_scenario_requests(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """Check every scenario's ``requests`` block: one ``value-invalid`` per malformed block."""
    errors: list[FacilityBuildError] = []
    for scenario in document.get("scenarios") or []:
        if not isinstance(scenario, dict) or scenario.get("requests") is None:
            continue
        name = str(scenario.get("name"))
        files = [source_tree.keyed_file("scenarios", name)]
        try:
            parse_requests(scenario["requests"], prefix=f"{files[0]} `requests`")
        except ValueError as exc:
            errors.append(
                _error(
                    "value-invalid",
                    name,
                    files,
                    str(exc),
                    f"correct the `requests` block of {files[0]} where the message points",
                )
            )
    return errors


#: The scenario whose logbook entries every scenario's sessions may cite.
_SHARED_LOGBOOK_SCENARIO = "nominal"


def check_scenario_sessions(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """Check every scenario's ``sessions`` block against the facility.

    The block parses through the session model, which refuses a malformed
    shape and a controls tool input naming a channel its turn's ``channels:``
    lacks; that is one ``value-invalid``. A parsed block's turns then name, in
    ``channels:``, only channels of the facility, and in ``logbook_ids:``, only
    entries of the ``nominal`` scenario's logbook or the scenario's own; each
    miss is one ``reference-missing``. The tool steps' server names are left to
    the framework's check (:mod:`osprey.registry.scenario_servers`).
    :func:`check_scenario_events` runs this check, so its stops join the
    build's scenario errors.

    Args:
        document: The combined document.

    Returns:
        Every stop, in scenario, session, part and turn order.
    """
    channels = {str(c["id"]) for c in document.get("channels") or [] if isinstance(c, dict)}
    scenarios = [s for s in document.get("scenarios") or [] if isinstance(s, dict)]
    shared = {
        entry_id
        for scenario in scenarios
        if scenario.get("name") == _SHARED_LOGBOOK_SCENARIO
        for entry_id in _logbook_ids(scenario)
    }
    errors: list[FacilityBuildError] = []
    for scenario in scenarios:
        if scenario.get("sessions") is None:
            continue
        name = str(scenario.get("name"))
        files = [source_tree.keyed_file("scenarios", name)]
        try:
            sessions = parse_sessions(scenario["sessions"], prefix=f"{files[0]} `sessions`")
        except ValueError as exc:
            errors.append(
                _error(
                    "value-invalid",
                    name,
                    files,
                    str(exc),
                    f"correct the `sessions` block of {files[0]} where the message points",
                )
            )
            continue
        citable = shared | _logbook_ids(scenario)
        for s, session in enumerate(sessions):
            for p, part in enumerate(session.parts):
                for t, turn in enumerate(part.turns):
                    slot = f"sessions[{s}].parts[{p}].turns[{t}]"
                    errors.extend(_turn_errors(name, files, slot, turn, channels, citable))
    return errors


def _turn_errors(
    name: str,
    files: list[str],
    slot: str,
    turn: SessionTurn,
    channels: Set[str],
    citable: Set[str],
) -> Iterator[FacilityBuildError]:
    """A parsed turn's names the facility does not hold, one stop each."""
    where = f"{files[0]} `{slot}"
    for channel in turn.channels:
        if channel not in channels:
            yield _error(
                "reference-missing",
                name,
                files,
                f"{where}.channels` names channel {channel}",
                f"add channel {channel} or correct `{slot}.channels`",
            )
    for entry_id in turn.logbook_ids:
        if entry_id not in citable:
            yield _error(
                "reference-missing",
                name,
                files,
                f"{where}.logbook_ids` names logbook entry {entry_id}, which neither "
                f"`{_SHARED_LOGBOOK_SCENARIO}` nor this scenario states",
                f"add entry {entry_id} to this scenario's `logbook` or correct "
                f"`{slot}.logbook_ids`",
            )


def _logbook_ids(scenario: Mapping[str, Any]) -> set[str]:
    """The ``entry_id`` of every well-formed entry of a scenario's ``logbook``."""
    logbook = scenario.get("logbook")
    if not isinstance(logbook, list):
        return set()
    return {
        entry["entry_id"]
        for entry in logbook
        if isinstance(entry, Mapping) and isinstance(entry.get("entry_id"), str)
    }


def _event_problem(
    event: Any, channel: Mapping[str, Any], value_type: str, shapes: str
) -> tuple[str, str] | None:
    """The first broken rule of one archiver event, as ``(detail, remedy)``."""
    if not isinstance(event, Mapping):
        return f"is {event!r}, not a mapping", "write the event as a mapping with a `shape`"
    shape = event.get("shape")
    if not isinstance(shape, str) or shape not in _EVENT_VALUE_KEYS:
        return f"has shape {shape!r}, not one of {shapes}", f"write `shape` as one of {shapes}"
    positions = [key for key in _EVENT_POSITIONS if key in event]
    if len(positions) != 1:
        stated = f" ({quoted_slots(positions)})" if positions else ""
        return (
            f"states {len(positions)} position keys{stated}",
            f"state exactly one of {quoted_slots(_EVENT_POSITIONS)}",
        )
    (position,) = positions
    required = list(_EVENT_VALUE_KEYS[shape])
    if shape == "ramp":
        until = _RAMP_UNTIL.get(position)
        if until is None:
            return (
                f"places a `ramp` by `{position}`",
                "place the `ramp` by `at` with `until`, or by `at_offset` with `until_offset`",
            )
        required.append(until)
    if shape == "step":
        ends = [key for key in _STEP_UNTIL.values() if key in event]
        if ends and position == "at_time":
            return (
                f"ends an `at_time` step with {quoted_slots(ends)}",
                "drop the end, or place the step by `at`, `at_offset` or `at_when`",
            )
        if ends and value_type != "float":
            return (
                f"ends a `step` on a {value_type} channel",
                "drop the end, or move the bounded step to a float channel",
            )
        if ends and ends != [_STEP_UNTIL[position]]:
            return (
                f"ends a `step` placed by `{position}` with {quoted_slots(ends)}",
                f"end a step placed by `{position}` with `{_STEP_UNTIL[position]}` only",
            )
        required += ends
    if shape == "burst":
        tail = [key for key in _BURST_TAIL if key in event]
        if len(tail) == 1:
            return (
                f"states {quoted_slots(tail)} without the rest of its tail",
                f"state {quoted_slots(_BURST_TAIL)} together, or neither",
            )
        required += tail
    missing = [key for key in required if key not in event]
    if missing:
        return f"lacks {quoted_slots(missing)}", f"give the `{shape}` event {quoted_slots(missing)}"
    numbers = [key for key in (position, *required) if key in ("at", "at_offset")]
    numbers += [key for key in required if key not in ("to", "until_when")]
    for key in numbers:
        value = event[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"has `{key}` {value!r}, not a number", f"write `{key}` as a number"
    for key in _EVENT_FRACTIONS:
        if key in numbers and not 0.0 <= event[key] <= 1.0:
            return (
                f"has `{key}` {event[key]!r}, outside 0 to 1",
                f"write `{key}` as a window fraction from 0 to 1",
            )
    for key in _EVENT_POSITIVE:
        if key in numbers and event[key] <= 0:
            return (
                f"has `{key}` {event[key]!r}, not greater than 0",
                f"write `{key}` as a number greater than 0",
            )
    if "tail_share" in numbers and not 0.0 < event["tail_share"] < 1.0:
        return (
            f"has `tail_share` {event['tail_share']!r}, not between 0 and 1",
            "write `tail_share` as the slow tail's fraction of the amplitude, above 0 and below 1",
        )
    # The logbook reads the same {days_ago, time} grammar; a value it refuses
    # must not be served misplaced here.
    offset = "time is local time and must not carry a timezone offset"
    if position == "at_time":
        at_time = event["at_time"]
        if _time_of_day(at_time) is None:
            return (
                f"has `at_time` {at_time!r}, not an HH:MM[:SS] time of day",
                "write `at_time` as HH:MM:SS",
            )
        if _has_offset(at_time):
            return (
                f"has `at_time` {at_time!r}; {offset}",
                "write `at_time` as HH:MM:SS without an offset",
            )
    for key in ("at_when", "until_when"):
        if key not in (position, *required):
            continue
        when = event[key]
        if not _relative_when(when):
            return (
                f"has `{key}` {when!r}, not {{days_ago: <int>, time: HH:MM[:SS]}}",
                f"write `{key}` as {{days_ago: <int>, time: HH:MM:SS}}",
            )
        if when["days_ago"] < 0:
            return (
                f"has `{key}` {when!r}; days_ago must be a non-negative integer",
                "write `days_ago` as 0 or more",
            )
        if _has_offset(when["time"]):
            return (
                f"has `{key}` {when!r}; {offset}",
                f"write `{key}.time` as HH:MM:SS without an offset",
            )
    if shape == "step" and _STEP_UNTIL.get(position) in event:
        until = _STEP_UNTIL[position]
        if not _ends_after(event[position], event[until]):
            return (
                f"ends at `{until}` {event[until]!r}, not after `{position}` {event[position]!r}",
                f"write `{until}` later than `{position}`",
            )
    if shape != "step" and value_type != "float":
        return (
            f"is a `{shape}` on a {value_type} channel",
            "use a `step` event, or move the event to a float channel",
        )
    if "to" in required:
        from osprey_connectors.simulation.values import coerce

        try:
            coerce(event["to"], value_type, channel.get("options"), channel.get("shape"))
        except ValueError as exc:
            return (
                f"has `to` {event['to']!r}, {exc}",
                f"write `to` as a value the {value_type} channel holds",
            )
    return None


def _time_of_day(value: Any) -> time | None:
    """``value`` read as a time of day, or ``None`` when it is not one."""
    if not isinstance(value, str):
        return None
    try:
        return time.fromisoformat(value)
    except ValueError:
        return None


def _has_offset(value: Any) -> bool:
    """Whether ``value``, a readable time of day, carries a timezone offset."""
    parsed = _time_of_day(value)
    return parsed is not None and parsed.tzinfo is not None


def _ends_after(start: Any, end: Any) -> bool:
    """Whether ``end`` lies after ``start``: two numbers, or two ``{days_ago, time}``."""
    if isinstance(start, Mapping):
        # More days ago is earlier; on the same day the later time of day is later.
        return bool(
            (-start["days_ago"], _time_of_day(start["time"]))
            < (-end["days_ago"], _time_of_day(end["time"]))
        )
    return bool(end > start)


def _relative_when(value: Any) -> bool:
    """Whether ``value`` is ``{days_ago: <int>, time: HH:MM[:SS]}``."""
    if not isinstance(value, Mapping):
        return False
    days_ago = value.get("days_ago")
    if isinstance(days_ago, bool) or not isinstance(days_ago, int):
        return False
    return _time_of_day(value.get("time")) is not None


def check_scenario_engines(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """Check every scenario fault keyed by an engine variable rather than a channel.

    A key under ``faults.<model>`` that names no channel must be one of the
    fault names the model's engine declares (``engine-invalid`` otherwise);
    its value is coerced as a float and held to that fault's range. The
    engine's optional ``scenario_stops(wiring, faults)`` sees every fault of
    the model, channel-keyed ones included, and each refusal it returns is an
    ``engine-invalid`` stop carrying the plug-in's remedy. A model whose
    engine refuses to declare its faults at all is one ``engine-invalid`` stop
    on the model, whether or not a scenario names it, and none of its
    scenario faults is judged.

    Args:
        document: The combined document, its wiring slots filled.

    Returns:
        Every stop, in scenario, model and key order.
    """
    channels = {str(c["id"]): c for c in document.get("channels") or [] if isinstance(c, dict)}
    models = {str(m["name"]): m for m in document.get("models") or [] if isinstance(m, dict)}
    rosters = {name: fault_roster(model, channels) for name, model in models.items()}
    errors = [
        _roster_refused(models[name], roster)
        for name, roster in rosters.items()
        if roster is not None and roster.refusal is not None
    ]
    for scenario in document.get("scenarios") or []:
        if not isinstance(scenario, dict) or not isinstance(scenario.get("faults"), dict):
            continue
        name = str(scenario.get("name"))
        files = [source_tree.keyed_file("scenarios", name)]
        for model_name, targets in sorted(scenario["faults"].items(), key=lambda kv: str(kv[0])):
            model = models.get(str(model_name))
            if model is None or not isinstance(targets, dict):
                continue
            roster = rosters[str(model_name)]
            if roster is not None and roster.refusal is not None:
                continue
            if roster is not None:
                errors.extend(
                    _error(
                        "engine-invalid",
                        name,
                        files,
                        f"`faults.{model_name}.{fault}`: {detail}",
                        remedy,
                    )
                    for fault, detail, remedy in roster.stops(targets)
                )
            keys = sorted((k for k in targets if str(k) not in channels), key=str)
            if not keys:
                continue
            for key in keys:
                errors.extend(
                    _named_fault(name, files, str(model_name), str(key), targets[key], roster)
                )
    return errors


def _roster_refused(model: Mapping[str, Any], roster: FaultRoster) -> FacilityBuildError:
    from osprey_facility.validate import stating_files

    return FacilityBuildError(
        "engine-invalid",
        str(model.get("name")),
        stating_files(model, None, fallback=source_tree.path("models")),
        f"correct the model's settings or wiring so its {roster.engine} engine can declare its "
        "faults",
        record_kind="model",
        detail=str(roster.refusal),
    )


def _named_fault(
    name: str,
    files: list[str],
    model: str,
    key: str,
    value: Any,
    roster: FaultRoster | None,
) -> Iterator[FacilityBuildError]:
    slots = roster.slots if roster is not None else {}
    slot = f"faults.{model}.{key}"
    if isinstance(value, Mapping) and roster is not None and roster.fields(key):
        yield from map_fault_errors(name, files, model, key, value, roster)
        return
    fault = slots.get(key)
    if fault is None:
        engine = roster.engine if roster is not None else "engine"
        article = "an" if engine[:1] in "aeiou" else "a"
        remedy = (
            f"name a channel address or {article} {engine} variable "
            "(<address>/<field>, or <element>/<field> for an element error)"
        )
        closest = difflib.get_close_matches(key, sorted(slots), n=3)
        if closest:
            remedy += f"; closest: {', '.join(closest)}"
        yield _error(
            "engine-invalid",
            name,
            files,
            f"{slot} names no channel and no {engine} variable",
            remedy,
        )
        return
    yield from _value_errors(name, files, slot, value, fault)
