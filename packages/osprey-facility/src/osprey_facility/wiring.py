"""The computed slots of every wiring record.

A wiring record carries eight slots the build fills and no author states:
``direction``, ``unit``, ``default``, ``value_range``, ``engine_role``,
``plane``, ``refresh`` and ``marks``. ``default`` waits for a deck, or for an
engine that sets ``deckless_start_values`` and so starts a deckless model's
setpoints itself; ``engine_role``, ``plane``,
``refresh`` and ``marks`` wait for an engine, and are what the model's engine
``describe()`` says the record is, in the facility schema's words;
``direction``, ``unit`` and ``value_range`` are filled for every model. This module is their one writer: it loads each physics model's engine
once, and the simulator view reads the description from the record. It runs
after S5, so every id a record names resolves and the record rules hold, and
before S6, whose checks compare against the ``default`` it writes.

A wired element the deck does not hold exactly once stops with one line naming
the wiring record, whichever slice or role it sits on: ``wiring-conflict`` when
the deck repeats it, ``engine-invalid`` when the deck lacks it
(``element_stop``). An engine signals such a stop by raising a
``FacilityBuildError`` that carries ``element`` and ``count`` (0 absent, above 1
repeated). Every engine stop on a wiring record names the file that states the
record as its source.

Once the records are described, the stage marks each command channel
``command: true``: a setpoint whose vocabulary signal is a command word
(:func:`osprey_facility.pairing.is_command_signal`), or a channel some model's
engine marks ``command``, under each address its record names. A channel whose signal is a command word that an
engine describes without the mark stops (``engine-invalid``). Whatever fires or
judges a command reads this mark and no rule of its own. With every command
marked, each command's ``timeout_s`` and its status's ``idle``, and each
setpoint's ``started_by`` and ``stopped_by``, are held to the command rules
(:func:`osprey_facility.validate.check_commands`), which stop with
``command-invalid``, and each detector's ``acquire`` and ``results`` to the
detector rules (:func:`osprey_facility.validate.check_detectors`), which stop
with ``detector-invalid``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

from osprey_facility import DEFAULT_ROLE, TEXTURE, source_tree, wiring_addresses
from osprey_facility.errors import FacilityBuildError
from osprey_facility.provenance import add_defaults
from osprey_facility.validate import (
    Validated,
    check_commands,
    check_detectors,
    limit_records,
    need,
    record_range,
    stating_files,
)

__all__ = ["element_stop", "fill_wiring_slots"]

_MODELS_FILE = source_tree.path("models")

#: The keys of an engine's description every described wiring record carries.
_DESCRIPTION_KEYS = ("engine_role", "plane", "refresh")
#: The key of an engine's description listing its marks; written only when it lists one.
_MARKS_KEY = "marks"


def fill_wiring_slots(validated: Validated) -> list[FacilityBuildError]:
    """Fill the computed slots of each model's wiring records.

    The slots are written in place on ``validated.document``:

    * ``default``: the engine's start value for the address, from the deck
      at ``facility_dir / model.deck``; for a deckless model, only when its
      engine sets ``deckless_start_values``, which is then asked with no deck
      and gives a value for each setpoint it starts;
    * ``direction``: ``write`` for a setpoint channel, else ``read``;
    * ``unit``: the channel's unit, when the channel states one;
    * ``value_range``: ``[min_value, max_value]`` of the channel's limits
      record, when that record states both bounds;
    * ``engine_role``, ``plane``, ``refresh`` and ``marks``: what the model's engine
      ``describe()`` says the record is; ``plane`` is null for a record that
      steers or reads no plane, and ``marks`` is absent for a record the
      engine marks with none;
    * ``simulation.responds.value`` on a responding status whose seed leaves it
      out: the one label of the status that is not its ``idle``.

    ``default`` waits for a deck or a deckless engine; the description waits for an engine, which every model but a ``texture`` one names. Each filled slot
    is recorded in the record's ``provenance.defaults``. The engine is reached
    through the ``osprey_connectors.simulation.engines`` entry-point group, read once per
    build. A record the engine has no start value for, or cannot describe, is
    left without what it lacks and stops; the model's other records are still
    filled. A description that contradicts the facility file stops the model.

    Args:
        validated: What stages S1 to S5 produced.

    Returns:
        Every stop, sorted by record id; empty when every slot was filled.

    Raises:
        RuntimeError: The stage ran before S2 produced the document.
    """
    from osprey_connectors.simulation.engines import ENGINE_GROUP

    document: dict[str, Any] = need(validated.document)
    channels: dict[str, dict[str, Any]] = {c["id"]: c for c in document.get("channels", [])}
    limits = limit_records(document)
    from osprey_facility.pairing import simulated_pairs

    setpoint_of = simulated_pairs(channels)
    pairs = frozenset(setpoint_of)
    engines = metadata.entry_points(group=ENGINE_GROUP)
    errors: list[FacilityBuildError] = []
    for model in document.get("models", []):
        if model.get("engine") == TEXTURE:
            for record in model.get("wiring", []):
                if record["address"] in channels:
                    address = record["address"]
                    _fill_record(record, channels[address], limits.get(address))
            continue
        errors.extend(
            _fill_model(
                model, validated.facility_dir, engines, channels, limits, setpoint_of, pairs
            )
        )
    marking = _mark_commands(document)
    _fill_responds(document)
    errors.extend(marking or check_commands(document) + check_detectors(document))
    return sorted(errors, key=lambda error: error.record_id)


def _fill_responds(document: dict[str, Any]) -> None:
    """Write the value a responding status plays where its seed leaves it out.

    The value is the one label of the status that is not its ``idle``, and
    ``simulation.responds.value`` is recorded in the channel's
    ``provenance.defaults``. A status without exactly one such label is left
    as it is.
    """
    from osprey_facility.pairing import labels_of

    for channel in document.get("channels", []):
        simulation = channel.get("simulation")
        responds = simulation.get("responds") if isinstance(simulation, dict) else None
        if not isinstance(responds, dict) or "value" in responds:
            continue
        others = [label for label in labels_of(channel) or () if label != channel.get("idle")]
        if len(others) != 1:
            continue
        responds["value"] = others[0]
        channel["provenance"] = add_defaults(
            channel.get("provenance", {}), ("simulation.responds.value",)
        )


def _mark_commands(document: dict[str, Any]) -> list[FacilityBuildError]:
    """Mark every command channel ``command: true``; stop where the vocabulary and an engine differ."""
    from osprey_facility.pairing import is_command_signal
    from osprey_facility.schema import core

    command = core.WiringMarkEnum.command.value
    marked: set[str] = set()
    unmarked: dict[str, Mapping[str, Any]] = {}
    for model in document.get("models", []):
        for record in model.get("wiring", []):
            if "engine_role" not in record:
                continue
            if command in (record.get(_MARKS_KEY) or []):
                marked.update(wiring_addresses(record))
            else:
                for address in wiring_addresses(record):
                    unmarked.setdefault(address, model)
    errors: list[FacilityBuildError] = []
    for channel in document.get("channels", []):
        address = str(channel["id"])
        by_signal = _role(channel) == "setpoint" and is_command_signal(channel.get("signal"))
        if by_signal and address in unmarked and address not in marked:
            model = unmarked[address]
            errors.append(
                FacilityBuildError(
                    "engine-invalid",
                    str(model["name"]),
                    stating_files(model, None, fallback=_MODELS_FILE),
                    f"make the engine's describe() mark {address} {command}, or give "
                    f"{address} a signal that is no {command} word",
                    record_kind="model",
                    detail=(
                        f"{address}'s signal {channel['signal']} makes it a {command}; the "
                        f"engine describes it without the {command} mark"
                    ),
                )
            )
        elif by_signal or address in marked:
            channel["command"] = True
            channel["provenance"] = add_defaults(channel.get("provenance", {}), ("command",))
    return errors


def _fill_model(
    model: dict[str, Any],
    facility_dir: Path,
    engines: metadata.EntryPoints,
    channels: Mapping[str, Mapping[str, Any]],
    limits: Mapping[str, Mapping[str, Any]],
    setpoint_of: Mapping[str, str],
    pairs: frozenset[str],
) -> list[FacilityBuildError]:
    from osprey_connectors.simulation.engines import ENGINE_GROUP

    name = model["engine"]
    if name not in engines.names:
        return [
            FacilityBuildError(
                "engine-missing",
                model["name"],
                stating_files(model, None, fallback=_MODELS_FILE),
                "install the engine's package, or name an engine the environment registers",
                record_kind="model",
                detail=f"engine {name} is not registered under {ENGINE_GROUP}",
            )
        ]
    engine = engines[name].load()
    describe = getattr(engine, "describe", None)
    if describe is None:
        return [
            FacilityBuildError(
                "engine-invalid",
                model["name"],
                stating_files(model, None, fallback=_MODELS_FILE),
                "add describe() to the engine plug-in",
                record_kind="model",
                detail=f"engine {name} states no describe(), so its wiring records carry no engine_role",
            )
        ]
    records = [r for r in model.get("wiring", []) if r["address"] in channels]
    wired = _reading_a_setpoint_of_the_whole_model(records, channels)
    deckless = "deck" not in model
    if deckless and getattr(engine, "deckless_start_values", False) is not True:
        errors: list[FacilityBuildError] = []
        for record in records:
            _fill_record(record, channels[record["address"]], limits.get(record["address"]))
            errors.extend(_describe_record(describe, model, record, pairs, wired))
        return errors
    readbacks = {
        r["address"]: setpoint_of.get(r["address"])
        for r in records
        if _role(channels[r["address"]]) != "setpoint"
    }
    try:
        values = engine.start_values(
            None if deckless else facility_dir / model["deck"],
            model.get("wiring", []),
            model.get("settings"),
            readbacks=readbacks,
            value_types={
                r["address"]: str(channels[r["address"]].get("value_type", "float"))
                for r in records
            },
            shapes={
                r["address"]: list(channels[r["address"]]["shape"])
                for r in records
                if "shape" in channels[r["address"]]
            },
        )
    except FacilityBuildError as stop:
        record = next((r for r in model.get("wiring", []) if r["id"] == stop.record_id), None)
        if record is None:
            return [stop]
        translated = element_stop(stop, record, model["name"])
        if translated is not None:
            return [translated]
        return [
            FacilityBuildError(
                stop.kind,
                stop.record_id,
                stating_files(record, None, fallback=_MODELS_FILE),
                stop.remedy,
                record_kind=stop.record_kind,
                detail=stop.detail,
            )
        ]
    errors = []
    for record in records:
        address = record["address"]
        if deckless:
            # A deckless engine starts its setpoints only; a reading has no start value.
            _fill_record(record, channels[address], limits.get(address), values.get(address))
            errors.extend(_describe_record(describe, model, record, pairs, wired))
            continue
        if address not in values:
            errors.append(
                FacilityBuildError(
                    "engine-invalid",
                    record["id"],
                    stating_files(record, None, fallback=_MODELS_FILE),
                    "name an element or slices for the record, or leave the channel unwired",
                    record_kind="wiring",
                    detail=f"{address}: no element to read a start value from",
                )
            )
            continue
        _fill_record(record, channels[address], limits.get(address), values[address])
        errors.extend(_describe_record(describe, model, record, pairs, wired))
    return errors


def _reading_a_setpoint_of_the_whole_model(
    records: Iterable[Mapping[str, Any]], channels: Mapping[str, Mapping[str, Any]]
) -> frozenset[str]:
    """The records naming no element that share their engine block with such a setpoint.

    An engine may describe one as a readback of that setpoint of the whole
    model (its energy, say) whether or not the channels pair the two; any
    other record naming no element is an output.
    """
    whole = [r for r in records if r.get("element") is None and not r.get("slices")]
    driven = [
        r["engine"] for r in whole if "engine" in r and _role(channels[r["address"]]) == "setpoint"
    ]
    return frozenset(r["address"] for r in whole if r.get("engine") in driven)


def _describe_record(
    describe: Callable[[Any], Mapping[str, Any]],
    model: Mapping[str, Any],
    record: dict[str, Any],
    pairs: frozenset[str],
    wired: frozenset[str] = frozenset(),
) -> list[FacilityBuildError]:
    """Write what the engine says a record is; the stop when it cannot say or says wrong."""
    try:
        description = describe(record)
    except ValueError as error:
        return [
            FacilityBuildError(
                "engine-invalid",
                str(record["id"]),
                stating_files(record, None, fallback=_MODELS_FILE),
                "name an element, slices or an engine block the engine describes",
                record_kind="wiring",
                detail=str(error),
            )
        ]
    try:
        _check_description(model, record, description, pairs, wired)
    except FacilityBuildError as stop:
        return [stop]
    slots = {key: description[key] for key in _DESCRIPTION_KEYS}
    marks = _marks(description)
    if marks:
        slots[_MARKS_KEY] = sorted(marks)
    _write_slots(record, slots)
    return []


def _marks(description: Mapping[str, Any]) -> list[Any]:
    """The marks a description lists, whatever shape the engine gave them in."""
    marks = description.get(_MARKS_KEY) or []
    return list(marks) if isinstance(marks, list | tuple | set | frozenset) else [marks]


def _check_description(
    model: Mapping[str, Any],
    record: Mapping[str, Any],
    description: Mapping[str, Any],
    pairs: frozenset[str],
    wired: frozenset[str] = frozenset(),
) -> None:
    """Stop when an engine's description contradicts the schema or the facility file.

    Every word a description says is one the facility schema states for its slot,
    and only a ``write`` record carries the ``command`` mark.
    """
    from osprey_facility.schema import core

    address = str(record["address"])
    words: dict[str, frozenset[Any]] = {
        "engine_role": frozenset(member.value for member in core.EngineRoleEnum),
        "plane": frozenset(member.value for member in core.PlaneEnum) | {None},
        "refresh": frozenset(member.value for member in core.RefreshEnum),
        _MARKS_KEY: frozenset(member.value for member in core.WiringMarkEnum),
    }
    said = [(key, description.get(key)) for key in _DESCRIPTION_KEYS]
    said += [(_MARKS_KEY, mark) for mark in _marks(description)]
    for key, word in said:
        if not isinstance(word, str | None) or word not in words[key]:
            stated = ", ".join(sorted(str(w) for w in words[key] if w is not None))
            raise FacilityBuildError(
                "engine-invalid",
                str(model["name"]),
                stating_files(model, None, fallback=_MODELS_FILE),
                f"make the engine's describe() give {address} a {key} of {stated}",
                record_kind="model",
                detail=(
                    f"the engine describes {address} with {key} {word!r}, "
                    "which the facility schema does not state"
                ),
            )
    command = core.WiringMarkEnum.command.value
    if command in _marks(description) and record.get("direction") != "write":
        raise FacilityBuildError(
            "engine-invalid",
            str(model["name"]),
            stating_files(model, None, fallback=_MODELS_FILE),
            f"make the engine's describe() mark write records alone {command}",
            record_kind="model",
            detail=f"the engine marks {address} {command}; its direction is read",
        )
    if record.get("direction") == "write":
        expected, why = "setpoint", "its direction is write"
    elif address in pairs:
        expected, why = "readback", "a setpoint pairs with it"
    elif address in wired and description.get("engine_role") == "readback":
        # No setpoint pairs with it, and it is wired where a setpoint of the
        # whole model is: the engine may say it reads that setpoint back.
        return
    elif record.get("element") is None and not record.get("slices"):
        expected, why = "output", "it names no element"
    else:
        return
    if description.get("engine_role") != expected:
        raise FacilityBuildError(
            "engine-invalid",
            str(model["name"]),
            stating_files(model, None, fallback=_MODELS_FILE),
            f"make the engine's describe() call {address} a {expected}",
            record_kind="model",
            detail=(
                f"the engine describes {address} as a {description.get('engine_role')}; "
                f"it is a {expected}: {why}"
            ),
        )


def element_stop(
    stop: FacilityBuildError, record: Mapping[str, Any], model: str
) -> FacilityBuildError | None:
    """The build's line for an engine stop on a wired element, if it is one.

    Args:
        stop: What the engine raised while reading the record's deck.
        record: The wiring record that names the element.
        model: The model whose deck was read.

    Returns:
        ``wiring-conflict`` for an element the deck repeats, ``engine-invalid``
        for one it lacks, each naming the wiring record and the model; ``None``
        when the stop carries no element count.
    """
    count = getattr(stop, "count", None)
    if getattr(stop, "element", None) is None or not isinstance(count, int):
        return None
    return FacilityBuildError(
        "wiring-conflict" if count > 1 else "engine-invalid",
        str(record["id"]),
        stating_files(record, None, fallback=_MODELS_FILE),
        stop.remedy,
        record_kind="wiring",
        detail=f"{stop.detail} of model {model}",
    )


def _fill_record(
    record: dict[str, Any],
    channel: Mapping[str, Any],
    limit: Mapping[str, Any] | None,
    default: float | list[float] | None = None,
) -> None:
    """Write a record's computed slots; ``default`` only when the engine gave one."""
    slots: dict[str, Any] = {"direction": "write" if _role(channel) == "setpoint" else "read"}
    if default is not None:
        slots["default"] = default
    if "unit" in channel:
        slots["unit"] = channel["unit"]
    if limit is not None and (span := record_range(limit)) is not None:
        slots["value_range"] = list(span)
    _write_slots(record, slots)


def _write_slots(record: dict[str, Any], slots: Mapping[str, Any]) -> None:
    """Write computed slots onto a record and record them as filled."""
    present = sorted(set(slots) & set(record))
    if present:
        raise RuntimeError(f"wiring {record['id']} already carries computed slots {present}")
    record.update(slots)
    record["provenance"] = add_defaults(record.get("provenance", {}), slots)


def _role(channel: Mapping[str, Any]) -> str:
    return str(channel.get("role", DEFAULT_ROLE))
