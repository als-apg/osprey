"""Stage S6: positions, spans, places, ordinals and the checks that need a deck.

The stage runs after S5 and after the wiring slots are filled, and writes the
computed device slots in place on the document:

* ``model``, ``s``, ``length``: for a wired device, from the elements its
  wiring names, located in its model's deck by the engine's ``locate``. A
  periodic model takes the shortest cyclic arc over the elements (s = the
  arc's first entrance, length = (exit of its last - s) mod the deck's
  length); a ``single_pass`` model takes the lowest entrance and the highest
  exit. A source may state them for an unwired device; a wired device's
  stated slot must agree with the computed one (``place-conflict``), and an
  agreeing stated value stands as stated. On a periodic deck of length L a
  stated s is read modulo L (L + d is the same point as d), and the device is
  placed, compared and numbered at that point, and the build warns once per
  such device (``place-wrapped``), naming the stated s, L and the point; on a
  single-pass deck a stated s outside [0, L] stops (``place-conflict``).
* ``place``: when no source states one, the deepest span of the device's model
  that contains its s, computed or stated; ``provenance.place_from`` says
  where the place came from. A place a fix sets or an authored record states
  stands (``fix``, ``authored``), deepened to a span inside it. A place an
  importing layer alone states (``imported``) yields to a span that is that
  place or inside it, and stands under a span that holds it or where none
  holds the device.
  A device still without a place after that takes it from its ``located_in``
  claims (``relation``): a ``contested`` claim removes only itself, and the
  accepted claims that are not coarse among the accepted ones must agree on
  one place (of a place and a place inside it, the finer); a claim's unit is
  not copied. A key with no accepted claim projects nothing: the
  ``relation-contested`` warning of the relations stage is the report.
* ``ordinalInPlace``, ``ordinalInModel``: per (class, place) and per
  (class, model), in s order with ties by id, a periodic model's s read
  modulo its length; a device with an ``s`` and no ``model`` is numbered in
  its place only.
* ``groups``: the groups naming the device as a member.

It also stops on what only a deck can show: a span whose markers do not
resolve or that overlaps another at its level (``span-invalid``), an imported
place that contradicts its span, a stated position that contradicts the deck
or lies outside a single-pass deck (``place-conflict``), a device or address
wired by two models or a wired element repeated in its deck
(``wiring-conflict``), a declared ``texture`` model or a channel on a status or
IOC health address (``model-conflict``), a model input that cannot be delivered
(see ``check_model_inputs``), a nominal or a wired start value outside its limits band
(``behaviour-invalid``), an unseeded setpoint whose limits band excludes 0
(``behaviour-missing``), and a scenario error that resolves to no target on the
error roster of its model (:mod:`osprey_facility.scenario_errors`); a wired
element missing from its deck is ``engine-invalid`` naming the wiring record.
``texture`` is then listed last among the models.

A span is half open, ``[from_marker, to_marker)``; with no ``to_marker`` it
runs to the end of the deck, and on a periodic model it may wrap past the end.
A span places only devices whose s came from the span's model.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from osprey_facility import TEXTURE, source_tree, wiring_addresses
from osprey_facility.errors import FacilityBuildError, FacilityBuildWarning, exact_number
from osprey_facility.pairing import simulated_pairs
from osprey_facility.provenance import add_defaults, set_place_from
from osprey_facility.records import FacilityRecords
from osprey_facility.relations import (
    ACCEPTED,
    claim_keys,
    coarse_reasons,
    end_identity,
)
from osprey_facility.scenario_errors import check_scenario_errors
from osprey_facility.scenarios import (
    check_scenario_attachments,
    check_scenario_events,
)
from osprey_facility.simulated_models import CONFIG_SOURCE, SIMULATION_MODELS_KEY
from osprey_facility.sources import AUTHORED
from osprey_facility.validate import (
    Validated,
    _cycle_from,
    limit_records,
    need,
    paired_nominal_error,
    record_range,
    relation_types,
    stating_files,
)
from osprey_facility.wiring import element_stop
from osprey_facility.wiring_records import (
    INPUTS,
    channel_entries,
    entry_addresses,
    record_channels,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.records import BehaviourRecord

__all__ = [
    "TEXTURE",
    "check_compute",
    "check_model_inputs",
    "check_simulated_inputs",
    "compute_ordinals",
    "resolve_groups",
]

_MODELS_FILE = source_tree.path("models")
_LIMITS_FILE = source_tree.path("limits")
_PERIODIC = "periodic"


@dataclass(frozen=True)
class _Deck:
    """One deck-bearing model, prepared by its engine."""

    name: str
    path: Path
    engine: Any
    periodic: bool
    length_m: float


@dataclass(frozen=True)
class _Span:
    place: str
    model: str
    start: float
    end: float
    wraps: bool

    @property
    def depth(self) -> int:
        return self.place.count("/") + 1

    def pieces(self, length_m: float) -> list[tuple[float, float]]:
        """The span as half-open intervals inside [0, length_m)."""
        if self.wraps:
            return [(self.start, length_m), (0.0, self.end)]
        return [(self.start, self.end)]

    def contains(self, s: float) -> bool:
        if self.wraps:
            return s >= self.start or s < self.end
        return self.start <= s < self.end


@dataclass
class _Position:
    model: str
    s: float
    length: float


@dataclass
class _Run:
    """The document being computed and the stops and warnings found so far."""

    document: dict[str, Any]
    facility_dir: Path
    fixes: list[Mapping[str, Any]]
    errors: list[FacilityBuildError] = field(default_factory=list)
    warnings: list[FacilityBuildWarning] = field(default_factory=list)

    def stop(
        self,
        kind: str,
        record_kind: str,
        record_id: str,
        files: Sequence[str],
        detail: str,
        remedy: str,
    ) -> None:
        self.errors.append(
            FacilityBuildError(
                kind, record_id, files, remedy, record_kind=record_kind, detail=detail
            )
        )

    def wrapped(self, device: Mapping[str, Any], deck: _Deck, stated: float) -> None:
        """Warn that a periodic deck places a device's stated s modulo its length."""
        point = stated % deck.length_m
        self.warnings.append(
            FacilityBuildWarning(
                "place-wrapped",
                "device",
                device["id"],
                f"layer {_stating_layers(device, 's')} states s {stated:.9g} in periodic model "
                f"{deck.name}, outside its deck of length {deck.length_m:.9g}; the device is "
                f"placed at s {point:.9g}",
                f"state an s within [0, {deck.length_m:.9g}], or drop it",
            )
        )


def check_compute(validated: Validated) -> list[FacilityBuildError]:
    """Compute positions, places, ordinals and groups, and run the deck checks (S6).

    Every computed slot is written in place on ``validated.document``; the
    stage runs after the wiring slots are filled, so each wired record
    carries its ``default``. A stated s a periodic deck wraps is appended to
    ``validated.warnings`` (``place-wrapped``), one per device.

    Args:
        validated: What the earlier stages produced.

    Returns:
        Every stop of the stage; empty when the document is complete.

    Raises:
        RuntimeError: The stage ran before S2 produced the document.
    """
    document: dict[str, Any] = need(validated.document)
    raw_fixes = validated.sources.fixes if validated.sources is not None else None
    entries = raw_fixes.get("fixes") if isinstance(raw_fixes, dict) else None
    run = _Run(
        document,
        validated.facility_dir,
        [e for e in entries or [] if isinstance(e, dict)],
    )
    try:
        return _compute(run, validated)
    finally:
        validated.warnings.extend(run.warnings)


def _compute(run: _Run, validated: Validated) -> list[FacilityBuildError]:
    document = run.document
    _model_conflicts(run)
    twice = _addresses_wired_twice(run)
    run.errors.extend(check_model_inputs(run.document))
    decks = _prepare_decks(run)
    _deck_slots_stated(run, decks)
    computed = _positions(run, decks, twice)
    positions = {**_stated_positions(run, decks, computed), **computed}
    spans = _spans(run, decks)
    if run.errors:
        return run.errors
    _agree(run, computed, decks)
    _places(run, positions, spans)
    _project_places(document)
    _nominal_band(run)
    run.errors.extend(check_scenario_errors(document))
    run.errors.extend(check_scenario_attachments(document, validated.facility_dir))
    run.errors.extend(check_scenario_events(document))
    for check in validated.extra_checks:
        run.errors.extend(check(validated))
    if run.errors:
        return run.errors
    _write_positions(document, computed)
    _write_model_paths(document, decks)
    _write_ordinals(document, {d.name: d.length_m for d in decks.values() if d.periodic})
    _write_groups(document)
    _list_texture(document)
    return []


# --- models --------------------------------------------------------------------------


def _model_conflicts(run: _Run) -> None:
    models = run.document.get("models", [])
    for model in models:
        if str(model["name"]).casefold() == TEXTURE:
            run.stop(
                "model-conflict",
                "model",
                model["name"],
                stating_files(model, None, _MODELS_FILE),
                f"a source declares model {model['name']}, which the build provides",
                f"remove model {model['name']}; every channel no model wires is {TEXTURE}'s",
            )
    from osprey_facility.simulated import server_health_addresses, status_address

    code = run.document["identity"]["code"]
    physics = [model["name"] for model in models if str(model["name"]).casefold() != TEXTURE]
    served = {status_address(code, name): (name, "status") for name in physics}
    for name in (*physics, TEXTURE):
        for address in server_health_addresses(code, name):
            served[address] = (name, "IOC health")
    for channel in run.document.get("channels", []):
        owner = served.get(channel["id"])
        if owner is not None:
            name, kind = owner
            run.stop(
                "model-conflict",
                "channel",
                channel["id"],
                stating_files(channel, None, _MODELS_FILE),
                f"the address is model {name}'s {kind} channel",
                f"rename the channel; the simulator serves the {kind} address itself",
            )


def _addresses_wired_twice(run: _Run) -> set[str]:
    """Stop on each address wired more than once; return those addresses.

    An address is wired once: under ``reads``, or under an ``also``, of one
    record. Only an input may be named by several records, all of one model,
    each naming it once as an ``address`` or a ``weight`` under ``inputs``.
    """
    wired: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for model in run.document.get("models", []):
        for record in model.get("wiring", []):
            for side, _position, entry in channel_entries(record):
                names = entry_addresses(entry)
                wired[names[0] if names else ""].append((record, side))
                for name in names[1:]:
                    wired[name].append((record, "also"))
                weight = entry.get("weight")
                if side == INPUTS and isinstance(weight, str):
                    wired[weight].append((record, INPUTS))
    wired.pop("", None)
    twice: set[str] = set()
    for address, named in sorted(wired.items()):
        if len(named) < 2:
            continue
        records = [record for record, _slot in named]
        ids = [str(record["id"]) for record in records]
        models = sorted({wid.partition("/")[0] for wid in ids})
        feeds = all(slot == INPUTS for _record, slot in named) and len(set(ids)) == len(ids)
        if len(models) == 1 and feeds:
            continue
        twice.add(address)
        files = sorted({f for record in records for f in stating_files(record, None, _MODELS_FILE)})
        if len(models) > 1:
            run.stop(
                "wiring-conflict",
                "channel",
                address,
                files,
                f"models {', '.join(models)} each wire the address",
                "wire the address in one model",
            )
            continue
        distinct = sorted(set(ids))
        run.stop(
            "wiring-conflict",
            "channel",
            address,
            files,
            f"wiring records {', '.join(distinct)} each name the address"
            if len(distinct) > 1
            else f"wiring record {distinct[0]} names the address more than once",
            "name the address once, under `reads` or an `also` of one record; only an "
            "input feeds several records",
        )
    return twice


def _inputs(model: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [record for record in model.get("inputs") or [] if isinstance(record, Mapping)]


def _models_and_owners(
    document: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], dict[str, set[str]]]:
    """The document's models, and each wired address's wiring models."""
    models = [m for m in document.get("models") or [] if isinstance(m, Mapping)]
    owners: dict[str, set[str]] = defaultdict(set)
    for model in models:
        for record in model.get("wiring") or []:
            if isinstance(record, Mapping):
                for address in record_channels(record):
                    owners[address].add(str(model["name"]))
    return models, owners


def _input_stop(
    kind: str, model: Mapping[str, Any], detail: str, remedy: str
) -> FacilityBuildError:
    return FacilityBuildError(
        kind,
        str(model["name"]),
        stating_files(model, None, _MODELS_FILE),
        remedy,
        record_kind="model",
        detail=detail,
    )


def check_model_inputs(document: Mapping[str, Any]) -> list[FacilityBuildError]:
    """Check every model's ``inputs``: channels it reads and does not wire.

    An input is a record another model wires, or a channel no model wires. It
    is never wiring, so it takes no part in the wiring-conflict check. Each
    stop is on the consuming model and names the input's address: an address
    that is neither (``reference-missing``); an address the model
    wires itself, or one it lists twice (``value-invalid``); inputs whose
    producers lead back to the consumer (``value-invalid``, once per cycle);
    an engine without ``take_inputs``, or one whose ``describe_input`` raises
    ``ValueError`` on the input (``engine-invalid``, carrying its text). The
    engine is asked only about inputs no other check stopped. Whether the
    producer is served is a render's question (``check_simulated_inputs``).

    Args:
        document: The combined document.

    Returns:
        Every stop, in model and declared order.
    """
    models, owners = _models_and_owners(document)
    channels = {
        str(channel.get("id"))
        for channel in document.get("channels") or []
        if isinstance(channel, Mapping)
    }
    errors: list[FacilityBuildError] = []
    graph: dict[str, list[str]] = {}
    via: dict[tuple[str, str], str] = {}
    for model in models:
        name = str(model["name"])
        declared = _inputs(model)
        if not declared:
            continue
        seen: set[str] = set()
        accepted: list[Mapping[str, Any]] = []
        for record in declared:
            address = str(record.get("address"))
            producers = owners.get(address, set())
            if address in seen:
                errors.append(
                    _input_stop(
                        "value-invalid",
                        model,
                        f"input `{address}` is listed twice",
                        "list each input address once",
                    )
                )
                continue
            seen.add(address)
            if not producers and address not in channels:
                errors.append(
                    _input_stop(
                        "reference-missing",
                        model,
                        f"input `{address}` is no channel of the facility",
                        "name a channel of the facility that this model does not wire",
                    )
                )
                continue
            if name in producers:
                errors.append(
                    _input_stop(
                        "value-invalid",
                        model,
                        f"input `{address}` is the model's own record",
                        "drop the input; a model reads its own records directly",
                    )
                )
                continue
            for producer in sorted(producers):
                graph.setdefault(name, []).append(producer)
                via.setdefault((name, producer), address)
            accepted.append(record)
        errors.extend(_engine_input_stops(model, accepted))
    errors.extend(_input_cycles(models, graph, via))
    return errors


def _engine_input_stops(
    model: Mapping[str, Any], accepted: Sequence[Mapping[str, Any]]
) -> list[FacilityBuildError]:
    from osprey_connectors.simulation.engine_runtime import lookup_engine

    engine = lookup_engine(model["engine"]) if accepted else None
    if engine is None:
        return []
    if not callable(getattr(engine, "take_inputs", None)):
        addresses = ", ".join(f"`{record.get('address')}`" for record in accepted)
        return [
            _input_stop(
                "engine-invalid",
                model,
                f"input {addresses}: engine {model['engine']} has no take_inputs",
                "drop the inputs, or use an engine that takes inputs",
            )
        ]
    describe = getattr(engine, "describe_input", None)
    if not callable(describe):
        return []
    errors = []
    for record in accepted:
        try:
            describe(copy.deepcopy(dict(record)))
        except ValueError as refusal:
            errors.append(
                _input_stop(
                    "engine-invalid",
                    model,
                    f"input `{record.get('address')}`: {refusal}",
                    f"correct the input's engine block in words engine {model['engine']} accepts",
                )
            )
    return errors


def _input_cycles(
    models: Sequence[Mapping[str, Any]],
    graph: Mapping[str, list[str]],
    via: Mapping[tuple[str, str], str],
) -> list[FacilityBuildError]:
    by_name = {str(model["name"]): model for model in models}
    errors = []
    reported: set[frozenset[str]] = set()
    for start in sorted(graph):
        cycle = _cycle_from(graph, start)
        if cycle is None or frozenset(cycle) in reported or min(cycle) != start:
            continue
        reported.add(frozenset(cycle))
        steps = [*cycle, start]
        reads = "; ".join(
            f"{consumer} reads `{via[(consumer, producer)]}` of {producer}"
            for consumer, producer in zip(steps, steps[1:], strict=False)
        )
        errors.append(
            _input_stop(
                "value-invalid",
                by_name[start],
                f"inputs form a cycle: {reads}",
                "drop one input of the cycle",
            )
        )
    return errors


def check_simulated_inputs(
    document: Mapping[str, Any], served: Sequence[str]
) -> list[FacilityBuildError]:
    """Check that every simulated model's inputs come from simulated models.

    A render serves the models its ``simulation.models`` names; a served
    consumer whose input's producer is not served would read nothing.

    Args:
        document: The facility file.
        served: The models the render serves.

    Returns:
        One ``profile-invalid`` stop per such input, in model and declared order.
    """
    models, owners = _models_and_owners(document)
    errors: list[FacilityBuildError] = []
    for model in models:
        if model["name"] not in served:
            continue
        for record in _inputs(model):
            address = str(record.get("address"))
            unserved = sorted(owners.get(address, set()) - set(served))
            errors.extend(
                FacilityBuildError(
                    "profile-invalid",
                    str(model["name"]),
                    [CONFIG_SOURCE, *stating_files(model, None, _MODELS_FILE)],
                    f"serve model {producer} in `{SIMULATION_MODELS_KEY}`, or drop the input",
                    record_kind="model",
                    detail=f"input `{address}` is model {producer}'s, which is not simulated",
                )
                for producer in unserved
            )
    return errors


def _prepare_decks(run: _Run) -> dict[str, _Deck]:
    from osprey_connectors.simulation.engine_runtime import lookup_engine
    from osprey_connectors.simulation.engines import PrepareContractError, prepared_facts

    decks: dict[str, _Deck] = {}
    for model in run.document.get("models", []):
        if "deck" not in model:
            continue
        name = model["engine"]
        engine = lookup_engine(name)
        if engine is None:
            # The wiring stage stops a model whose engine nothing registers.
            continue
        path = run.facility_dir / model["deck"]
        try:
            prepared = engine.prepare(path, model.get("settings"), model=model["name"])
            facts = prepared_facts(prepared, engine=name, model=model["name"])
        except FacilityBuildError as stop:
            run.errors.append(stop)
            continue
        except PrepareContractError as broken:
            run.stop(
                "engine-invalid",
                "model",
                model["name"],
                stating_files(model, None, _MODELS_FILE),
                str(broken),
                f"make `{name}.prepare` return solve and length_m",
            )
            continue
        decks[model["name"]] = _Deck(
            model["name"], path, engine, facts.solve == _PERIODIC, facts.length_m
        )
    return decks


#: The model slots the build computes from a deck.
_DECK_SLOTS = ("length", "periodic")


def _deck_slots_stated(run: _Run, decks: Mapping[str, _Deck]) -> None:
    """Stop on a deck-bearing model that states a slot its deck gives."""
    for model in run.document.get("models", []):
        stated = [slot for slot in _DECK_SLOTS if slot in model]
        if model["name"] in decks and stated:
            run.stop(
                "model-conflict",
                "model",
                model["name"],
                stating_files(model, None, _MODELS_FILE),
                f"model {model['name']} states {', '.join(f'`{s}`' for s in stated)}, "
                "which the build computes from its deck",
                f"drop {', '.join(f'`{s}`' for s in stated)} from model {model['name']}",
            )


def _write_model_paths(document: dict[str, Any], decks: Mapping[str, _Deck]) -> None:
    """Write each deck-bearing model's path length and whether the path closes."""
    for model in document.get("models", []):
        deck = decks.get(model["name"])
        if deck is not None:
            model["length"] = deck.length_m
            model["periodic"] = deck.periodic
            model["provenance"] = add_defaults(model.get("provenance", {}), _DECK_SLOTS)


# --- positions -----------------------------------------------------------------------


def _positions(run: _Run, decks: Mapping[str, _Deck], twice: set[str]) -> dict[str, _Position]:
    """Each wired device's model, s and length.

    A record naming an address that is wired twice places no device: the
    address has already stopped the build with its own line.
    """
    located: dict[tuple[str, str], tuple[float, float] | None] = {}
    elements: dict[str, dict[str, dict[str, tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for model in run.document.get("models", []):
        deck = decks.get(model["name"])
        if deck is None:
            continue
        for record in model.get("wiring", []):
            if twice.intersection(wiring_addresses(record)):
                continue
            for element, device in _wired_elements(record):
                key = (deck.name, element)
                if key not in located:
                    located[key] = _locate(run, deck, record, element)
                where = located[key]
                if where is not None and device is not None:
                    elements[device][deck.name][element] = where
    positions: dict[str, _Position] = {}
    devices = {d["id"]: d for d in run.document.get("devices", [])}
    for device_id, by_model in sorted(elements.items()):
        if len(by_model) > 1:
            run.stop(
                "wiring-conflict",
                "device",
                device_id,
                stating_files(devices.get(device_id, {}), None, _MODELS_FILE),
                f"models {', '.join(sorted(by_model))} each wire an element of the device",
                "wire the device's elements in one model",
            )
            continue
        ((name, found),) = by_model.items()
        deck = decks[name]
        pieces = [found[element] for element in sorted(found, key=lambda e: (found[e], e))]
        s, length = _arc(pieces, deck.length_m) if deck.periodic else _stretch(pieces)
        positions[device_id] = _Position(name, s, length)
    return positions


def _wired_elements(record: Mapping[str, Any]) -> Iterator[tuple[str, str | None]]:
    """Each element a wiring record names, with the device it belongs to."""
    on = record.get("on")
    own = on.get("device") if isinstance(on, dict) else None
    if "element" in record:
        yield str(record["element"]), own
    for piece in record.get("slices") or []:
        yield str(piece["element"]), piece.get("device", own)


def _locate(
    run: _Run, deck: _Deck, record: Mapping[str, Any], element: str
) -> tuple[float, float] | None:
    try:
        entrance, length = deck.engine.locate(deck.path, element, model=deck.name)
    except FacilityBuildError as stop:
        run.errors.append(element_stop(stop, record, deck.name) or stop)
        return None
    return float(entrance), float(length)


def _stretch(elements: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """The lowest entrance and the distance to the highest exit."""
    s = min(entrance for entrance, _ in elements)
    return s, max(entrance + length for entrance, length in elements) - s


def _arc(elements: Sequence[tuple[float, float]], length_m: float) -> tuple[float, float]:
    """The shortest cyclic arc over elements sorted by entrance.

    The arc starts at the element after the largest gap between one element's
    exit and the next one's entrance, the gap from the last back to the first
    wrapping through the end of the deck.
    """
    count = len(elements)
    gaps = [elements[i + 1][0] - (elements[i][0] + elements[i][1]) for i in range(count - 1)]
    wrap = elements[0][0] + length_m - (elements[-1][0] + elements[-1][1])
    first = 0
    widest = wrap
    for i, gap in enumerate(gaps):
        if gap > widest:
            first, widest = i + 1, gap
    s = elements[first][0]
    if first == 0:
        return s, (elements[-1][0] + elements[-1][1]) - s
    last = elements[first - 1]
    return s, (last[0] + last[1] - s) % length_m


#: How far a stated position may lie from the computed one: a deck and an
#: export of the same lattice agree to float rounding.
_POSITION_TOLERANCE_M = 1e-6


def _outside(s: float, deck: _Deck) -> bool:
    """Whether s lies outside [0, L] of the deck, beyond the position tolerance."""
    return not -_POSITION_TOLERANCE_M <= s <= deck.length_m + _POSITION_TOLERANCE_M


def _stating_layers(device: Mapping[str, Any], slot: str) -> str:
    """The layers whose sources state ``slot`` of a device, joined."""
    return ", ".join(
        sorted(
            str(source["layer"])
            for source in device.get("provenance", {}).get("sources", [])
            if slot in source.get("fields", ())
        )
    )


def _stated_positions(
    run: _Run, decks: Mapping[str, _Deck], computed: Mapping[str, _Position]
) -> dict[str, _Position]:
    """Each unwired device that states ``s`` in a deck-bearing ``model``.

    A periodic deck's s is cyclic, so a stated s is placed modulo the deck's
    length, with a ``place-wrapped`` warning when it lay outside the deck; on a
    single-pass deck an s outside the deck stops.
    """
    positions: dict[str, _Position] = {}
    for device in run.document.get("devices", []):
        deck = decks.get(str(device.get("model")))
        if device["id"] in computed or "s" not in device or deck is None:
            continue
        s = float(device["s"])
        if deck.periodic:
            if _outside(s, deck):
                run.wrapped(device, deck, s)
            s %= deck.length_m
        elif _outside(s, deck):
            run.stop(
                "place-conflict",
                "device",
                device["id"],
                stating_files(device, "s", _MODELS_FILE),
                f"layer {_stating_layers(device, 's')} states s {s:g} in model {deck.name}, "
                f"outside its deck of length {deck.length_m:g}",
                "state an s inside the deck, or drop it",
            )
            continue
        positions[device["id"]] = _Position(deck.name, s, float(device.get("length", 0.0)))
    return positions


def _agree(run: _Run, computed: Mapping[str, _Position], decks: Mapping[str, _Deck]) -> None:
    """Stop on a wired device whose stated ``model``, ``s`` or ``length`` is not the deck's.

    An agreeing s a periodic deck wraps warns (``place-wrapped``).
    """
    for device in run.document.get("devices", []):
        position = computed.get(device["id"])
        if position is None:
            continue
        deck = decks[position.model]
        for slot in ("model", "s", "length"):
            if slot not in device:
                continue
            stated = device[slot]
            if slot == "model":
                if str(stated) == position.model:
                    continue
                said = f"model {stated}"
                found = f"wires the device in model {position.model}"
            else:
                value = float(getattr(position, slot))
                delta = abs(float(stated) - value)
                if slot == "s" and deck.periodic:
                    delta %= deck.length_m
                    delta = min(delta, deck.length_m - delta)
                if delta <= _POSITION_TOLERANCE_M:
                    if slot == "s" and deck.periodic and _outside(float(stated), deck):
                        run.wrapped(device, deck, float(stated))
                    continue
                said = f"{slot} {float(stated):g} in model {position.model}"
                found = f"puts the device at {slot} {value:g}"
            run.stop(
                "place-conflict",
                "device",
                device["id"],
                stating_files(device, slot, _MODELS_FILE),
                f"layer {_stating_layers(device, slot)} states {said}, but the deck {found}",
                f"drop `{slot}` from the layer, or add a fix `set` of the deck's value",
            )


# --- spans ---------------------------------------------------------------------------


def _spans(run: _Run, decks: Mapping[str, _Deck]) -> list[_Span]:
    spans: list[_Span] = []
    for place in run.document.get("places", []):
        span = place.get("span")
        if not isinstance(span, dict):
            continue
        files = stating_files(place, "span", _MODELS_FILE)
        name = str(span["model"])
        deck = decks.get(name)
        if deck is None:
            if not any(m["name"] == name and "deck" in m for m in run.document["models"]):
                run.stop(
                    "span-invalid",
                    "place",
                    place["id"],
                    files,
                    f"`span.model` {name} has no deck to place the span in",
                    "name a model with a deck, or place the devices by hand",
                )
            continue
        start = _marker(run, deck, place["id"], files, "from_marker", span["from_marker"])
        if "to_marker" in span:
            end = _marker(run, deck, place["id"], files, "to_marker", span["to_marker"])
        else:
            end = deck.length_m
        if start is None or end is None:
            continue
        wraps = end <= start
        if wraps and (not deck.periodic or end == start):
            run.stop(
                "span-invalid",
                "place",
                place["id"],
                files,
                f"`span.to_marker` {span.get('to_marker')} is not after `span.from_marker` "
                f"{span['from_marker']} in model {name}'s deck",
                "name a to_marker after the from_marker",
            )
            continue
        spans.append(_Span(place["id"], name, start, end, wraps))
    _overlaps(run, spans, decks)
    return spans


def _marker(
    run: _Run, deck: _Deck, place_id: str, files: list[str], slot: str, marker: Any
) -> float | None:
    try:
        entrance, _length = deck.engine.locate(deck.path, str(marker), model=deck.name)
    except FacilityBuildError as stop:
        run.stop(
            "span-invalid",
            "place",
            place_id,
            files,
            f"`span.{slot}`: {stop.detail} of model {deck.name}",
            "name a marker that appears once in the deck",
        )
        return None
    return float(entrance)


def _overlaps(run: _Run, spans: Sequence[_Span], decks: Mapping[str, _Deck]) -> None:
    ordered = sorted(spans, key=lambda span: span.place)
    reported: set[str] = set()
    for i, one in enumerate(ordered):
        for other in ordered[i + 1 :]:
            if one.model != other.model or one.depth != other.depth:
                continue
            length_m = decks[one.model].length_m
            if other.place in reported or not _intersect(
                one.pieces(length_m), other.pieces(length_m)
            ):
                continue
            reported.add(other.place)
            run.stop(
                "span-invalid",
                "place",
                other.place,
                stating_files(_place(run, other.place), "span", _MODELS_FILE),
                f"span overlaps place {one.place}'s span in model {one.model}",
                "make the spans of one level disjoint",
            )


def _intersect(ours: Iterable[tuple[float, float]], theirs: Iterable[tuple[float, float]]) -> bool:
    pieces = list(theirs)
    return any(a < d and c < b for a, b in ours for c, d in pieces if a < b and c < d)


def _place(run: _Run, place_id: str) -> Mapping[str, Any]:
    return next(p for p in run.document["places"] if p["id"] == place_id)


# --- places --------------------------------------------------------------------------


def _places(run: _Run, positions: Mapping[str, _Position], spans: Sequence[_Span]) -> None:
    fixed = {
        str(entry.get("id"))
        for entry in run.fixes
        if entry.get("kind") == "device"
        and (
            (entry.get("op") == "set" and "place" in (entry.get("fields") or {}))
            or (entry.get("op") == "add" and "place" in (entry.get("record") or {}))
        )
    }
    for device in run.document.get("devices", []):
        position = positions.get(device["id"])
        span = _deepest(spans, position) if position is not None else None
        stated = device.get("place")
        origin = _origin(device, fixed)
        if stated is None:
            if span is not None:
                device["place"] = span.place
                _place_from(device, "span")
            continue
        if span is not None and (span.place == stated or span.place.startswith(f"{stated}/")):
            device["place"] = span.place
            _place_from(device, origin if span.place == stated and origin in _DECIDED else "span")
            continue
        if (
            origin == "imported"
            and span is not None
            and position is not None
            and not stated.startswith(f"{span.place}/")
        ):
            run.stop(
                "place-conflict",
                "device",
                device["id"],
                stating_files(device, "place", _MODELS_FILE),
                f"layer {_stating_layers(device, 'place')} states place {stated}, but the span of place "
                f"{span.place} holds the device at s {position.s:g} in model {position.model}",
                f"drop `place` from the layer, or add a fix `set` of place {stated}",
            )
            continue
        if origin is not None:
            _place_from(device, origin)


def _deepest(spans: Iterable[_Span], position: _Position) -> _Span | None:
    holding = [s for s in spans if s.model == position.model and s.contains(position.s)]
    return max(holding, key=lambda span: (span.depth, span.place), default=None)


#: The place origins that stand against a span.
_DECIDED = ("fix", "authored")


def _origin(device: Mapping[str, Any], fixed: set[str]) -> str | None:
    """Where a stated place comes from: ``fix``, ``authored``, ``imported``, else ``None``.

    ``fix`` and ``authored`` are the decision itself and stand against a span;
    ``imported``, stated by an importing layer alone, yields to a span that is
    that place or inside it, stands under a span that holds it, and stops
    ``place-conflict`` against any other span.
    """
    if device["id"] in fixed:
        return "fix"
    stating = [
        source.get("layer")
        for source in device.get("provenance", {}).get("sources", [])
        if "place" in source.get("fields", ())
    ]
    if AUTHORED in stating:
        return "authored"
    return "imported" if stating else None


def _place_from(device: dict[str, Any], place_from: str) -> None:
    device["provenance"] = set_place_from(device.get("provenance", {}), place_from)


def _project_places(document: Mapping[str, Any]) -> None:
    """Give each unplaced device the place its ``located_in`` claims agree on.

    Per ``located_in`` key (one per subject device), for a device with no place
    yet: a ``contested`` or ``superseded`` claim removes only itself; the
    ``accepted`` claims that are not coarse among the accepted ones name the
    place (:func:`_agreed_place`), which becomes the device's place with
    ``place_from: relation``. Stated and inferred claims count alike; the
    claims' order does not matter, and no claim's unit is copied.
    """
    claims = [c for c in document.get("relations") or [] if c.get("type") == "located_in"]
    if not claims:
        return
    types = relation_types()
    by_key: dict[Any, list[Mapping[str, Any]]] = {}
    for claim in claims:
        for key in claim_keys(claim, types):
            by_key.setdefault(key, []).append(claim)
    devices = {device["id"]: device for device in document.get("devices", [])}
    for key, on_key in by_key.items():
        subject = dict(key[1:]).get("subject")
        if subject is None or subject[0] != "device":
            continue
        device = devices.get(subject[1])
        if device is None or device.get("place") is not None:
            continue
        accepted = [claim for claim in on_key if claim.get("standing") == ACCEPTED]
        named = {
            end_identity(claim.get("object") or {})
            for claim in accepted
            if not coarse_reasons(claim, accepted, types)
        }
        place = _agreed_place(named)
        if place is None:
            continue
        device["place"] = place
        _place_from(device, "relation")


def _agreed_place(named: set[tuple[str, str] | None]) -> str | None:
    """The one place every end of *named* agrees with: the finest of them when
    each other one holds it (``A`` and ``A/B`` agree on ``A/B``); ``None`` with
    none, with an end that is no place, or with two places neither holds."""
    if not named or any(end is None or end[0] != "place" for end in named):
        return None
    places = sorted((end[1] for end in named if end is not None), key=lambda p: p.count("/"))
    finest = places[-1]
    if all(finest == place or finest.startswith(f"{place}/") for place in places):
        return finest
    return None


# --- nominal band --------------------------------------------------------------------


def _nominal_band(run: _Run) -> None:
    from osprey_connectors.simulation import topoff
    from osprey_connectors.simulation.values import coerce, zero

    channels = {c["id"]: c for c in run.document.get("channels", [])}
    defaults: dict[str, tuple[Any, dict[str, Any]]] = {}
    wired: set[str] = set()
    for model in run.document.get("models", []):
        for record in model.get("wiring", []):
            wired.update(wiring_addresses(record))
            for _side, _position, entry in channel_entries(record):
                if "default" in entry:
                    defaults[entry["address"]] = (entry["default"], record)
    setpoint_of = simulated_pairs(channels)

    def seed(address: str) -> dict[str, Any]:
        channel = channels.get(address)
        value = channel.get("simulation") if channel is not None else None
        return value if isinstance(value, dict) else {}

    def derived(address: str) -> str | None:
        """What a seed's held value is called when the seed derives it, not states it."""
        own = seed(address)
        if topoff.topoff_record(own) is not None:
            return "held level of `topoff`"
        if topoff.held_value(own, seed) is not None:
            return "held lifetime of `topoff_lifetime`"
        return None

    def nominal(address: str) -> tuple[Any, list[str]]:
        channel = channels[address]
        if address in defaults:
            value, record = defaults[address]
            return value, stating_files(record, None, _MODELS_FILE)
        own = seed(address)
        held = topoff.held_value(own, seed)
        if held is not None:
            return held, stating_files(channel, "simulation", _MODELS_FILE)
        if "start" in own:
            value_type = channel.get("value_type")
            coerced = coerce(own["start"], value_type, channel.get("options"), channel.get("shape"))
            return coerced, stating_files(channel, "simulation", _MODELS_FILE)
        setpoint = setpoint_of.get(address)
        if setpoint is not None:
            return nominal(setpoint)
        value = zero(channel.get("value_type"), channel.get("options"), channel.get("shape"))
        return value, stating_files(channel, None, _MODELS_FILE)

    for readback, setpoint in sorted(setpoint_of.items()):
        own = seed(readback)
        if readback in defaults or setpoint not in defaults or "start" not in own:
            continue
        mine, _stating = nominal(readback)
        theirs = defaults[setpoint][0]
        if mine != theirs:
            run.errors.append(
                paired_nominal_error(
                    readback,
                    own["start"],
                    setpoint,
                    theirs,
                    stating_files(channels[readback], "simulation", _MODELS_FILE),
                    derived="pair" in channels[setpoint].get("provenance", {}).get("defaults", []),
                )
            )

    records = FacilityRecords(run.document)
    starts = {address: records.engine_start(address) for address in wired}
    _relative_noise(run, channels, starts, setpoint_of)

    for address, limit in limit_records(run.document).items():
        span = record_range(limit)
        if span is None or "linear" in seed(address):
            continue
        low, high = span
        value, files = nominal(address)
        if (
            channels[address].get("role") == "setpoint"
            and not low <= 0 <= high
            and address not in defaults
            and "start" not in seed(address)
            and derived(address) is None
        ):
            run.stop(
                "behaviour-missing",
                "channel",
                address,
                sorted({*files, _LIMITS_FILE}),
                f"limits band [{low:g}, {high:g}] excludes 0 and the channel has no start value",
                f"add a `start` for it in {source_tree.display_path(source_tree.path('behaviours'))}",
            )
            continue
        if value < low:
            side, bound = "`min_value`", low
        elif value > high:
            side, bound = "`max_value`", high
        else:
            continue
        run.stop(
            "behaviour-invalid",
            "channel",
            address,
            sorted({*files, _LIMITS_FILE}),
            f"{derived(address) or 'start value'} {exact_number(value)} lies {'below' if value < low else 'above'} {side} {exact_number(bound)}",
            "move the start value inside [min_value, max_value], or widen the limits record",
        )


def _relative_noise(
    run: _Run,
    channels: Mapping[str, dict[str, Any]],
    starts: Mapping[str, Any],
    setpoint_of: Mapping[str, str],
) -> None:
    """The rules of a relative noise on a wired channel, whose start value its engine gives.

    ``starts`` holds that value by wired address, ``None`` for a channel the
    engine gives none, as one wired only as a weight. It has to be a number, and
    the reading's motion at it stays inside its setpoint's tolerance.
    """
    from osprey_connectors.simulation.envelope import motion_envelope
    from osprey_facility.validate import tolerance_bound

    def relative(noise: Any) -> bool:
        return isinstance(noise, dict) and "relative" in noise

    def number(address: str) -> bool:
        start = starts[address]
        return isinstance(start, int | float) and not isinstance(start, bool)

    remedy = "state `absolute`"
    for scenario in run.document.get("scenarios", []):
        for address, noise in sorted((scenario.get("noise") or {}).items()):
            if address in starts and relative(noise) and not number(address):
                run.stop(
                    "behaviour-invalid",
                    "scenario",
                    scenario["name"],
                    stating_files(scenario, "noise", _MODELS_FILE),
                    f"`noise.{address}` is relative, and the channel has no numeric start value",
                    remedy,
                )
    for address in sorted(set(starts) & set(channels)):
        behaviour = channels[address].get("simulation")
        if not isinstance(behaviour, dict) or not relative(behaviour.get("noise")):
            continue
        files = stating_files(channels[address], "simulation", _MODELS_FILE)
        if not number(address):
            run.stop(
                "behaviour-invalid",
                "channel",
                address,
                files,
                "a relative `noise` on a channel whose start value is no number",
                remedy,
            )
            continue
        setpoint = setpoint_of.get(address)
        bound = None if setpoint is None else tolerance_bound(channels[setpoint])
        envelope = motion_envelope(cast("BehaviourRecord", behaviour), start=starts[address])
        if setpoint is None or bound is None or envelope <= bound:
            continue
        unit = channels[setpoint].get("unit", "")
        run.stop(
            "behaviour-invalid",
            "channel",
            setpoint,
            files,
            f"the simulated readback {address} moves up to {envelope:g} {unit} at its start "
            f"value, more than {setpoint} settles within ({bound:g} {unit})",
            "lower the behaviour's `noise`/`drift`, or widen `tolerance`",
        )


# --- writes --------------------------------------------------------------------------


def _write_positions(document: dict[str, Any], positions: Mapping[str, _Position]) -> None:
    """Write each wired device's computed slots that no source states."""
    for device in document.get("devices", []):
        position = positions.get(device["id"])
        if position is None:
            continue
        values = {"model": position.model, "s": position.s, "length": position.length}
        unstated = {slot: value for slot, value in values.items() if slot not in device}
        device.update(unstated)
        device["provenance"] = add_defaults(device.get("provenance", {}), unstated)


def _write_ordinals(document: dict[str, Any], periodic: Mapping[str, float]) -> None:
    devices = document.get("devices", [])
    for device_id, ordinals in compute_ordinals(devices, periodic=periodic).items():
        device = next(d for d in document["devices"] if d["id"] == device_id)
        device.update(ordinals)
        device["provenance"] = add_defaults(device.get("provenance", {}), ordinals)


def _write_groups(document: dict[str, Any]) -> None:
    membership = resolve_groups(document.get("groups", []))
    for device in document.get("devices", []):
        groups = membership.get(device["id"])
        if groups:
            device["groups"] = groups
            device["provenance"] = add_defaults(device.get("provenance", {}), ("groups",))


def _list_texture(document: dict[str, Any]) -> None:
    models = [m for m in document.get("models", []) if m["name"] != TEXTURE]
    models.sort(key=lambda model: model["name"])
    document["models"] = [*models, {"name": TEXTURE, "engine": TEXTURE}]


# --- lookups derived from the records ------------------------------------------------


def compute_ordinals(
    devices: Iterable[Mapping[str, Any]], *, periodic: Mapping[str, float] | None = None
) -> dict[str, dict[str, int]]:
    """Number each positioned device among its class, per place and per model.

    Only devices with a ``class`` and an ``s`` are numbered, from 1 in s order
    with ties broken by id. ``ordinalInPlace`` counts within (class, place)
    and is given only to a device with a place; ``ordinalInModel`` counts
    within (class, model) and is given only to a device with a model. No
    ordinal compares positions of two models. On a periodic model the s is
    read modulo the deck's length, so a stated s past the end is numbered
    where it is placed.

    Args:
        devices: The device records, with ``model`` and ``s`` computed or stated.
        periodic: The deck length of each periodic model, by model name.

    Returns:
        ``{device id: {ordinalInPlace?, ordinalInModel}}`` for each numbered
        device.
    """
    by_place: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
    by_model: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
    for device in devices:
        if "s" not in device or "class" not in device:
            continue
        s = float(device["s"])
        length_m = (periodic or {}).get(str(device.get("model")))
        if length_m:
            s %= length_m
        key = (s, str(device["id"]))
        if "model" in device:
            by_model[(str(device["class"]), str(device["model"]))].append(key)
        if "place" in device:
            by_place[(str(device["class"]), str(device["place"]))].append(key)
    ordinals: dict[str, dict[str, int]] = defaultdict(dict)
    for slot, table in (("ordinalInPlace", by_place), ("ordinalInModel", by_model)):
        for members in table.values():
            for ordinal, (_s, device_id) in enumerate(sorted(members), start=1):
                ordinals[device_id][slot] = ordinal
    return {device_id: dict(sorted(slots.items())) for device_id, slots in sorted(ordinals.items())}


def resolve_groups(groups: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Invert group membership: each device's groups, sorted.

    Members are device ids; no name is resolved.

    Args:
        groups: The group records.

    Returns:
        ``{device id: [group id, ...]}`` for each device some group names.
    """
    membership: dict[str, set[str]] = defaultdict(set)
    for group in groups:
        for member in group.get("members") or []:
            membership[str(member)].add(str(group["id"]))
    return {device: sorted(ids) for device, ids in sorted(membership.items())}
