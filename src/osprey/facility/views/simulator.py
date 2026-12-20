"""The simulator view: the models a render serves, their addresses and decks.

Written into ``<render>/data/simulator/``::

    served_models.json   {schema: osprey.facility.served_models/1, models: [...]}
    addresses.json       {schema: osprey.facility.addresses/1, channels: [...], status: [...],
                          server_health: [...]}
    decks/<model><suffix>   a byte copy of each deck-bearing model's deck, under its own suffix
    decks/<model>.<file>    a byte copy of each file the model's settings name beside its deck
    variables.json       {schema: osprey.facility.simulator/4, code, models: [...], channels: [...]}
    seeds.json           {schema: osprey.facility.seeds/2, seeds: {<address>: <seed record>}};
                         schema osprey.facility.seeds/3 when a seed names an array
    arrays/<checksum>.npy  a byte copy of each NumPy array file a seed names
    follows.json         {schema: osprey.facility.follows/1, totals: {...}, pairs: [...]}
    scenarios.json       {schema: osprey.facility.scenarios/4, scenarios: [...]}
    scenarios/<name>/    a byte copy of each file a scenario's logbook entries attach

``models`` lists the served physics models sorted by name, then ``texture``;
readers building physics children or selectors skip engine ``texture``.
``channels`` is every channel address of the facility file, sorted; ``status``
is ``<code>:SIM:<model>:STATUS`` for each served physics model and appears in
no other view. A deck is copied for every model that names one, served or not,
so a render's deck set does not depend on ``simulation.models``.

``variables.json`` lists every model record of the facility file, sorted by
name, as ``{name, engine, served, settings, deck, wiring, inputs?}``: ``deck`` is the
copy's path under ``data/simulator/`` or null, ``settings`` are the model's
settings with every file they name beside the deck named as the view carries
it (:func:`served_settings`), ``wiring`` is
``simulator_wiring`` of the model (empty for a model without wiring) and
``inputs`` is the model's ``inputs`` verbatim, in declared order, present only
when the model declares one, so a model without inputs is written as under
``/3``. Its
``channels`` are every channel, sorted by address, as ``{address, role, pair,
value_type, options?, shape?, element_type?, started_by?, unit, description, writable,
value_range, owner, on}``: ``role`` defaults to ``readback`` and ``value_type`` to ``float``
as in the facility file; ``pair`` is a setpoint's readback (itself when it names none) and
null on any other role; ``owner`` is the model wiring the address, as a record's
``address`` or under its ``also``, else ``texture``; ``on`` is the node the facility record puts the channel on,
``{device: id}`` or ``{place: id}``, or null. ``writable`` and ``value_range`` come from the channel's limits
record (``value_range`` = ``[min_value, max_value]`` when it states both, else
null); a setpoint without a record is writable only when the simulated
target's limits mode is ``optional``, and every other channel without a record
is not writable. ``started_by`` is the command whose write moves a setpoint's
readback, under each address of its record; on a setpoint a served physics
model wires the render stops (``command-invalid``), as the runtime's reader
refuses it.

``seeds.json`` maps each channel carrying a seed record to that record, less
``follows``, which a setpoint's ``pair`` in ``variables.json`` already carries;
a seed of ``follows`` alone is not listed. A waveform's seed that names a
text file as ``nominal_file`` carries the file's numbers as ``nominal``. One
that names a NumPy array file carries ``nominal_array``, the path under
``data/simulator/`` of the file's byte copy, ``arrays/<first 16 hex digits of
its SHA-256>.npy``; files of the same bytes share one copy. A ``seeds.json``
with such a seed states schema ``osprey.facility.seeds/3``, which a reader
from before array seeds refuses; without one it is written as before. A
seed's ``frame`` carries each background ``file`` the same way, as ``array``
in place of ``file``. A
waveform channel's ``element_type`` is in ``variables.json`` unless it is
``float64``. A seed stating ``responds`` carries
the status's ``idle`` as its ``nominal`` and ``responds`` as ``{to, for_s,
value}``.
``follows.json`` says for each pair, a setpoint whose ``pair`` names another
channel, whether the simulation follows it: ``pairs`` lists ``{setpoint,
readback, follow, why, copy?, labels?}`` sorted by readback, then setpoint,
where ``follow`` is ``default``, ``seed`` (the readback's seed ``follows`` names
the setpoint) or ``not followed``; a followed pair states ``copy``, ``value`` or
``index``, and one copied by index lists ``labels``, ``[setpoint state, readback
label]`` per index; ``totals`` counts each word. The runtime does not read it; a
setpoint's ``pair`` in ``variables.json`` is the readback it follows, so the two
agree.
``scenarios.json`` lists every scenario, sorted by name, with each block it
states carried verbatim, but that a key of ``overrides``, ``couple``, ``noise``,
``channel_faults``, and an entry of ``still``, that
names a served model's wiring record under ``also`` is written as the record's ``address``;
``errors`` maps each model a scenario's errors resolve to
(:func:`osprey_facility.scenario_errors.scenario_errors`) to ``{targets, stated}``,
each target a record address, an element name or ``lattice``, plus
``inactive: model not simulated`` when the render does not serve the model;
``stopped_servers`` keeps only the IOCs this render serves, and each named IOC of
a model the render does not serve moves to ``inactive_servers``, mapped to
``model not served``, and stops nothing; such a name is refused only when its
scenario is one of the render's ``simulation.default_scenarios``;
``still`` is the sorted list of float addresses its ``all``, addresses and
selections resolve to; a scenario named ``still`` that stills every float
reading is listed when no file defines one. Each
file a logbook entry's ``attachments`` names, relative to the facility's
``simulation/scenarios/<name>/``, is copied to the same path under the view's
``scenarios/<name>/``, so the entries read back against the view's copy.

``simulator_wiring`` gives one model's wiring entries: each wired address with
the further addresses it states under ``also``, its element (or slices), the
inputs it sums under ``sum``, its engine block and calibration, plus the slots the build
filled from the channel, its limits record and the model's engine (direction,
unit, default, value_range, engine_role, plane, refresh, marks) and, for a waveform
channel, its ``value_type`` and ``shape``.
"""

from __future__ import annotations

import copy
import hashlib
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from osprey.facility.views import ViewInputs, view_bytes
from osprey_connectors.simulation.servers import served_servers
from osprey_connectors.simulation.state import STILL_SCENARIO
from osprey_connectors.simulation.values import DEFAULT_VALUE_TYPE, is_waveform
from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    ADDRESSES_SCHEMA,
    DECKS_DIR,
    SCENARIOS_DIR,
    SCENARIOS_FILE,
    SCENARIOS_SCHEMA,
    SEEDS_FILE,
    SEEDS_SCHEMA,
    SERVED_MODELS_FILE,
    SERVED_MODELS_SCHEMA,
    SETPOINT,
    VARIABLES_FILE,
    VARIABLES_SCHEMA,
    SimulatorView,
)

try:
    from osprey_connectors.simulation.view import ARRAYS_DIR, SEEDS_ARRAYS_SCHEMA
except ImportError:
    # An osprey-connectors from before array seeds reads no array from a view:
    # none is carried, and every view states the schema that reader takes.
    from osprey_connectors.simulation.view import SEEDS_SCHEMA as SEEDS_ARRAYS_SCHEMA

    ARRAYS_DIR = None  # type: ignore[assignment]
from osprey_facility import DEFAULT_ROLE, STILL_ALL, TEXTURE, source_tree, wiring_addresses
from osprey_facility.records import FacilityRecords
from osprey_facility.scenario_errors import scenario_errors
from osprey_facility.scenarios import scenario_logbook
from osprey_facility.simulated import resolved_still, server_health_addresses, status_address
from osprey_facility.validate import (
    limit_records,
    record_range,
    record_writable,
    stating_files,
)

__all__ = [
    "ADDRESSES_FILE",
    "FOLLOWS_FILE",
    "FOLLOWS_SCHEMA",
    "ADDRESSES_SCHEMA",
    "DECKS_DIR",
    "INACTIVE_NOT_SIMULATED",
    "INACTIVE_UNSERVED",
    "SCENARIOS_DIR",
    "SCENARIOS_FILE",
    "SCENARIOS_SCHEMA",
    "SEEDS_FILE",
    "SEEDS_SCHEMA",
    "SERVED_MODELS_FILE",
    "SERVED_MODELS_SCHEMA",
    "VARIABLES_FILE",
    "VARIABLES_SCHEMA",
    "served_deck_path",
    "served_settings",
    "simulator_wiring",
    "unlisted_setpoints_writable",
    "withdraw_scenarios",
    "write_simulator_view",
]


#: The file saying which pairs the simulation follows, and why; no runtime reads it.
FOLLOWS_FILE = "follows.json"
FOLLOWS_SCHEMA = "osprey.facility.follows/1"

#: The mark a scenario's stopped servers carry for a model the render does not serve.
INACTIVE_UNSERVED = "model not served"

#: The mark a scenario's errors carry for a model the render does not serve.
INACTIVE_NOT_SIMULATED = "model not simulated"

#: The channel keys ``variables.json`` carries only when the record states them.
_CHANNEL_OPTIONAL_KEYS = ("options", "shape", "precision", "started_by")

#: The channel slot stating a waveform's element type, and the type that goes unstated.
_ELEMENT_TYPE = "element_type"
_DEFAULT_ELEMENT_TYPE = "float64"

#: The scenario blocks ``scenarios.json`` carries verbatim when stated.
_SCENARIO_BLOCKS = (
    "description",
    "overrides",
    "archiver",
    "logbook",
    "sessions",
    "requests",
    "drivers",
    "couple",
    "noise",
    "channel_faults",
    "stopped_servers",
    "clock",
    "writes_per_step",
)

#: The scenario blocks keyed by channel address.
_ADDRESS_KEYED_BLOCKS = ("overrides", "couple", "noise", "channel_faults")

#: The scenario ``scenarios.json`` lists when no file defines ``still``.
_BUILT_IN_STILL = {
    "name": STILL_SCENARIO,
    "description": "Every reading serves without drift, couplings or noise.",
    "still": STILL_ALL,
}

#: The keys a wiring entry may carry, in emission order: the wiring record's
#: authored keys, then the slots the build computed.
_WIRING_ENTRY_KEYS = (
    "id",
    "address",
    "also",
    "element",
    "slices",
    "sum",
    "engine",
    "calibration",
    "direction",
    "unit",
    "default",
    "value_range",
    "engine_role",
    "plane",
    "refresh",
    "marks",
)

#: The channels and models last wired and each model's wiring of them, keyed on
#: the model: every render of one build hands in the same document, and a render
#: whose served set or configuration differs writes this view again, so each model
#: is wired once per build. Keyed on the two lists the wiring reads, which every
#: read model of one document shares. One slot: the view reads one build's document
#: at a time.
_wired: list[tuple[Any, Any, dict[str, list[dict[str, Any]]]]] = []


def simulator_wiring(records: FacilityRecords, model: str) -> list[dict[str, Any]]:
    """The wiring entries of one model, in the facility file's record order.

    Each entry holds the keys of ``_WIRING_ENTRY_KEYS`` the wiring record
    carries; where the wired channel is a waveform, the entry adds the
    channel's ``value_type`` and ``shape``. A key the record lacks is absent
    from its entry.

    Args:
        records: The facility file's records.
        model: The model's name.

    Returns:
        One entry per wiring record of the model; empty for a model without
        wiring. The entries share no objects with the facility file.

    Raises:
        KeyError: The facility file has no model named ``model``.
    """
    entry = records.require("model", model)
    channels, models = records.document.get("channels"), records.document.get("models")
    slot = next((s for s in _wired if s[0] is channels and s[1] is models), None)
    if slot is None:
        slot = (channels, models, {})
        _wired[:] = [slot]
    wiring = slot[2].get(model)
    if wiring is None:
        wiring = slot[2][model] = _wire(records, entry)
    return copy.deepcopy(wiring)


def _wire(records: FacilityRecords, entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Compute :func:`simulator_wiring` of ``entry`` without the per-build memo."""
    return [
        {
            **{key: copy.deepcopy(record[key]) for key in _WIRING_ENTRY_KEYS if key in record},
            **_waveform(records.record("channel", str(record["address"])) or {}),
        }
        for record in entry.get("wiring", [])
    ]


def served_deck_path(model: Mapping[str, Any]) -> str | None:
    """The file the view serves a model's deck as, relative to the view.

    Args:
        model: A facility-file model record.

    Returns:
        ``decks/<model><suffix>``, the suffix of the deck the model names;
        ``None`` for a model with no deck.
    """
    deck = model.get("deck")
    if not deck:
        return None
    return f"{DECKS_DIR}/{model['name']}{Path(deck).suffix}"


def served_settings(
    inputs: ViewInputs, model: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Path]]:
    """A model's settings as the view holds them, and the files they name beside the deck.

    A model's settings may name a file relative to the directory of its deck.
    The view holds a copy of the deck and nothing else of that directory, so
    the model's engine is asked which files those are
    (``served_settings(settings, carry)`` of the plug-in): each is served as
    ``decks/<model>.<file name>``, numbered when two files of one model share
    a name, and the settings in the view name that copy.

    Args:
        inputs: The render's view inputs.
        model: A facility-file model record.

    Returns:
        ``(settings, files)``: the settings ``variables.json`` lists for the
        model, and each carried file's path under the view with the file it
        is a copy of. The settings as authored and no file for a model with
        no deck, or whose engine states no ``served_settings``.
    """
    from osprey_connectors.simulation.engine_runtime import lookup_engine

    settings = copy.deepcopy(model.get("settings") or {})
    files: dict[str, Path] = {}
    deck, engine = model.get("deck"), model.get("engine")
    plugin = lookup_engine(str(engine)) if deck and engine else None
    served = None if plugin is None else getattr(plugin, "served_settings", None)
    if served is None:
        return settings, files
    directory = (inputs.facility_dir / str(deck)).parent
    names: dict[Path, str] = {}

    def carry(stated: str) -> str:
        source = (directory / stated).resolve()
        if source not in names:
            name, count = f"{model['name']}.{source.name}", 1
            while f"{DECKS_DIR}/{name}" in files:
                count += 1
                name = f"{model['name']}.{count}.{source.name}"
            names[source] = name
            files[f"{DECKS_DIR}/{name}"] = source
        return names[source]

    return dict(served(settings, carry)), files


def _waveform(channel: Mapping[str, Any]) -> dict[str, Any]:
    """A waveform channel's ``value_type`` and ``shape``; nothing for any other channel."""
    if not is_waveform(channel.get("value_type")):
        return {}
    return {"value_type": "waveform", "shape": list(channel.get("shape") or [])}


def unlisted_setpoints_writable(rendered_config: Mapping[str, Any]) -> bool:
    """Whether a setpoint without a limits record is writable on the simulated target."""
    from osprey_connectors.types import (
        LIMITS_MODE_OPTIONAL,
        resolve_control_system_type,
        type_limits_posture,
    )

    section = rendered_config.get("control_system") or {}
    posture = type_limits_posture(section, resolve_control_system_type(section))
    return posture.mode == LIMITS_MODE_OPTIONAL


def _variables_document(inputs: ViewInputs) -> dict[str, Any]:
    doc = inputs.records.document
    models = sorted(doc.get("models", []), key=lambda model: str(model["name"]))
    owners: dict[str, str] = {}
    for model in models:
        for record in model.get("wiring", []):
            for address in wiring_addresses(record):
                owners.setdefault(address, str(model["name"]))
    limits = limit_records(doc)
    unlisted_writable = unlisted_setpoints_writable(inputs.rendered_config)

    from osprey_facility.pairing import simulated_pairs

    followed = {
        setpoint: readback
        for readback, setpoint in simulated_pairs(
            {str(c["id"]): c for c in doc.get("channels", [])}
        ).items()
    }
    serving = {
        str(model["name"])
        for model in models
        if model["name"] in inputs.served
        and model["name"] != TEXTURE
        and model.get("engine") != TEXTURE
    }
    channels: list[dict[str, Any]] = []
    for row in sorted(doc.get("channels", []), key=lambda channel: str(channel["id"])):
        address = str(row["id"])
        record = inputs.records.channel(address) or row
        if (
            "started_by" in row
            and owners.get(address) in serving
            and inputs.records.record_address(address) == address
        ):
            raise _started_on_a_model(address, row, owners[address])
        role = record.get("role", DEFAULT_ROLE)
        value_type = record.get("value_type", DEFAULT_VALUE_TYPE)
        entry = limits.get(address)
        if entry is not None:
            writable = record_writable(entry, role, value_type)
            value_range = list(span) if (span := record_range(entry)) else None
        else:
            writable = role == SETPOINT and unlisted_writable
            value_range = None
        channel: dict[str, Any] = {
            "address": address,
            "role": role,
            "pair": followed.get(address, address) if role == SETPOINT else None,
            "value_type": value_type,
            "unit": record.get("unit"),
            "description": record.get("description"),
            "writable": writable,
            "value_range": value_range,
            "owner": owners.get(address, TEXTURE),
            "on": copy.deepcopy(record.get("on")),
        }
        for key in _CHANNEL_OPTIONAL_KEYS:
            if record.get(key) is not None:
                channel[key] = copy.deepcopy(record[key])
        if record.get(_ELEMENT_TYPE) not in (None, _DEFAULT_ELEMENT_TYPE):
            channel[_ELEMENT_TYPE] = str(record[_ELEMENT_TYPE])
        channels.append(channel)

    return {
        "schema": VARIABLES_SCHEMA,
        "code": str(doc["identity"]["code"]),
        "models": [_model_entry(inputs, model) for model in models],
        "channels": channels,
    }


def _started_on_a_model(address: str, row: Mapping[str, Any], model: str) -> Exception:
    """The stop for ``started_by`` on a setpoint the served physics ``model`` wires.

    The runtime's view reader refuses such a channel; only the render knows
    which models it serves, so the render stops before it writes one.
    """
    from osprey_facility.errors import FacilityBuildError

    return FacilityBuildError(
        "command-invalid",
        address,
        stating_files(row, "started_by"),
        f"serve {address} from the texture in this render, or remove `started_by`; "
        "a model's setpoint is not started by a command in the simulation",
        record_kind="channel",
        detail=f"`started_by` on {address}, which served model {model} wires",
    )


def _model_entry(inputs: ViewInputs, model: Mapping[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": model["name"],
        "engine": model.get("engine"),
        "served": model["name"] in inputs.served,
        "settings": served_settings(inputs, model)[0],
        "deck": served_deck_path(model),
        "wiring": simulator_wiring(inputs.records, str(model["name"])),
    }
    if model.get("inputs"):
        entry["inputs"] = copy.deepcopy(list(model["inputs"]))
    return entry


def _seeds_document(
    doc: Mapping[str, Any], facility_dir: Path, arrays: dict[str, Path] | None = None
) -> dict[str, Any]:
    """The seeds document of the facility file ``doc``.

    Args:
        doc: The facility file.
        facility_dir: The facility tree a ``nominal_file`` is read from.
        arrays: Filled with each array file the document names, by its path
            under the view; the caller copies them.

    Returns:
        The document. Its schema is :data:`SEEDS_ARRAYS_SCHEMA` when a seed
        names an array, else :data:`SEEDS_SCHEMA`.
    """
    # `follows` is decided at build time and carried by a setpoint's `pair` in
    # variables.json; the runtime reads seeds for values and motion only. A text
    # `nominal_file` is read here, so the runtime finds its numbers as `nominal`.
    # An array file is not expanded: the view carries a copy and the seed names it.
    read_numbers: Callable[[Path], list[float]] | None
    is_array_file: Callable[[str], bool]
    try:
        from osprey_facility.seed_files import NOMINAL_FILE
        from osprey_facility.seed_files import is_array_file as _is_array_file
        from osprey_facility.seed_files import read_numbers as _read_numbers

        read_numbers, is_array_file = _read_numbers, _is_array_file
    except ImportError:
        is_array_file = _never_an_array_file
        try:
            # An osprey-facility from before array files reads every file as
            # text, in validation too, so no array file reaches here.
            from osprey_facility.seed_files import NOMINAL_FILE
            from osprey_facility.seed_files import read_numbers as _read_numbers

            read_numbers = _read_numbers
        except ImportError:
            # An osprey-facility from before `nominal_file`. Its validation passes no
            # seed that carries the slot; one that reaches here anyway is refused.
            NOMINAL_FILE = "nominal_file"
            read_numbers = None

    seeds = {}
    carried: dict[Path, str] = {}
    for channel in doc.get("channels", []):
        seed = channel.get("simulation")
        if seed is None:
            continue
        kept = {
            key: copy.deepcopy(value)
            for key, value in seed.items()
            if key not in ("follows", NOMINAL_FILE)
        }
        if NOMINAL_FILE in seed:
            if read_numbers is None:
                raise _unread_seed(channel, "upgrade osprey-facility", "this osprey-facility")
            source = facility_dir / str(seed[NOMINAL_FILE])
            if is_array_file(str(seed[NOMINAL_FILE])):
                if ARRAYS_DIR is None:
                    raise _unread_seed(channel, "upgrade osprey-connectors", "this simulator")
                if source not in carried:
                    checksum = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
                    carried[source] = f"{ARRAYS_DIR}/{checksum}.npy"
                kept["nominal_array"] = carried[source]
            else:
                kept["nominal"] = read_numbers(source)
        if "responds" in kept:
            kept.update(_responding(channel, kept["responds"]))
        background = (kept.get("frame") or {}).get("background")
        if background:
            if ARRAYS_DIR is None:
                raise _unread_seed(channel, "upgrade osprey-connectors", "this simulator", "frame")
            for stated in (background, *(background.get("alternatives") or ())):
                source = facility_dir / str(stated.pop("file"))
                if source not in carried:
                    checksum = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
                    carried[source] = f"{ARRAYS_DIR}/{checksum}.npy"
                stated["array"] = carried[source]
        if kept:
            seeds[str(channel["id"])] = kept
    if arrays is not None:
        arrays.update((path, source) for source, path in carried.items())
    return {"schema": SEEDS_ARRAYS_SCHEMA if carried else SEEDS_SCHEMA, "seeds": seeds}


def _never_an_array_file(_relative: str) -> bool:
    """The answer of an osprey-facility from before array files: every file is text."""
    return False


def _unread_seed(
    channel: Mapping[str, Any], remedy: str, reader: str, slot: str = "nominal_file"
) -> Exception:
    """The stop for a seed whose ``slot`` an installed package cannot read."""
    from osprey_facility.errors import FacilityBuildError

    return FacilityBuildError(
        "value-invalid",
        str(channel["id"]),
        [],
        f"{remedy} to a release that reads {slot}",
        record_kind="channel",
        detail=f"its seed states {slot}, which {reader} cannot read",
    )


def _responding(channel: Mapping[str, Any], responds: Mapping[str, Any]) -> dict[str, Any]:
    """A responding status's ``nominal``, its ``idle``, and its ``responds`` with its ``value``.

    The build writes ``value`` into every responding status's row.
    """
    return {
        "nominal": copy.deepcopy(channel["idle"]),
        "responds": {"to": responds["to"], "for_s": responds["for_s"], "value": responds["value"]},
    }


def _follows_document(doc: Mapping[str, Any]) -> dict[str, Any]:
    from osprey_facility.pairing import follow_totals, pair_follows

    follows = pair_follows({str(c["id"]): c for c in doc.get("channels", [])})
    return {
        "schema": FOLLOWS_SCHEMA,
        "totals": follow_totals(follows),
        "pairs": [
            {key: value for key, value in follow._asdict().items() if value is not None}
            for follow in follows
        ],
    }


def _split_stopped_servers(
    inputs: ViewInputs, scenario: Mapping[str, Any]
) -> tuple[list[str], dict[str, str]]:
    """A scenario's ``stopped_servers``: the names this render stops, and the inactive rest.

    The validator refuses a name that is no simulated IOC of the facility;
    only the render knows which models it serves. A name of an unserved model
    stops nothing, so it follows the rule for an error on an unserved model: it
    is marked ``model not served`` and left out of the stop. It is refused only
    when the scenario is one of the render's default scenarios, which would
    otherwise come up stopping nothing.

    Raises:
        FacilityBuildError: ``value-invalid``: a default scenario names an IOC
            this render does not serve.
    """
    from osprey.simulation.apply import started_default_scenarios
    from osprey_facility.errors import FacilityBuildError

    name = str(scenario["name"])
    physics = [
        str(model["name"])
        for model in inputs.records.document.get("models", [])
        if model["name"] in inputs.served
        and model["name"] != TEXTURE
        and model.get("engine") != TEXTURE
    ]
    known = served_servers(physics)
    stopped = [str(ioc) for ioc in scenario["stopped_servers"] if ioc in known]
    unserved = [str(ioc) for ioc in scenario["stopped_servers"] if ioc not in known]
    if unserved and name in started_default_scenarios(inputs.rendered_config):
        raise FacilityBuildError(
            "value-invalid",
            name,
            [source_tree.keyed_file("scenarios", name)],
            f"serve the model in this render, remove `{unserved[0]}` from `stopped_servers`, "
            f"or drop `{name}` from `simulation.default_scenarios`; "
            f"this render serves {', '.join(f'`{ioc}`' for ioc in sorted(known))}",
            record_kind="scenario",
            detail=f"default scenario `{name}`'s `stopped_servers` names `{unserved[0]}`, "
            "which this render does not serve",
        )
    return stopped, dict.fromkeys(unserved, INACTIVE_UNSERVED)


def _record_addresses(records: FacilityRecords, served: Iterable[str]) -> dict[str, str]:
    """Each address a served model's wiring record names under ``also``, mapped to its ``address``.

    A model the render does not serve leaves every address of its wiring to
    the texture model, each a channel of its own.
    """
    served = set(served)
    record_of: dict[str, str] = {}
    for address in sorted(records.ids("channel")):
        own = records.record_address(address)
        if own != address and records.wiring_model(address) in served:
            record_of[address] = own
    return record_of


def _by_record_address(block: Any, record_of: Mapping[str, str]) -> Any:
    """A copy of a scenario block keyed by address, each key the address of its wiring record.

    A key naming a record under ``also`` becomes the record's ``address``; an
    entry keyed by that ``address`` itself stands over it.
    """
    if not isinstance(block, Mapping) or not any(str(key) in record_of for key in block):
        return copy.deepcopy(block)
    keyed = {record_of[str(key)]: value for key, value in block.items() if str(key) in record_of}
    keyed.update({key: value for key, value in block.items() if str(key) not in record_of})
    return copy.deepcopy(keyed)


def _scenarios_document(inputs: ViewInputs) -> dict[str, Any]:
    record_of = _record_addresses(inputs.records, inputs.served)
    scenarios: list[dict[str, Any]] = []
    for scenario in sorted(
        inputs.records.document.get("scenarios", []), key=lambda s: str(s["name"])
    ):
        entry: dict[str, Any] = {"name": scenario["name"]}
        for block in _SCENARIO_BLOCKS:
            if scenario.get(block) is None:
                continue
            if block in _ADDRESS_KEYED_BLOCKS:
                entry[block] = _by_record_address(scenario[block], record_of)
            else:
                entry[block] = copy.deepcopy(scenario[block])
        if scenario.get("stopped_servers"):
            entry["stopped_servers"], inactive = _split_stopped_servers(inputs, scenario)
            if inactive:
                entry["inactive_servers"] = inactive
        if scenario.get("still") is not None:
            still = resolved_still(inputs.records, scenario)
            entry["still"] = sorted({record_of.get(address, address) for address in still})
        if scenario.get("errors") is not None:
            entry["errors"] = scenario_errors(inputs.records.document, scenario)
            for model, errors in entry["errors"].items():
                if model not in inputs.served:
                    errors["inactive"] = INACTIVE_NOT_SIMULATED
        scenarios.append(entry)
    if all(str(entry["name"]) != STILL_SCENARIO for entry in scenarios):
        scenarios.append(
            {**_BUILT_IN_STILL, "still": resolved_still(inputs.records, _BUILT_IN_STILL)}
        )
        scenarios.sort(key=lambda entry: str(entry["name"]))
    return {"schema": SCENARIOS_SCHEMA, "scenarios": scenarios}


def _copy_scenario_files(root: Path, inputs: ViewInputs) -> list[Path]:
    """Copy each file a scenario's logbook entries attach into the view.

    Every scenario's entries are read first
    (:func:`~osprey_facility.scenarios.scenario_logbook`), so an attachment
    that leaves its scenario directory, names a missing file or holds a
    malformed picture is refused before anything is copied. A file two entries
    attach is copied, and listed, once.
    """
    copies: dict[Path, Path] = {}
    for scenario in inputs.records.document.get("scenarios", []):
        name = str(scenario["name"])
        source = inputs.facility_dir / source_tree.keyed_dir("scenarios", name)
        scenario_logbook(scenario, source)
        for entry in scenario.get("logbook") or []:
            for item in entry.get("attachments") or []:
                for rel in item.values():
                    copies.setdefault(root / SCENARIOS_DIR / name / rel, source / rel)
    for target, origin in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(origin.read_bytes())
    return list(copies)


def write_simulator_view(root: Path, inputs: ViewInputs) -> list[Path]:
    """Write the simulator view into ``root``.

    Args:
        root: The view's directory, ``<render>/data/simulator``.
        inputs: The render's view inputs.

    Returns:
        The files written, in the order they were written.
    """
    doc = inputs.records.document
    code = str(doc["identity"]["code"])
    physics = [name for name in inputs.served if name != TEXTURE]
    arrays: dict[str, Path] = {}
    documents = {
        SERVED_MODELS_FILE: {"schema": SERVED_MODELS_SCHEMA, "models": list(inputs.served)},
        ADDRESSES_FILE: {
            "schema": ADDRESSES_SCHEMA,
            "channels": sorted(str(channel["id"]) for channel in doc.get("channels", [])),
            "status": [status_address(code, name) for name in physics],
            "server_health": [
                address for name in inputs.served for address in server_health_addresses(code, name)
            ],
        },
        VARIABLES_FILE: _variables_document(inputs),
        SEEDS_FILE: _seeds_document(doc, inputs.facility_dir, arrays),
        FOLLOWS_FILE: _follows_document(doc),
        SCENARIOS_FILE: _scenarios_document(inputs),
    }

    _report_archived_waveforms(inputs, documents[VARIABLES_FILE]["channels"])

    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, document in documents.items():
        target = root / name
        target.write_bytes(view_bytes(document))
        written.append(target)

    written.extend(_copy_scenario_files(root, inputs))

    for carried, source in sorted(arrays.items()):
        target = root / carried
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(source.read_bytes())
        written.append(target)

    for model in doc.get("models", []):
        served = served_deck_path(model)
        if served is None:
            continue
        (root / DECKS_DIR).mkdir(exist_ok=True)
        target = root / served
        target.write_bytes((inputs.facility_dir / model["deck"]).read_bytes())
        written.append(target)
        for carried, source in served_settings(inputs, model)[1].items():
            target = root / carried
            target.write_bytes(source.read_bytes())
            written.append(target)
    return written


def _report_archived_waveforms(inputs: ViewInputs, channels: Iterable[Mapping[str, Any]]) -> None:
    """Name every waveform channel the stored archive leaves out or reduces.

    A render with a ``va_archiver`` block archives the view's channels, and the
    block's size rule decides what happens to a waveform above
    ``waveform_max_elements``. The seed and the recorder apply that rule at
    ``osprey up``; the build states its outcome per channel here, so nobody
    learns of a missing or reduced channel from the archive. The rule itself
    is checked with the profile: a limit above what one document of the store
    holds never reaches a render.

    Where a waveform is stored as block means, or the archived waveforms
    together are above the size the cost note warns at, the build also states
    the cadence in force (that of the reduced waveforms and, where it is
    another, that of the waveforms stored whole), the documents it makes of a
    channel and their size.
    """
    from osprey.facility.views import report_note
    from osprey_connectors.simulation.archive import SeedKnobs

    if not isinstance(inputs.rendered_config.get("va_archiver"), Mapping):
        return
    knobs = SeedKnobs.from_config(inputs.rendered_config)
    # An osprey-connectors from before the size rule has no rule to state: it
    # archives every waveform whole.
    note_of = getattr(knobs, "waveform_note", None)
    if note_of is None:
        return
    shapes: dict[str, list[int]] = {}
    for channel in channels:
        if not is_waveform(channel.get("value_type")) or not channel.get("shape"):
            continue
        shapes[str(channel["address"])] = list(channel["shape"])
        note = note_of(str(channel["address"]), list(channel["shape"]))
        if note is not None:
            report_note(inputs, note)
    # What the archived waveforms cost at the cadence in force, so a store of
    # hundreds of gigabytes is read here and not found at `osprey up`. An
    # osprey-connectors from before the waveform cadence states no cost.
    cost_of = getattr(knobs, "waveform_cost_notes", None)
    if cost_of is None:
        return
    lines = cost_of(shapes)
    # The cadence and the total alone are no news for a view of small traces.
    if len(lines) > 2:
        for line in lines:
            report_note(inputs, line)


def withdraw_scenarios(root: Path, names: Iterable[str]) -> None:
    """Withdraw scenarios from the simulator view written into ``root``.

    ``scenarios.json`` lists the named scenarios no more and their
    ``scenarios/<name>/`` copies are gone; every other scenario and every
    other view file is left as written.

    Args:
        root: The view's directory, ``<render>/data/simulator``.
        names: The scenarios to withdraw.

    Raises:
        KeyError: the view lists no scenario of one of ``names``; nothing is
            withdrawn.
    """
    withdrawn = set(names)
    listed = SimulatorView.open(root).scenarios()
    missing = withdrawn - {str(scenario["name"]) for scenario in listed}
    if missing:
        raise KeyError(f"the simulator view lists no scenario {sorted(missing)}")
    kept = [_thawed(scenario) for scenario in listed if str(scenario["name"]) not in withdrawn]
    (root / SCENARIOS_FILE).write_bytes(view_bytes({"schema": SCENARIOS_SCHEMA, "scenarios": kept}))
    for name in withdrawn:
        shutil.rmtree(root / SCENARIOS_DIR / name, ignore_errors=True)


def _thawed(value: Any) -> Any:
    """A JSON value of a read-only view document, as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thawed(item) for item in value]
    return value
