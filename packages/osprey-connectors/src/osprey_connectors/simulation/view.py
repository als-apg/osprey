"""The simulator view a build writes, and the one reader of it.

``osprey build`` writes each render's simulator view into
``<render>/data/simulator/``; this module names its files and their schemas
and opens it. Every reader of a view opens it through :class:`SimulatorView`,
which refuses a file whose ``schema`` is not the one this OSPREY reads, so a
render from an older OSPREY is rebuilt rather than misread.

A wiring record of a physics model carries what its engine's ``describe()``
stated at build time: its ``engine_role`` (one of :data:`ENGINE_ROLES`), the transverse
``plane`` it steers or reads (``x``, ``y`` or ``None``), its ``refresh``
(one of :data:`REFRESH`) and, when it carries any, its ``marks`` (of
:data:`MARKS`). The words are the facility schema's. A ``readback`` is any read of an element's setting, paired
with a setpoint or not; a reader wanting the readback of a setpoint reads that
setpoint channel's ``pair``.

A wiring record may state further addresses of its variable under ``also``.
Each is a channel of the view whose ``owner`` is the record's model, and it is
served as the record's ``address`` is: :meth:`SimulatorView.record_address`
gives the address a channel is served as, and :attr:`Binding.addresses` every
address of a record.

A setpoint the texture serves whose channel states ``started_by`` moves its
readback when the setpoint named there, its command, is written; a seed's
``responds`` names the command whose write the channel answers. The reader
refuses either key when the command is not a setpoint of the view or is a
further address, ``started_by`` on a setpoint a physics model serves, a
``responds`` that lacks ``to``, ``for_s`` or ``value`` or times nothing, and a
``responds`` on a readback a setpoint's write moves. A seed's ``momentary``
states the seconds a command reads a written value before its start value; the
reader refuses one that is not ``{for_s}``, times nothing, or sits on a
channel that is no setpoint of the view.

A waveform's behaviour states its start value as ``start``, a list, or as
``start_array``, the path under the view of a NumPy array file the build
copied into :data:`ARRAYS_DIR`. The reader refuses a ``start_array`` that
sits beside a ``start`` or names no file of the view's :data:`ARRAYS_DIR`.
A behaviour's ``frame`` names the array of its background, and of each
alternative to it, as ``array`` in the same way, and the reader refuses one
that names no file of the view's :data:`ARRAYS_DIR`.

A view that holds ``seeds.json``, the name ``behaviours.json`` had before,
and no ``behaviours.json`` is refused: rebuild it with ``osprey build``.

The module imports only the standard library and ``osprey_connectors``, so a
reader that must not load a model can open a view.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast, overload

from osprey_connectors.simulation.engines import wired_channels

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.records import (
        AddressesDocument,
        BehaviourRecord,
        BehavioursDocument,
        ChannelRecord,
        ModelEntry,
        ScenarioRecord,
        ScenariosDocument,
        SimulatedModelsDocument,
        VariablesDocument,
        WiringRecord,
    )

__all__ = [
    "ADDRESSES_FILE",
    "ADDRESSES_SCHEMA",
    "ARRAYS_DIR",
    "BEHAVIOURS_FILE",
    "BEHAVIOURS_SCHEMA",
    "COMMAND_MARK",
    "DECKS_DIR",
    "ENGINEER",
    "ENGINE_ROLES",
    "HEARTBEAT",
    "INACTIVE_NOT_SIMULATED",
    "MARKS",
    "MONITOR",
    "OUTPUT",
    "PERIODIC",
    "PERIODIC_SERVER_HEALTH",
    "PLANES",
    "READBACK",
    "REFRESH",
    "SCENARIOS_DIR",
    "SCENARIOS_FILE",
    "SCENARIOS_SCHEMA",
    "SERVED_SIGNAL_PROPERTY",
    "SERVER_HEALTH_SIGNALS",
    "SCHEMAS",
    "SIMULATED_MODELS_FILE",
    "SIMULATED_MODELS_SCHEMA",
    "SETPOINT",
    "STATUS_SIGNAL",
    "UPTIME",
    "VARIABLES_FILE",
    "VARIABLES_SCHEMA",
    "VIEW_RELPATH",
    "Binding",
    "Channel",
    "Model",
    "NoSimulatorView",
    "SimulatorView",
    "ViewSchemaError",
    "retired_behaviours_spelling",
]

#: The view's directory under a render.
VIEW_RELPATH = PurePosixPath("data/simulator")

#: The file names are ``Final`` so that :meth:`SimulatorView.document` types
#: each one's document.
SIMULATED_MODELS_FILE: Final = "simulated_models.json"
SIMULATED_MODELS_SCHEMA = "osprey.facility.simulated_models/1"
ADDRESSES_FILE: Final = "addresses.json"
ADDRESSES_SCHEMA = "osprey.facility.addresses/1"
VARIABLES_FILE: Final = "variables.json"
VARIABLES_SCHEMA = "osprey.facility.simulator/6"
BEHAVIOURS_FILE: Final = "behaviours.json"
BEHAVIOURS_SCHEMA = "osprey.facility.behaviours/1"
#: The name ``behaviours.json`` had before; a view holding only it is refused.
_RETIRED_BEHAVIOURS_FILE = "seeds.json"
#: The name ``simulated_models.json`` had before; a view holding only it is refused.
_RETIRED_SIMULATED_MODELS_FILE = "served_models.json"
#: Each view file whose name changed, and the name it had.
_RETIRED_FILES: Mapping[str, str] = MappingProxyType(
    {
        BEHAVIOURS_FILE: _RETIRED_BEHAVIOURS_FILE,
        SIMULATED_MODELS_FILE: _RETIRED_SIMULATED_MODELS_FILE,
    }
)
SCENARIOS_FILE: Final = "scenarios.json"
#: Schema 4 states a scenario's errors under ``errors`` by error target; the
#: ``faults`` of schema 3 is not read. Schema 5 states a channel that gives no
#: answer as ``unreachable`` under ``channel_faults``; the ``stopped_servers``
#: of schema 4 is not read.
SCENARIOS_SCHEMA = "osprey.facility.scenarios/5"
#: The ``inactive`` a scenario's errors and channel faults carry when they are
#: on a model the render does not serve.
INACTIVE_NOT_SIMULATED = "model not simulated"
#: The view's directory holding a byte copy of each deck-bearing model's deck.
#: An output name of the view, not the facility tree's decks source path.
DECKS_DIR = "decks"
#: The view's directory holding each scenario's attached files,
#: ``scenarios/<name>/``. An output name of the view, not the facility tree's
#: scenarios source path.
SCENARIOS_DIR = "scenarios"
#: The view's directory holding a byte copy of each NumPy array file a seed
#: names, ``arrays/<first 16 hex digits of the file's SHA-256>.npy``.
ARRAYS_DIR = "arrays"

#: Each view file and the schema it carries.
SCHEMAS: Mapping[str, str] = MappingProxyType(
    {
        SIMULATED_MODELS_FILE: SIMULATED_MODELS_SCHEMA,
        ADDRESSES_FILE: ADDRESSES_SCHEMA,
        VARIABLES_FILE: VARIABLES_SCHEMA,
        BEHAVIOURS_FILE: BEHAVIOURS_SCHEMA,
        SCENARIOS_FILE: SCENARIOS_SCHEMA,
    }
)

#: The schemas this OSPREY reads besides the one :data:`SCHEMAS` names, per
#: file. A view from before ``simulator/5`` states wiring one record per
#: address, and one from before ``simulator/6`` leaves the own setpoint of a
#: record of several inputs unstated; either is rebuilt, not read.
_ALSO_READ: Mapping[str, frozenset[str]] = MappingProxyType({})

#: The engine of the model that serves every channel no physics model wires.
_TEXTURE = "texture"

SETPOINT = "setpoint"
READBACK = "readback"
MONITOR = "monitor"
OUTPUT = "output"
#: The engine roles a wiring record's description names. A channel's facility role
#: is ``setpoint`` or ``readback``.
ENGINE_ROLES = (SETPOINT, READBACK, MONITOR, OUTPUT)
#: The planes a wiring record's description names; ``None`` is no plane.
PLANES = ("x", "y")
PERIODIC = "periodic"
#: The refresh a wiring record's description names: ``pass`` with each
#: write's solve, ``periodic`` with the periodic solve alone, ``fast`` at the
#: fast period, ``event`` with each event the engine raises.
REFRESH = ("pass", PERIODIC, "fast", "event")
#: The mark of a record whose write is a command; only a ``write`` record
#: carries it.
COMMAND_MARK = "command"
#: The marks a wiring record's description may set.
MARKS = (COMMAND_MARK,)

#: The signal of a physics model's status address, ``<code>:SIM:<model>:STATUS``.
STATUS_SIGNAL = "STATUS"
HEARTBEAT = "HEARTBEAT"
UPTIME = "UPTIME"
ENGINEER = "ENGINEER"
#: The signals of a model's server health addresses, ``<code>:SIM:<model>:<signal>``,
#: in the order a view lists them.
SERVER_HEALTH_SIGNALS = (HEARTBEAT, UPTIME, ENGINEER)
#: The server health signals each periodic pass publishes.
PERIODIC_SERVER_HEALTH = (HEARTBEAT, UPTIME)
#: The directory property the simulator sets on each status and server health row,
#: valued with that row's signal; channel rows carry none.
SERVED_SIGNAL_PROPERTY = "signal"

#: The text a missing view reports.
_NO_VIEW_MESSAGE = "no simulator view at {path}: run osprey build"

#: The keys a wiring record's description adds.
_DESCRIPTION_KEYS = ("engine_role", "plane", "refresh")
#: The key listing the marks a wiring record carries; absent when it carries none.
_MARKS_KEY: Final = "marks"


class NoSimulatorView(LookupError):
    """The place holds no simulator view: it has no ``addresses.json``."""


class ViewSchemaError(ValueError):
    """A view file's ``schema`` is not the one this OSPREY reads, or its shape breaks that schema."""


#: The keys of a ``behaviours.json`` document and of its records under their
#: retired names, each with the name that replaced it.
_RETIRED_BEHAVIOURS_KEY = ("seeds", "behaviours")
_RETIRED_BEHAVIOUR_KEYS: Mapping[str, str] = MappingProxyType(
    {"nominal": "start", "nominal_array": "start_array"}
)


def retired_behaviours_spelling(document: Mapping[str, object]) -> str | None:
    """What a ``behaviours.json`` document still states under a retired name, or ``None``.

    Args:
        document: The document, as read.

    Returns:
        A clause naming the retired key and its successor, such as
        ``the behaviour of 'X' states `nominal`, which is now `start```.
    """
    old, new = _RETIRED_BEHAVIOURS_KEY
    if old in document:
        return f"the document states `{old}`, which is now `{new}`"
    behaviours = document.get(new)
    if not isinstance(behaviours, Mapping):
        return None
    for address, record in behaviours.items():
        if not isinstance(record, Mapping):
            continue
        for key, successor in _RETIRED_BEHAVIOUR_KEYS.items():
            if key in record:
                return f"the behaviour of {address!r} states `{key}`, which is now `{successor}`"
    return None


@overload
def _freeze(value: Mapping[str, object]) -> Mapping[str, object]: ...
@overload
def _freeze(value: object) -> object: ...
def _freeze(value: object) -> object:
    """A read-only copy of a JSON value: mappings as proxies, lists as tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    return value


@overload
def _copied(value: Mapping[str, object]) -> dict[str, object]: ...
@overload
def _copied(value: object) -> object: ...
def _copied(value: object) -> object:
    """A copy of a JSON value that shares no container with it; lists stay lists."""
    if isinstance(value, Mapping):
        return {key: _copied(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copied(item) for item in value]
    return value


#: A view file's ``(inode, size, mtime_ns)``, ``None`` for one that is absent.
_FileStat = tuple[int, int, int] | None

#: How long after a view file's last write its stat is not yet trusted to name
#: its content: a second write inside the file system's timestamp step leaves
#: the same size and time on a different file.
_SETTLE_NS = 2_000_000_000
#: How long past that :meth:`SimulatorView.warm_project` waits before it opens again.
_SETTLE_MARGIN_S = 0.05


def _signature(path: Path) -> tuple[_FileStat, ...]:
    """The stat of each view file under ``path``, in :data:`SCHEMAS` order."""
    stats: list[_FileStat] = []
    for name in SCHEMAS:
        try:
            stat = (path / name).stat()
        except OSError:
            stats.append(None)
        else:
            stats.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return tuple(stats)


def _schema_error(path: Path, found: object, expected: str) -> ViewSchemaError:
    return ViewSchemaError(
        f"{path} is schema {found!r}; this OSPREY reads {expected!r}: rebuild with osprey build"
    )


@dataclass(frozen=True)
class Channel:
    """One channel of the view, as ``variables.json`` states it.

    Attributes:
        address: The channel's address.
        role: The facility file's role, ``readback`` when it states none.
        pair: A setpoint's readback, itself when it names none; ``None`` on
            any other role.
        value_type: The channel's value type.
        unit: The channel's unit, or ``None``.
        description: The channel's description, or ``None``.
        writable: Whether a write to the channel is allowed.
        value_range: ``(min, max)`` from the channel's limits record, or
            ``None``.
        owner: The model wiring the address, else ``texture``.
        on: The node the channel is on, ``{device: id}`` or ``{place: id}``,
            or ``None``.
        options: An enum channel's options, or ``None``.
        shape: A waveform channel's shape, or ``None``.
        precision: A float channel's display precision, or ``None``.
        element_type: The type of a waveform channel's elements when it is
            not ``float64``, else ``None``.
    """

    address: str
    role: str
    pair: str | None
    value_type: str
    unit: str | None
    description: str | None
    writable: bool
    value_range: tuple[float, float] | None
    owner: str
    on: Mapping[str, str] | None
    options: tuple[str, ...] | None
    shape: tuple[int, ...] | None
    precision: int | None
    element_type: str | None = None

    @classmethod
    def from_entry(cls, entry: ChannelRecord) -> Channel:
        """Read one channel entry of ``variables.json``.

        Raises:
            ViewSchemaError: the entry lacks a key every channel carries.
        """
        try:
            on = entry["on"]
            return cls(
                address=str(entry["address"]),
                role=entry["role"],
                pair=entry["pair"],
                value_type=entry["value_type"],
                unit=entry["unit"],
                description=entry["description"],
                writable=bool(entry["writable"]),
                value_range=_bounds(entry["value_range"]),
                owner=entry["owner"],
                on=None if on is None else MappingProxyType(dict(on)),
                options=tuple(entry["options"]) if "options" in entry else None,
                shape=tuple(entry["shape"]) if "shape" in entry else None,
                precision=entry.get("precision"),
                element_type=entry.get("element_type"),
            )
        except KeyError as missing:
            raise ViewSchemaError(
                f"channel {entry.get('address')!r} lacks {missing}: rebuild with osprey build"
            ) from None


@dataclass(frozen=True)
class Binding:
    """One wired channel of a physics model: the address it serves and what it is.

    A wiring record is one quantity of a node, set through the channels under
    its ``inputs`` and read back through those under its ``reads``. A binding
    is one of those channels
    (:func:`~osprey_connectors.simulation.engines.wired_channels`); a model's
    records as the view states them are :attr:`Model.wiring`.

    Attributes:
        id: The id of the wiring record that names the channel.
        model: The model the record belongs to.
        address: The channel address.
        also: The further addresses that serve what ``address`` serves; empty
            when the channel's entry states none.
        direction: ``write`` for an input, ``read`` for a read.
        engine_role: One of :data:`ENGINE_ROLES`.
            A ``readback`` reads an element's setting, paired with a setpoint
            or not; the setpoint channel's ``pair`` names its readback.
        plane: ``x`` or ``y`` for a record steering or reading one transverse
            plane, else ``None``.
        refresh: One of :data:`REFRESH`.
        element: The element the record names, or ``None`` (a record naming
            slices, or none).
        record: The channel's entry, read-only: the fields of its wiring
            record, then its own (``address``, ``also``, ``unit``,
            ``default``, a read's ``calibration``).
        marks: The :data:`MARKS` the record carries; empty when it carries
            none.
    """

    id: str
    model: str
    address: str
    direction: str
    engine_role: str
    plane: str | None
    refresh: str
    element: str | None
    record: Mapping[str, object]
    marks: frozenset[str] = frozenset()
    also: tuple[str, ...] = ()

    @property
    def addresses(self) -> tuple[str, ...]:
        """Every address the record serves: ``address``, then each of ``also``."""
        return (self.address, *self.also)

    @classmethod
    def from_record(cls, model: str, record: WiringRecord) -> Binding:
        """Read one channel entry of a wiring record of ``variables.json``.

        Raises:
            ViewSchemaError: the record lacks ``engine_role``, ``plane`` or
                ``refresh``.
        """
        missing = [key for key in _DESCRIPTION_KEYS if key not in record]
        if missing:
            raise ViewSchemaError(
                f"wiring record {record.get('address')!r} of model {model!r} lacks "
                f"{', '.join(missing)}: rebuild with osprey build"
            )
        return cls(
            id=str(record.get("id")),
            model=model,
            address=str(record["address"]),
            direction=str(record.get("direction")),
            engine_role=record["engine_role"],
            plane=record["plane"],
            refresh=record["refresh"],
            element=record.get("element"),
            record=MappingProxyType(_copied(record)),
            marks=frozenset(str(mark) for mark in record.get(_MARKS_KEY) or ()),
            also=tuple(str(address) for address in record.get("also") or ()),
        )


@dataclass(frozen=True)
class Model:
    """One model of the view.

    Attributes:
        name: The model's name.
        engine: The engine the model names.
        simulated: Whether the render simulates the model.
        settings: The model's settings, read-only.
        deck: The path of the view's copy of the model's deck, or ``None``.
        bindings: The channels the model's wiring records name, in wiring
            order; empty for a ``texture`` model or one without wiring.
        wiring: The model's wiring records as the view states them,
            read-only; an engine's ``build`` takes them verbatim.
        inputs: The model's inputs, in declared order, each a read-only
            ``{address, engine}`` record: the producer channel's address and
            the engine block the consuming engine reads; empty when the model
            declares none.
    """

    name: str
    engine: str | None
    simulated: bool
    settings: Mapping[str, object]
    deck: Path | None
    bindings: tuple[Binding, ...]
    inputs: tuple[Mapping[str, object], ...] = ()
    wiring: tuple[Mapping[str, object], ...] = ()


class SimulatorView:
    """A render's simulator view, opened from its directory.

    ``addresses.json`` is read when the view opens; every other file is read
    once, on first use, and each is refused when its ``schema`` is not the
    one this OSPREY reads. :meth:`warm` reads all of it at once.

    :meth:`open`, and so :meth:`of_render`, :meth:`of_project` and
    :meth:`find`, answer one view per directory for the life of the process,
    however its path is spelled, and the view's ``path`` is the resolved
    one: a second call is given the view the first one read, for as long as the
    stat of each view file (inode, size and modification time) is the one it
    was read under. A file that changed, appeared or went drops it, and the
    call reads the directory again; so does a file written in the two seconds
    before the read, whose stat does not yet name its content. A view is read-only and safe to share
    between threads; each of its files is parsed once however many threads
    ask first. ``SimulatorView(path)`` always reads afresh.

    Attributes:
        path: The view's directory.
        render_root: The render the view sits in, when the view is at
            ``<render>/data/simulator``; else ``None``.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        parts = PurePosixPath(*self.path.parts[-len(VIEW_RELPATH.parts) :])
        self.render_root = self.path.parents[1] if parts == VIEW_RELPATH else None
        self._raw: dict[str, Mapping[str, object]] = {}
        self._documents: dict[str, Mapping[str, object]] = {}
        self._models: tuple[Model, ...] | None = None
        self._channel_records: Mapping[str, Channel] | None = None
        self._record_addresses: Mapping[str, str] | None = None
        self._envelopes: dict[tuple[str, ...], dict[str, float]] = {}
        #: Held over each first read, so that two threads asking first read once.
        self._reading = threading.RLock()
        if not (self.path / ADDRESSES_FILE).is_file():
            raise NoSimulatorView(_NO_VIEW_MESSAGE.format(path=self.path))
        self.document(ADDRESSES_FILE)

    @classmethod
    def open(cls, view_dir: Path | str) -> SimulatorView:
        """The view in ``view_dir``: the one this process holds, read when it holds none.

        Raises:
            NoSimulatorView: ``view_dir`` has no ``addresses.json``.
            ViewSchemaError: its ``addresses.json`` is not schema
                :data:`ADDRESSES_SCHEMA`.
        """
        spelled = (cls, Path(view_dir))
        path = spelled[1].resolve()
        key = (cls, path)
        with _OPENED_LOCK:
            # A spelling that names another directory than it did (a link
            # moved to a new render) leaves the old one's view to no caller.
            before = _SPELLED.get(spelled)
            _SPELLED[spelled] = key
            if before is not None and before != key and before not in _SPELLED.values():
                _OPENED.pop(before, None)
            started_ns = time.time_ns()
            signature = _signature(path)
            held = _OPENED.get(key)
            if held is not None and held[0] == signature:
                return held[1]
            _OPENED.pop(key, None)
            view = cls(path)
            newest = max((stat[2] for stat in signature if stat is not None), default=0)
            if signature == _signature(path) and newest + _SETTLE_NS < started_ns:
                _OPENED[key] = (signature, view)
            return view

    @classmethod
    def of_render(cls, render_root: Path | str) -> SimulatorView:
        """Open the view of the render rooted at ``render_root``."""
        return cls.open(Path(render_root) / VIEW_RELPATH)

    @classmethod
    def path_for_project(cls, project_dir: Path | str) -> Path:
        """Where the view of ``project_dir``'s render is, read or not.

        A deployment repo keeps its render under ``build/``, beside the
        rendered ``config.yml``; a container's project directory is the
        render itself.
        """
        from osprey_connectors.workspace import rendered_config_path

        project = Path(project_dir)
        rendered = rendered_config_path(project)
        render = rendered.parent if rendered.is_file() else project
        return render / VIEW_RELPATH

    @classmethod
    def of_project(cls, project_dir: Path | str) -> SimulatorView:
        """Open the view of ``project_dir``'s render (:meth:`path_for_project`)."""
        return cls.open(cls.path_for_project(project_dir))

    @classmethod
    def find(cls, project_dir: Path | str) -> SimulatorView | None:
        """Open the view of ``project_dir``'s render, or ``None`` when it has none.

        Raises:
            ViewSchemaError: the view is there but from another schema.
        """
        try:
            return cls.of_project(project_dir)
        except NoSimulatorView:
            return None

    # A file of the view reaches a reader only through ``_parsed``, which
    # refuses one whose ``schema`` is not a schema this OSPREY reads, and
    # ``osprey build`` writes each file of a schema to that schema's shape: the
    # overloads below state that shape, the records of
    # :mod:`osprey_connectors.simulation.records`, for each file by name. The
    # facility schema leaves a scenario's ``archiver`` events free-form; the
    # build checks each one with ``osprey_facility.scenarios.check_scenario_events``
    # before it writes ``scenarios.json``, and ``ArchiverEvent`` states what
    # that check guarantees.
    @overload
    def document(self, name: Literal["simulated_models.json"]) -> SimulatedModelsDocument: ...
    @overload
    def document(self, name: Literal["addresses.json"]) -> AddressesDocument: ...
    @overload
    def document(self, name: Literal["variables.json"]) -> VariablesDocument: ...
    @overload
    def document(self, name: Literal["behaviours.json"]) -> BehavioursDocument: ...
    @overload
    def document(self, name: Literal["scenarios.json"]) -> ScenariosDocument: ...
    @overload
    def document(self, name: str) -> Mapping[str, object]: ...
    def document(self, name: str) -> Mapping[str, object]:
        """One view file, parsed once and read-only.

        Args:
            name: The file's name, one of :data:`SCHEMAS`.

        Returns:
            The file's document, typed by its record in
            :mod:`osprey_connectors.simulation.records` when ``name`` is one of
            the view's file-name constants.

        Raises:
            ViewSchemaError: the file's ``schema`` is absent or neither
                ``SCHEMAS[name]`` nor an older one this OSPREY still reads.
        """
        if name not in self._documents:
            with self._reading:
                if name not in self._documents:
                    document = self._parsed(name)
                    if name == VARIABLES_FILE:
                        self._check_started_by()
                    elif name == BEHAVIOURS_FILE:
                        retired = retired_behaviours_spelling(document)
                        if retired is not None:
                            raise ViewSchemaError(
                                f"{self.path / BEHAVIOURS_FILE}: {retired}: rebuild with osprey build"
                            )
                        self._check_responds(document)
                        self._check_momentary(document)
                        self._check_start_array(document)
                        self._check_frame_arrays(document)
                    self._documents[name] = _freeze(document)
        return self._documents[name]

    def _command_refusal(self, address: object) -> str | None:
        """Why ``address`` cannot be a command a channel names; ``None`` when it can.

        A command is a setpoint channel of the view, named by the address it is
        served as.
        """
        channel = self._channels().get(address) if isinstance(address, str) else None
        if channel is None or channel.role != SETPOINT:
            return f"{address!r} is not a setpoint of the view"
        served_as = self.record_address(channel.address)
        if served_as != channel.address:
            return f"{address!r} is served as {served_as!r}; name that address"
        return None

    def _check_started_by(self) -> None:
        """Refuse a channel whose ``started_by`` names no setpoint of the view, or that a physics model serves."""
        started = [
            entry for entry in self._parsed(VARIABLES_FILE)["channels"] if "started_by" in entry
        ]
        if not started:
            return
        physics = {model.name for model in self.physics_models()}
        for entry in started:
            address = entry.get("address")
            owner = entry.get("owner")
            if entry.get("role") != SETPOINT:
                refusal: str | None = "it is not a setpoint"
            elif owner in physics:
                refusal = f"model {owner!r} serves it, not the behaviour model"
            else:
                refusal = self._command_refusal(entry["started_by"])
            if refusal is not None:
                raise ViewSchemaError(
                    f"{self.path / VARIABLES_FILE}: channel {address!r} states `started_by` "
                    f"{entry['started_by']!r}, but {refusal}: rebuild with osprey build"
                )

    def _followed(self) -> frozenset[str]:
        """The readbacks a setpoint's write moves, each by the address it is served as."""
        return frozenset(
            self.record_address(channel.pair)
            for channel in self._channels().values()
            if channel.role == SETPOINT
            and channel.pair is not None
            and self.record_address(channel.pair) != self.record_address(channel.address)
        )

    def _check_responds(self, document: Mapping[str, object]) -> None:
        """Refuse a seed whose ``responds`` lacks a part, times nothing, or follows no command."""
        seeds = document.get("behaviours")
        if not isinstance(seeds, Mapping):
            return
        followed: frozenset[str] | None = None
        for address, seed in seeds.items():
            if not isinstance(seed, Mapping) or "responds" not in seed:
                continue
            responds = seed["responds"]
            refusal: str | None
            if not isinstance(responds, Mapping) or any(
                key not in responds for key in ("to", "for_s", "value")
            ):
                refusal = "it is not {to, for_s, value}"
            elif (
                not isinstance(responds["for_s"], int | float)
                or isinstance(responds["for_s"], bool)
                or not responds["for_s"] > 0
            ):
                refusal = f"for_s {responds['for_s']!r} is not a number above zero"
            else:
                refusal = self._command_refusal(responds["to"])
            if refusal is None:
                if followed is None:
                    followed = self._followed()
                if self.record_address(address) in followed:
                    refusal = "a setpoint's write moves it"
            if refusal is not None:
                raise ViewSchemaError(
                    f"{self.path / BEHAVIOURS_FILE}: the behaviour of {address!r} states `responds`, "
                    f"but {refusal}: rebuild with osprey build"
                )

    def _check_momentary(self, document: Mapping[str, object]) -> None:
        """Refuse a seed whose ``momentary`` is not ``{for_s}``, times nothing, or is on no setpoint."""
        seeds = document.get("behaviours")
        if not isinstance(seeds, Mapping):
            return
        for address, seed in seeds.items():
            if not isinstance(seed, Mapping) or "momentary" not in seed:
                continue
            momentary = seed["momentary"]
            refusal: str | None
            if not isinstance(momentary, Mapping) or "for_s" not in momentary:
                refusal = "it is not {for_s}"
            elif (
                not isinstance(momentary["for_s"], int | float)
                or isinstance(momentary["for_s"], bool)
                or not momentary["for_s"] > 0
            ):
                refusal = f"for_s {momentary['for_s']!r} is not a number above zero"
            else:
                refusal = self._command_refusal(address)
            if refusal is not None:
                raise ViewSchemaError(
                    f"{self.path / BEHAVIOURS_FILE}: the behaviour of {address!r} states `momentary`, "
                    f"but {refusal}: rebuild with osprey build"
                )

    def _check_start_array(self, document: Mapping[str, object]) -> None:
        """Refuse a behaviour whose ``start_array`` sits beside a ``start`` or names no array of the view."""
        seeds = document.get("behaviours")
        if not isinstance(seeds, Mapping):
            return
        for address, seed in seeds.items():
            if not isinstance(seed, Mapping) or "start_array" not in seed:
                continue
            named = seed["start_array"]
            refusal = "it states `start` too" if "start" in seed else self._array_refusal(named)
            if refusal is not None:
                raise ViewSchemaError(
                    f"{self.path / BEHAVIOURS_FILE}: the behaviour of {address!r} states `start_array`, "
                    f"but {refusal}: rebuild with osprey build"
                )

    def _array_refusal(self, named: object) -> str | None:
        """Why ``named`` is no array file of the view; ``None`` when it is one."""
        if (
            not isinstance(named, str)
            or PurePosixPath(named).parent != PurePosixPath(ARRAYS_DIR)
            or PurePosixPath(named).name in ("", ".", "..")
        ):
            return f"{named!r} is no file of the view's {ARRAYS_DIR}/"
        if not (self.path / named).is_file():
            return f"the view holds no {named}"
        return None

    def _check_frame_arrays(self, document: Mapping[str, object]) -> None:
        """Refuse a behaviour whose ``frame`` names a background that is no array of the view."""
        seeds = document.get("behaviours")
        if not isinstance(seeds, Mapping):
            return
        for address, seed in seeds.items():
            frame = seed.get("frame") if isinstance(seed, Mapping) else None
            background = frame.get("background") if isinstance(frame, Mapping) else None
            if not isinstance(background, Mapping):
                continue
            alternatives = background.get("alternatives") or ()
            for stated in (background, *alternatives):
                refusal = (
                    self._array_refusal(stated.get("array"))
                    if isinstance(stated, Mapping)
                    else f"{stated!r} is no background"
                )
                if refusal is not None:
                    raise ViewSchemaError(
                        f"{self.path / BEHAVIOURS_FILE}: the behaviour of {address!r} states `frame`, "
                        f"but {refusal}: rebuild with osprey build"
                    )

    def start_array_file(self, address: str) -> Path | None:
        """The NumPy array file the channel at ``address`` starts from.

        Returns:
            The file, under the view's :data:`ARRAYS_DIR`, or ``None`` when
            the channel has no behaviour or its behaviour states no
            ``start_array``.
        """
        named = (self.behaviour(address) or {}).get("start_array")
        return None if named is None else self.path / named

    @classmethod
    def warm_project(cls, project_dir: Path | str) -> SimulatorView | None:
        """The view of ``project_dir``'s render, read whole and held; ``None`` when it has none.

        The call a process that answers requests from the view makes once as
        it starts. :meth:`open` does not hold a view whose files were written
        in the last two seconds, and warming a view no later caller is given
        would be thrown away; so a view just built is waited for, once, and
        opened again before it is read. The wait is two seconds at most. A
        view still being rewritten after that, or dated ahead of this host's
        clock, is warmed as it is, and the next caller reads it again.

        Raises:
            ViewSchemaError: as :meth:`find` and :meth:`warm` raise it.
            OSError: as :meth:`warm` raises it.
        """
        view = cls.find(project_dir)
        if view is None:
            return None
        if cls.find(project_dir) is not view:
            newest = max((stat[2] for stat in _signature(view.path) if stat is not None), default=0)
            unsettled_ns = newest + _SETTLE_NS - time.time_ns()
            # Never longer than the settle time: a file dated ahead of this
            # host's clock would otherwise be waited for until the clock
            # reaches it.
            time.sleep(min(max(unsettled_ns, 0), _SETTLE_NS) / 1e9 + _SETTLE_MARGIN_S)
            view = cls.find(project_dir)
            if view is None:
                return None
        view.warm()
        return view

    def warm(self) -> None:
        """Read now everything the view otherwise reads on first use.

        Each file of the view that is there, the models, the channel records
        and the served addresses of the further ones. A second call reads
        nothing. :meth:`warm_project` is the call a starting process makes.

        Raises:
            ViewSchemaError: as :meth:`document` raises it.
            OSError: a file went while it was read, or ``variables.json`` is
                not there.
        """
        for name in SCHEMAS:
            if name in self._documents or (self.path / name).is_file():
                self.document(name)
        self.models()
        self._channels()
        self.record_address("")

    @overload
    def _parsed(self, name: Literal["variables.json"]) -> VariablesDocument: ...
    @overload
    def _parsed(self, name: str) -> Mapping[str, object]: ...
    def _parsed(self, name: str) -> Mapping[str, object]:
        """One view file as parsed, not frozen; refused when its ``schema`` is not read here."""
        if name not in self._raw:
            with self._reading:
                if name not in self._raw:
                    path = self.path / name
                    retired = _RETIRED_FILES.get(name)
                    if (
                        retired is not None
                        and not path.is_file()
                        and (self.path / retired).is_file()
                    ):
                        raise ViewSchemaError(
                            f"{self.path}: the view holds {retired}, which is "
                            f"now {name}: rebuild with osprey build"
                        )
                    parsed: object = json.loads(path.read_text(encoding="utf-8"))
                    expected = SCHEMAS[name]
                    if not isinstance(parsed, dict):
                        raise _schema_error(path, None, expected)
                    found = parsed.get("schema")
                    if found != expected and found not in _ALSO_READ.get(name, ()):
                        raise _schema_error(path, found, expected)
                    self._raw[name] = parsed
        return self._raw[name]

    @property
    def code(self) -> str:
        """The facility's identity code."""
        return str(self.document(VARIABLES_FILE)["code"])

    def models(self) -> tuple[Model, ...]:
        """Every model of the facility file, sorted by name."""
        if self._models is None:
            with self._reading:
                if self._models is None:
                    entries = self._parsed(VARIABLES_FILE)["models"]
                    self._models = tuple(self._model(entry) for entry in entries)
        return self._models

    def _model(self, entry: ModelEntry) -> Model:
        name = str(entry["name"])
        if "served" in entry:
            raise ViewSchemaError(
                f"{self.path / VARIABLES_FILE}: model {name!r} states `served`, which is now "
                "`simulated`: rebuild with osprey build"
            )
        engine = entry.get("engine")
        deck = entry.get("deck")
        wiring = entry.get("wiring") or ()
        try:
            channels = wired_channels(wiring)
        except ValueError as refused:
            raise ViewSchemaError(f"{self.path}: model {name}: {refused}") from refused
        return Model(
            name=name,
            engine=engine,
            simulated=bool(entry.get("simulated")),
            settings=MappingProxyType(_copied(entry.get("settings") or {})),
            deck=self.path / deck if deck else None,
            bindings=()
            if engine == _TEXTURE
            else tuple(
                Binding.from_record(name, cast("WiringRecord", channel))
                for channel in channels
                if not channel.get("mixed")
            ),
            inputs=tuple(_freeze(record) for record in entry.get("inputs") or ()),
            # Read-only at the top; nested lists stay lists, as the engines read them.
            wiring=tuple(MappingProxyType(_copied(record)) for record in wiring),
        )

    def model(self, name: str) -> Model:
        """The model named ``name``.

        Raises:
            KeyError: the view has no such model.
        """
        for model in self.models():
            if model.name == name:
                return model
        raise KeyError(f"the simulator view has no model {name!r}")

    def simulated(self) -> tuple[str, ...]:
        """The names of the models the render simulates, in ``simulated_models.json`` order."""
        return tuple(str(name) for name in self.document(SIMULATED_MODELS_FILE)["models"])

    def physics_models(self) -> tuple[Model, ...]:
        """The simulated models whose engine is not ``texture``, sorted by name."""
        return tuple(
            model for model in self.models() if model.simulated and model.engine != _TEXTURE
        )

    def channels(self) -> tuple[str, ...]:
        """Every channel address of the facility file, sorted."""
        return tuple(str(address) for address in self.document(ADDRESSES_FILE)["channels"])

    def status_addresses(self) -> Mapping[str, str]:
        """Each simulated model's status address, ``<code>:SIM:<model>:STATUS``."""
        listed = set(self.document(ADDRESSES_FILE)["status"])
        return MappingProxyType(
            {
                model.name: address
                for model in self.physics_models()
                if (address := f"{self.code}:SIM:{model.name}:{STATUS_SIGNAL}") in listed
            }
        )

    def server_health_by_model(self) -> Mapping[str, Mapping[str, str]]:
        """Each listed model's server health addresses by signal, ``{model: {signal: address}}``.

        An address is ``<code>:SIM:<model>:<signal>`` with ``<signal>`` one of
        :data:`SERVER_HEALTH_SIGNALS`; each model's signals keep the list's order.
        The list is ``server_health``, optional under :data:`ADDRESSES_SCHEMA`:
        a view from a build that wrote none yields an empty mapping. Unlike the
        status addresses, it lists the ``texture`` model too.

        Raises:
            ViewSchemaError: a listed entry is not such an address, or the
                document lists ``ioc_health``, the key's retired name.
        """
        document = self.document(ADDRESSES_FILE)
        if "ioc_health" in document:
            raise ViewSchemaError(
                f"{self.path / ADDRESSES_FILE} lists `ioc_health`, which is now "
                "`server_health`: rebuild with osprey build"
            )
        listed = document.get("server_health", ())
        if not listed:
            return MappingProxyType({})
        prefix = f"{self.code}:SIM:"
        by_model: dict[str, dict[str, str]] = {}
        for address in listed:
            model, _, signal = str(address).removeprefix(prefix).rpartition(":")
            if (
                not model
                or not str(address).startswith(prefix)
                or signal not in SERVER_HEALTH_SIGNALS
            ):
                raise ViewSchemaError(
                    f"{self.path / ADDRESSES_FILE} lists {address!r} under server_health, "
                    f"which is not {prefix}<model>:<signal> with <signal> one of "
                    f"{', '.join(SERVER_HEALTH_SIGNALS)}: rebuild with osprey build"
                )
            by_model.setdefault(model, {})[signal] = str(address)
        return MappingProxyType(
            {model: MappingProxyType(signals) for model, signals in by_model.items()}
        )

    def _channels(self) -> Mapping[str, Channel]:
        if self._channel_records is None:
            with self._reading:
                if self._channel_records is None:
                    entries = self._parsed(VARIABLES_FILE)["channels"]
                    self._channel_records = MappingProxyType(
                        {
                            channel.address: channel
                            for channel in (Channel.from_entry(entry) for entry in entries)
                        }
                    )
        return self._channel_records

    def channel(self, address: str) -> Channel:
        """The channel at ``address``.

        Raises:
            KeyError: the view has no channel at ``address``.
        """
        return self._channels()[address]

    def bindings(
        self,
        *,
        model: str | None = None,
        engine_role: str | None = None,
        plane: str | None = None,
        node: str | None = None,
        served_only: bool = True,
    ) -> tuple[Binding, ...]:
        """The physics models' wiring records, model by name, then in wiring order.

        Args:
            model: Only this model's records.
            engine_role: Only records of this engine role.
            plane: Only records of this plane.
            node: Only records whose channel is on this node (a value of the
                channel's ``on``).
            served_only: Only the simulated models' records.
        """
        channels = self._channels()
        return tuple(
            binding
            for binding in self._all_bindings(served_only)
            if (model is None or binding.model == model)
            and (engine_role is None or binding.engine_role == engine_role)
            and (plane is None or binding.plane == plane)
            and (node is None or node in _on_nodes(channels.get(binding.address)))
        )

    def _all_bindings(self, served_only: bool) -> Iterator[Binding]:
        for model in self.models():
            if model.engine == _TEXTURE or (served_only and not model.simulated):
                continue
            yield from model.bindings

    def binding(self, address: str) -> Binding | None:
        """The simulated model's wiring record of ``address``, or ``None``."""
        for binding in self._all_bindings(served_only=True):
            if binding.address == address:
                return binding
        return None

    def record_address(self, address: str) -> str:
        """The address ``address`` is served as.

        Args:
            address: A channel address.

        Returns:
            The ``address`` of the simulated model's wiring record that
            names ``address`` under ``also``; ``address`` itself for any other
            channel.
        """
        if self._record_addresses is None:
            self._record_addresses = MappingProxyType(
                {
                    further: binding.address
                    for binding in self._all_bindings(served_only=True)
                    for further in binding.also
                }
            )
        return self._record_addresses.get(address, address)

    def behaviour(self, address: str) -> BehaviourRecord | None:
        """The seed record of the channel at ``address``, or ``None``."""
        return self.document(BEHAVIOURS_FILE)["behaviours"].get(address)

    def scenarios(self) -> tuple[ScenarioRecord, ...]:
        """Every scenario of ``scenarios.json``, sorted by name.

        Raises:
            ViewSchemaError: A scenario's ``still`` is not a list of addresses,
                or a scenario states ``faults`` or ``stopped_servers``, which
                an OSPREY from before schema 4 or 5 writes.
        """
        scenarios = tuple(self.document(SCENARIOS_FILE)["scenarios"])
        for scenario in scenarios:
            if "faults" in scenario:
                raise ViewSchemaError(
                    f"{self.path / SCENARIOS_FILE}: scenario {scenario.get('name')!r} states "
                    "`faults`, which this OSPREY does not read; errors are stated under "
                    "`errors`: run osprey build"
                )
            if "stopped_servers" in scenario:
                raise ViewSchemaError(
                    f"{self.path / SCENARIOS_FILE}: scenario {scenario.get('name')!r} states "
                    "`stopped_servers`, which this OSPREY does not read; a channel that gives "
                    "no answer is `unreachable` under `channel_faults`: run osprey build"
                )
            still = scenario.get("still")
            if still is not None and not (
                isinstance(still, tuple) and all(isinstance(address, str) for address in still)
            ):
                raise ViewSchemaError(
                    f"{self.path / SCENARIOS_FILE}: scenario {scenario.get('name')!r} states "
                    f"`still` as {still!r}, not a list of addresses: run osprey build"
                )
        return scenarios

    def motion_envelope(self, address: str, active: Sequence[str] = ()) -> float:
        """The band ``address``'s served motion keeps it within around its held value.

        Args:
            address: A channel address.
            active: The active scenario names, in order; ``nominal`` always
                counts, as the composite counts it.

        Returns:
            The channel's envelope under ``active``
            (:func:`osprey_connectors.simulation.envelope.active_envelopes`);
            0.0 for a channel that declares no motion.
        """
        from osprey_connectors.simulation.envelope import active_envelopes
        from osprey_connectors.simulation.state import resolve_active_scenarios

        address = self.record_address(address)
        key = tuple(resolve_active_scenarios(active))
        if key not in self._envelopes:
            self._envelopes[key] = active_envelopes(
                self.document(BEHAVIOURS_FILE)["behaviours"],
                {str(scenario["name"]): scenario for scenario in self.scenarios()},
                key,
                {
                    str(address): channel["default"]
                    for model in self.models()
                    for channel in wired_channels(model.wiring)
                    if channel.get("default") is not None
                    for address in (channel["address"], *(channel.get("also") or ()))
                },
            )
        return self._envelopes[key].get(address, 0.0)

    def scenario_dir(self, name: str) -> Path:
        """The view's copy of a scenario's attached files, ``scenarios/<name>/``."""
        return self.path / SCENARIOS_DIR / name


#: The view :meth:`SimulatorView.open` last read for each directory, by its
#: resolved path, with the stat signature it was read under.
_OPENED: dict[tuple[type, Path], tuple[tuple[_FileStat, ...], SimulatorView]] = {}
#: The resolved directory each path :meth:`SimulatorView.open` was given last named.
_SPELLED: dict[tuple[type, Path], tuple[type, Path]] = {}
_OPENED_LOCK = threading.Lock()


def _bounds(value_range: Sequence[float] | None) -> tuple[float, float] | None:
    """A channel entry's ``value_range`` as ``(min, max)``; the build writes both or ``None``."""
    if value_range is None:
        return None
    low, high = value_range
    return low, high


def _on_nodes(channel: Channel | None) -> tuple[str, ...]:
    if channel is None or channel.on is None:
        return ()
    return tuple(str(node) for node in channel.on.values())
