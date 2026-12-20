"""The shapes of the records a simulator view's documents carry.

``osprey build`` validates the facility's YAML and writes the simulator view
from it; :class:`~osprey_connectors.simulation.view.SimulatorView` refuses a
view file of another schema. A record read from a view of the schema this
OSPREY reads therefore has the shape stated here, and the reader states it
where it takes a document's top-level fields. A number is typed ``float``,
which admits the ``int`` a JSON number may parse to.

A view document is frozen as the reader serves it: its lists are tuples and
its mappings read-only, so a list is typed as a ``Sequence`` and a mapping as a
``Mapping``.

The module imports only the standard library. Its types are public so that
code outside the simulation package can name the records it passes in; they
exist only for the type checker, and nothing checks a record against them at
runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NotRequired, Required, TypedDict

__all__ = [
    "AddressesDocument",
    "AlarmLimitsRecord",
    "ArchiverEvent",
    "ChannelRecord",
    "CouplingTerm",
    "DriveRecord",
    "GateRecord",
    "LinearTerm",
    "ModelEntry",
    "MomentaryRecord",
    "NoiseRecord",
    "PulseRecord",
    "ResolvedCoupling",
    "RespondsRecord",
    "ScenarioRecord",
    "ScenariosDocument",
    "SeedRecord",
    "SeedsDocument",
    "ServedModelsDocument",
    "StreamRecord",
    "TopoffRecord",
    "VariablesDocument",
    "WiringRecord",
]


class NoiseRecord(TypedDict, total=False):
    """A ``noise`` record: one term, a sigma in the channel's unit or a fraction of the reading."""

    absolute: float
    relative: float


class _WanderRecord(TypedDict):
    """A seed's ``drift`` or a coupling's ``gain_wander``: a bounded slow wander."""

    amplitude: float
    period_s: float


class DriveRecord(TypedDict):
    """A scenario driver's ``drive``, the shared latent signal its couplings read."""

    kind: str
    amplitude: float
    period_s: float


class CouplingTerm(TypedDict):
    """One term of a scenario's ``couple`` block."""

    driver: str
    gain: float
    gain_wander: NotRequired[_WanderRecord]


class ResolvedCoupling(CouplingTerm):
    """A coupling term with its driver's ``drive``."""

    drive: DriveRecord


class TopoffRecord(TypedDict):
    """A ``topoff`` seed: a stored current that decays and refills."""

    ceiling: float
    lifetime_h: float
    period_s: float


class _LifetimeRecord(TypedDict):
    """A ``topoff_lifetime`` seed: the channel whose ``topoff`` lifetime it holds."""

    of: str


class PulseRecord(TypedDict):
    """A ``pulse`` seed: the driver and enable channels a pulsed waveform reads."""

    driver: str
    enable: str


class StreamRecord(TypedDict):
    """A ``stream`` seed: the posts per second of a waveform, and the channel that switches them."""

    rate_hz: float
    enable: NotRequired[str]


class FrameAlternative(TypedDict):
    """A background of a ``frame`` seed used while a channel reads a label."""

    array: str
    used_while: Mapping[str, object]


class FrameBackground(TypedDict):
    """The background of a ``frame`` seed: an array file under the view, and its alternatives."""

    array: str
    alternatives: NotRequired[Sequence[FrameAlternative]]


class FrameChannels(TypedDict):
    """Two channels of a ``frame`` seed's spot, one along x and one along y."""

    x: str
    y: str


class FrameNumbers(TypedDict):
    """Two numbers of a ``frame`` seed's spot, one along x and one along y."""

    x: float
    y: float


class FrameFlip(TypedDict, total=False):
    """Whether x runs against the columns and y against the rows of a ``frame``."""

    x: bool
    y: bool


class FrameSpot(TypedDict):
    """The spot of a ``frame`` seed: the channels it reads and how lengths lie on the pixels."""

    shown_while: NotRequired[Mapping[str, object]]
    centre: FrameChannels
    size: FrameChannels
    intensity: str
    counts_per_unit: float
    length_per_pixel: FrameNumbers
    centre_pixel: NotRequired[FrameNumbers]
    flip: NotRequired[FrameFlip]


class FrameRecord(TypedDict, total=False):
    """A ``frame`` seed: what the array of each post of a waveform is computed from."""

    background: FrameBackground
    spot: FrameSpot
    noise: float
    ceiling: int


class LinearTerm(TypedDict):
    """One input of a ``linear`` seed stated as a record."""

    coefficient: float


class GateRecord(TypedDict):
    """A ``gate`` seed: its inputs' blocking labels and the gated value."""

    inputs: Mapping[str, object]
    gated: float | str


class RespondsRecord(TypedDict):
    """A ``responds`` seed: the value a channel reads for ``for_s`` seconds after each write to ``to``."""

    to: str
    for_s: float
    value: str | int


class MomentaryRecord(TypedDict):
    """A ``momentary`` seed: the seconds a command reads a written value before its nominal."""

    for_s: float


class AlarmLimitsRecord(TypedDict, total=False):
    """An ``alarm_limits`` seed: the ``[low, high]`` of each band, a null side open."""

    warning: Sequence[float | None]
    alarm: Sequence[float | None]


class SeedRecord(TypedDict, total=False):
    """One channel's seed in ``seeds.json``.

    A waveform's start value is ``nominal``, a list, or ``nominal_array``, the
    path under the view of a NumPy array file; a seed states at most one.
    ``stream`` is on a waveform that is posted at a rate, and ``counts`` on the
    int channel that counts the posts of the waveform it names. ``frame`` is on
    a streamed waveform whose array is computed at each post.
    """

    nominal: object
    nominal_array: str
    noise: NoiseRecord
    drift: _WanderRecord
    clamp: Sequence[float | None]
    alarm_limits: AlarmLimitsRecord
    linear: Mapping[str, float | LinearTerm]
    gate: GateRecord
    pulse: PulseRecord
    stream: StreamRecord
    frame: FrameRecord
    counts: str
    topoff: TopoffRecord
    topoff_lifetime: _LifetimeRecord
    responds: RespondsRecord
    momentary: MomentaryRecord


class ChannelRecord(TypedDict):
    """One channel entry of ``variables.json``.

    ``value_range`` is ``[min, max]`` when the channel's limits record states
    both, else ``None``. ``started_by`` names the command whose write moves a
    setpoint's readback to the setpoint's held value; only a setpoint the
    texture serves states it. ``element_type`` is the type of a waveform's
    elements, stated unless it is ``float64``.
    """

    address: str
    role: str
    pair: str | None
    value_type: str
    unit: str | None
    description: str | None
    writable: bool
    value_range: Sequence[float] | None
    owner: str
    on: Mapping[str, str] | None
    options: NotRequired[Sequence[str]]
    shape: NotRequired[Sequence[int]]
    precision: NotRequired[int]
    started_by: NotRequired[str]
    element_type: NotRequired[str]


class WiringRecord(TypedDict, total=False):
    """One wiring record of a model in ``variables.json``."""

    id: str
    address: Required[str]
    also: Sequence[str]
    element: str
    direction: str
    default: object
    engine_role: str
    plane: str | None
    refresh: str
    marks: Sequence[str]


class ModelEntry(TypedDict):
    """One model entry of ``variables.json``."""

    name: str
    engine: str | None
    served: bool
    settings: Mapping[str, object]
    deck: str | None
    wiring: Sequence[WiringRecord]
    inputs: NotRequired[Sequence[Mapping[str, object]]]


class _When(TypedDict):
    """A calendar placement, ``{days_ago, time}``, read in the facility timezone.

    ``days_ago`` is an ``int`` of 0 or more, never a ``bool``; ``time`` is an
    ``HH:MM[:SS]`` time of day without a timezone offset.
    """

    days_ago: int
    time: str


class ArchiverEvent(TypedDict, total=False):
    """One event of a scenario's ``archiver`` entry.

    The facility schema leaves a scenario's ``archiver`` block free-form;
    ``osprey build`` checks each event with
    :func:`osprey_facility.scenarios.check_scenario_events` and writes it to
    ``scenarios.json`` as stated, so an event of the view has this shape:

    * ``shape`` is one of the five shapes, and the event states exactly one
      position key: ``at`` (a window fraction from 0 to 1), ``at_offset``
      (seconds from the activation anchor), ``at_time`` (an ``HH:MM[:SS]``
      time of day) or ``at_when``.
    * A ``step`` or ``ramp`` states ``to``; a ``spike`` ``amplitude`` and
      ``width``; a ``burst`` ``amplitude`` and ``decay_s``, and ``tail_share``
      with ``tail_decay_s`` or neither; a ``loss`` ``amount``.
    * A ``ramp`` placed by ``at`` states ``until``, one placed by ``at_offset``
      ``until_offset``; a ``step`` may state the end its position pairs with
      (``until``, ``until_offset``, ``until_when``), but not on an ``at_time``
      step. ``until`` is a fraction from 0 to 1.
    * Every key read as a number is an ``int`` or a ``float``, never a
      ``bool``; ``width``, ``decay_s``, ``tail_decay_s`` and ``amount`` are
      above 0 and ``tail_share`` lies between 0 and 1.
    * ``to`` is whatever the channel's value type coerces: a number on a
      ``float`` or ``int`` channel; a label, an option index or a ``bool`` on a
      ``bool`` or ``enum`` channel; a string on a ``string`` channel; on a
      ``waveform`` channel a list of numbers, nested to the channel's
      ``shape``. A shape other than ``step`` is on a ``float`` channel only.
    """

    shape: Required[Literal["step", "ramp", "spike", "burst", "loss"]]
    at: float
    at_offset: float
    at_when: _When
    at_time: str
    until: float
    until_offset: float
    until_when: _When
    to: float | str | Sequence[object]
    amplitude: float
    width: float
    decay_s: float
    tail_share: float
    tail_decay_s: float
    amount: float


class _ArchiverEntry(TypedDict):
    """One entry of a scenario's ``archiver`` block: a channel and its events."""

    channel: str
    events: NotRequired[Sequence[ArchiverEvent]]


class _FaultRecord(TypedDict):
    """One model's fault in a scenario's ``faults`` block."""

    writes: Mapping[str, object]
    inactive: NotRequired[str]


class ScenarioRecord(TypedDict, total=False):
    """One scenario of ``scenarios.json``."""

    name: Required[str]
    description: str
    overrides: Mapping[str, object]
    archiver: Sequence[_ArchiverEntry]
    logbook: Sequence[Mapping[str, object]]
    sessions: object
    drivers: Mapping[str, DriveRecord]
    couple: Mapping[str, Sequence[CouplingTerm]]
    noise: Mapping[str, NoiseRecord]
    channel_faults: Mapping[str, str]
    stopped_servers: Sequence[str]
    still: Sequence[str]
    faults: Mapping[str, _FaultRecord]


class ServedModelsDocument(TypedDict):
    """``served_models.json``: the models the render serves, in serving order."""

    schema: str
    models: Sequence[str]


class AddressesDocument(TypedDict):
    """``addresses.json``: every channel address, sorted, and the simulator's own addresses.

    ``status`` lists each served physics model's status address and
    ``server_health`` each served model's server health addresses.
    ``ioc_health`` is the key that list was first written under, read when a
    document has no ``server_health``; a build that wrote neither lists none.
    """

    schema: str
    channels: Sequence[str]
    status: Sequence[str]
    server_health: NotRequired[Sequence[str]]
    ioc_health: NotRequired[Sequence[str]]


class VariablesDocument(TypedDict):
    """``variables.json``: the facility's code, its models sorted by name, its channels sorted."""

    schema: str
    code: str
    models: Sequence[ModelEntry]
    channels: Sequence[ChannelRecord]


class SeedsDocument(TypedDict):
    """``seeds.json``: each seeded channel's seed, by address."""

    schema: str
    seeds: Mapping[str, SeedRecord]


class ScenariosDocument(TypedDict):
    """``scenarios.json``: every scenario, sorted by name."""

    schema: str
    scenarios: Sequence[ScenarioRecord]
