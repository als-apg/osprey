"""The pyat engine's turn-by-turn vocabulary: its settings block, signals and inputs.

A pyat model whose ``pyat`` settings carry the :data:`BLOCK_KEY` block is a
*turn-by-turn ring*; :func:`is_turn_by_turn` is the one test of that, and a
ring without the block is the ring it always was. The block states, every key
but ``injection_element`` defaulted:

* ``injection_element`` -- the deck element a shot is launched at; on a line
  the deck's first, for a bunch launched further on would wrap around from the
  line's end to the elements upstream;
* ``turns`` and ``trigger_sample`` -- a shot tracks ``turns`` turns, and every
  turn array holds ``trigger_sample + turns`` samples, injected turn 1 at index
  ``trigger_sample``. A line, which is a model stating ``solve: single_pass``,
  tracks one turn and takes no other number: a second one would send the bunch
  through again from the line's end;
* ``samples`` -- the samples of every turn array where the record is longer
  than that, a whole number of ``trigger_sample + turns`` or more. The samples
  after the last tracked turn read the beam as that turn left it, or no beam
  on a ``single_pass`` model, whose bunch has left the line;
* ``particles`` -- the particles of one tracked bunch;
* ``processes`` -- the processes a shot's particles are tracked on, 1 unless
  stated;
* ``launch`` -- the launch offsets, a map of ``x px y py delta ct``;
* ``emittance_x``, ``emittance_y``, ``sigma_delta``, ``sigma_z`` -- the
  bunch's size;
* ``twiss`` -- the optics the bunch arrives with, a map of ``beta``, ``alpha``
  and ``dispersion``; a key left out is the ring's own at the injection;
* ``mismatch`` -- a factor on those beta functions, a map of ``x`` and ``y``;
* ``jitter`` -- the shot-to-shot centroid jitter, a map of ``x px y py delta
  ct``;
* ``aperture`` -- the ring's aperture, written on every element with a length:
  its ``shape`` (``elliptical``, the default, or ``rectangular``) and its
  half-axes ``x`` and ``y``, either of which a rectangle may state as a
  ``[low, high]`` pair of limits instead; none when unstated;
* ``apertures`` -- the apertures of single elements, a list read in order.
  Each item states an aperture as ``aperture`` does and selects its elements
  by exactly one of ``class`` (a pyAT element class; its elements with a
  length), ``element`` (a deck element name; every element so named) and ``s``
  (a ``[from, to]`` range in metres from the deck's first element; the
  elements with a length whose midpoint lies in it). An element takes the
  last item that selects it, and the ring's aperture where none does;
* ``pickup`` -- the button pickup of every monitor of the ring, in
  :mod:`~osprey.simulation.engines.pyat_pickup`'s words: a ``round`` pipe's
  radius, button angles and button width, or a ``table`` of button responses,
  with the buttons each plane adds and subtracts. None when unstated: a
  monitor then reads the beam position as it is;
* ``pickups`` -- the pickups of single monitors, a list read in order. Each
  item states a pickup as ``pickup`` does and names its monitors' deck
  elements under ``elements``. A monitor takes the last item that names it,
  and the ring's pickup where none does. A table's path is relative to the
  directory of the model's deck, and a served view carries the table beside
  its copy of the deck (:func:`served_settings`);
* ``levels`` -- the known signal levels of single monitors, a list. Each item
  names its monitors' deck elements under ``elements`` and states ``sum``, the
  base value of the monitor's sum gain, ``buttons``, the base value of its
  button gains (one number for every button, or one per button of the
  monitor's pickup), or both. A level is part of the model: it is there under
  every scenario, and an error on the same monitor multiplies it. 1 when
  unstated;
* ``sum_per_charge``, ``sum_per_stored``, ``sum_floor``, ``position_noise``,
  ``sum_noise``, ``floor_noise``, ``tone_period``, ``tone_amplitude`` -- the
  monitor readout, in :class:`~osprey.simulation.engines.pyat_turn_readout.TurnReadout`'s
  words;
* ``position_scale`` -- the units of a position array per metre, 1 unless
  stated: the last factor on every sample, after noise, floor and errors, all
  of which stay in metres.

A wiring record's engine block names one of :data:`SIGNALS` by ``signal``.
Such a record is served as the engine holds it -- a turn array's positions in
metres times ``position_scale``, its sum in the block's sum units -- so it states no ``calibration``;
an input's engine block names one of :data:`INPUT_SIGNALS`. The
:data:`BEAM_SIGNALS` are the injected beam's settings a client or a scenario
moves: ``offset_<coordinate>`` is added to the launch, and ``mismatch_x`` and
``mismatch_y`` replace the block's factors. An :data:`ELEMENT_CHARGE` record
reads the charge the last shot brought to its element, any element of the
deck: the shot's charge times the share of the bunch alive at the element's
entrance on the first turn. A model that wires one tracks every shot, also one
no monitor is armed for. An :data:`ARMED_WORD` record reads a monitor's armed
flag as one bit of a status word: its engine block states the ``bit`` beside
the signal, counted from 0, and may state a ``background``, what the other
bits read (0 by default). A :data:`RECORD_COUNT` record counts the shots its
monitor recorded, one step after their arrays. A :data:`PULSED_KICK` record is
the setting of a pulsed magnet: its engine block states the ``plane`` (``x`` or
``y``) beside the signal, and may state a ``scale``, the radians one unit of
the record is worth (1 by default), and a ``pulse``, the share of the kick the
bunch meets on each turn from the first (``[1.0]`` by default, one turn), and a
``start``, the record's setting at boot and after a reset, in the record's own
unit (0 by default). A shot is kicked at the record's element by what the record
holds; the closed orbit is not. A :data:`SHOT_TURNS` record is the turns a shot
tracks, a whole number from 1 to the block's ``turns``, which the arrays are
sized for; it may state a ``start``, the block's ``turns`` by default. A shot
tracks the block's ``turns`` where no such record is wired. A :data:`SHOT_FAULT` record is a setting no
machine has: it makes its element miss a shot in one of the :class:`ShotFault`
ways, so that a client can rehearse the failure. The :data:`DELIVERY_DELAY`
record, a setting no machine has either, is the time from a shot to its arrays,
in seconds, at most :data:`MAX_DELIVERY_DELAY`. A scalar's channel may be of
any type :func:`value_types` names for its signal. This module reads
plain data and imports neither pyAT nor, until a block is normalised, numpy:
the caller looks the injection element and the ``apertures`` selectors up in
its deck.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey_connectors.simulation.engines import field
from osprey_connectors.simulation.values import channel_labels, coerce
from osprey_facility.errors import FacilityBuildError

if TYPE_CHECKING:
    from osprey.simulation.engines.pyat_pickup import Pickup
    from osprey.simulation.engines.pyat_turn_readout import TurnReadout

__all__ = [
    "APERTURE_SELECTORS",
    "APERTURE_SHAPES",
    "ARMED_WORD",
    "ARRAY_SIGNALS",
    "Aperture",
    "BEAM_SIGNALS",
    "BLOCK_KEY",
    "ELEMENTS_KEY",
    "ELEMENT_CHARGE",
    "ElementAperture",
    "INPUT_SIGNALS",
    "LAUNCH_KEYS",
    "LEVELS_KEY",
    "MISMATCH_SIGNALS",
    "MONITOR_SIGNALS",
    "MonitorLevel",
    "OFFSET_SIGNALS",
    "PICKUPS_KEY",
    "PICKUP_KEY",
    "PULSED_KICK",
    "RECORD_COUNT",
    "RING_SIGNALS",
    "SETTING_SIGNALS",
    "SHOT_SIGNALS",
    "SHOT_TURNS",
    "SIGNALS",
    "InjectedTwiss",
    "TurnSettings",
    "describe_input",
    "describe_signal",
    "input_signals",
    "is_turn_by_turn",
    "is_whole",
    "kick_start",
    "kick_words",
    "normalise",
    "served_settings",
    "shot_turns_start",
    "signal_of",
    "start_value",
    "stated_buttons",
    "stated_counts",
    "switch_labels",
    "switch_number",
    "value_types",
    "word_words",
]

#: The key of the turn-by-turn block in the ``pyat`` settings.
BLOCK_KEY = "turn_by_turn"

#: The turn-by-turn block's key for the pickup of every monitor of the ring.
PICKUP_KEY = "pickup"
#: Its key for the pickups of single monitors, a list read in order.
PICKUPS_KEY = "pickups"
#: The key of a list item that names the item's monitor elements.
ELEMENTS_KEY = "elements"
#: Its key for the known signal levels of single monitors, a list.
LEVELS_KEY = "levels"
#: The keys a ``levels`` item states a level by; it states at least one.
LEVEL_KEYS: tuple[str, ...] = ("sum", "buttons")

#: The launch offsets' keys, in the order pyAT tracks them.
LAUNCH_KEYS: tuple[str, ...] = ("x", "px", "y", "py", "delta", "ct")

#: The aperture shapes, the first one the default; each is ``write_apertures``' keyword.
APERTURE_SHAPES: tuple[str, ...] = ("elliptical", "rectangular")

#: The keys an ``apertures`` item selects its elements by; it states exactly one.
APERTURE_SELECTORS: tuple[str, ...] = ("class", "element", "s")

#: The keys that state an aperture, on the ring's and on an item alike.
_APERTURE_KEYS: tuple[str, ...] = ("x", "y", "shape")

DEFAULT_TURNS = 250
#: The turns of a line, a ``single_pass`` model: the bunch passes it once.
LINE_TURNS = 1
DEFAULT_TRIGGER_SAMPLE = 10
DEFAULT_PARTICLES = 16
#: The centroid jitter's sigma per launch coordinate, in :data:`LAUNCH_KEYS`' order.
DEFAULT_JITTER: tuple[float, float, float, float, float, float] = (5e-5, 0.0, 3e-5, 0.0, 0.0, 0.0)
#: The planes a mismatch factor is stated for.
PLANES: tuple[str, ...] = ("x", "y")
#: The ``twiss`` keys, each with the numbers it holds.
TWISS_KEYS: dict[str, int] = {"beta": 2, "alpha": 2, "dispersion": 4}
DEFAULT_TONE_PERIOD = 10

#: The readout keys with their defaults; ``tone_period`` is a whole number.
_READOUT_DEFAULTS: dict[str, float] = {
    "sum_per_charge": 1.0,
    "sum_per_stored": 1.0,
    "sum_floor": 0.0,
    "position_noise": 1e-5,
    "sum_noise": 0.0,
    "floor_noise": 1e-3,
    "tone_amplitude": 1.0,
}

#: The bunch-size keys, each defaulting to 0.
_SIZE_KEYS: tuple[str, ...] = ("emittance_x", "emittance_y", "sigma_delta", "sigma_z")

#: Every key the block may carry.
KEYS: frozenset[str] = frozenset(
    {
        "injection_element",
        "turns",
        "trigger_sample",
        "samples",
        "particles",
        "processes",
        "launch",
        "twiss",
        "mismatch",
        "jitter",
        "aperture",
        "apertures",
        PICKUP_KEY,
        PICKUPS_KEY,
        LEVELS_KEY,
        "position_scale",
        "tone_period",
        *_SIZE_KEYS,
        *_READOUT_DEFAULTS,
    }
)

#: The signal of a monitor's armed flag as one bit of a status word.
ARMED_WORD = "armed_word"
#: The words an :data:`ARMED_WORD` record's engine block may state beside the signal.
WORD_WORDS: tuple[str, ...] = ("bit", "background")
#: The bits a status word may hold: those of a 32-bit whole number but its sign.
WORD_BITS = 31
#: The signal of the count of the shots a monitor recorded.
RECORD_COUNT = "record_count"
#: The signals a monitor element's records carry.
MONITOR_SIGNALS: frozenset[str] = frozenset(
    {"arm", "armed", ARMED_WORD, RECORD_COUNT, "turn_x", "turn_y", "turn_sum"}
)
#: The array signals: the block's ``samples`` per monitor.
ARRAY_SIGNALS: frozenset[str] = frozenset({"turn_x", "turn_y", "turn_sum"})
#: The static launch offset's signals, in :data:`LAUNCH_KEYS`' order: each
#: is added to its launch coordinate.
OFFSET_SIGNALS: tuple[str, ...] = tuple(f"offset_{key}" for key in LAUNCH_KEYS)
#: The mismatch factors' signals, in :data:`PLANES`' order.
MISMATCH_SIGNALS: tuple[str, ...] = tuple(f"mismatch_{plane}" for plane in PLANES)
#: The injected beam's settings: every shot reads the values they hold.
BEAM_SIGNALS: frozenset[str] = frozenset({*OFFSET_SIGNALS, *MISMATCH_SIGNALS})
#: The signal of the charge a shot brings to an element, a monitor or not.
ELEMENT_CHARGE = "element_charge"
#: The signal of a pulsed magnet's setting: a kick on a shot's first turns.
PULSED_KICK = "pulsed_kick"
#: The words a :data:`PULSED_KICK` record's engine block may state beside the signal.
KICK_WORDS: tuple[str, ...] = ("plane", "scale", "pulse", "start")
#: The signal of the turns a shot tracks: from 1 to the block's ``turns``, the
#: turns the arrays are sized for. A BPM's acquisition length, set per shot.
SHOT_TURNS = "shot_turns"
#: The signal of the setting that makes a monitor, or an element whose charge
#: is read, miss a shot. It exists in the simulator only.
SHOT_FAULT = "shot_fault"
#: The signal of the setting that serves a shot's arrays late, in seconds. It
#: exists in the simulator only.
DELIVERY_DELAY = "delivery_delay"
#: The longest :data:`DELIVERY_DELAY` a model takes, in seconds.
MAX_DELIVERY_DELAY = 60.0
#: The ring's read-outs of its last shot: the turns it was tracked for, the
#: turns the beam survived, the monitors the beam reached on the first turn,
#: and how the shot ended.
SHOT_SIGNALS: tuple[str, ...] = (
    "turns_tracked",
    "turns_survived",
    "monitors_reached",
    "shot_status",
)
#: The read-outs whose values are whole numbers, on a float channel or an int one.
_WHOLE_SIGNALS: frozenset[str] = frozenset({"armed", ARMED_WORD, RECORD_COUNT, *SHOT_SIGNALS})
#: The signals of the whole ring, whose records name no element.
RING_SIGNALS: frozenset[str] = frozenset(
    {*SHOT_SIGNALS, "rf_switch", "pilot_tone", SHOT_TURNS, DELIVERY_DELAY, *BEAM_SIGNALS}
)
#: The signals written by a client: each a setpoint.
SETTING_SIGNALS: frozenset[str] = frozenset(
    {
        "arm",
        "rf_switch",
        "pilot_tone",
        "stored",
        PULSED_KICK,
        SHOT_TURNS,
        SHOT_FAULT,
        DELIVERY_DELAY,
        *BEAM_SIGNALS,
    }
)

#: Every wiring signal with its start value; an array starts as zeros, and
#: :data:`SHOT_TURNS` at its ``start`` or the block's ``turns``
#: (:func:`start_value`), never at the 0 held here.
SIGNALS: dict[str, float] = {
    "arm": 0.0,
    "armed": 0.0,
    ARMED_WORD: 0.0,
    RECORD_COUNT: 0.0,
    "turn_x": 0.0,
    "turn_y": 0.0,
    "turn_sum": 0.0,
    **dict.fromkeys(SHOT_SIGNALS, 0.0),
    ELEMENT_CHARGE: 0.0,
    "rf_switch": 1.0,
    "pilot_tone": 0.0,
    "stored": 0.0,
    **dict.fromkeys(OFFSET_SIGNALS, 0.0),
    **dict.fromkeys(MISMATCH_SIGNALS, 1.0),
    PULSED_KICK: 0.0,
    SHOT_TURNS: 0.0,
    SHOT_FAULT: 0.0,
    DELIVERY_DELAY: 0.0,
}


class ShotFault(IntEnum):
    """How an element takes the next shot: the value of its :data:`SHOT_FAULT` record.

    Attributes:
        NONE: As it should.
        NO_TRIGGER: The trigger does not reach it. An armed monitor stays
            armed and is not in the shot.
        NO_DATA: It is triggered and delivers nothing. The monitor is in the
            shot and unarmed after it; its arrays and its count stay.
    """

    NONE = 0
    NO_TRIGGER = 1
    NO_DATA = 2


def check_held(signal: str, value: float) -> None:
    """Refuse a value a held setting does not take.

    Raises:
        ValueError: ``value`` is no :class:`ShotFault` on a :data:`SHOT_FAULT`
            record, or not within 0 and :data:`MAX_DELIVERY_DELAY` on the
            :data:`DELIVERY_DELAY` one.
    """
    if signal == SHOT_FAULT and value not in list(ShotFault):
        raise ValueError(
            f"{value!r} is no {SHOT_FAULT}: 0 is none, 1 does not trigger, "
            "2 triggers and delivers nothing"
        )
    if signal == DELIVERY_DELAY and not 0.0 <= value <= MAX_DELIVERY_DELAY:
        raise ValueError(
            f"{value!r} is no {DELIVERY_DELAY}: state 0 to {MAX_DELIVERY_DELAY:g} seconds"
        )


#: The signals an input's engine block may name.
INPUT_SIGNALS: tuple[str, ...] = ("shot", "charge", "stored_current")
#: The input signals required once any input is declared.
REQUIRED_INPUTS: tuple[str, ...] = ("charge", "shot")


#: One plane of an aperture, metres: a half-axis, or a rectangle's ``(low, high)`` limits.
Extent = float | tuple[float, float]


@dataclass(frozen=True)
class Aperture:
    """An aperture: its shape and, per plane, its half-axis or a rectangle's limits, metres."""

    shape: str
    x: Extent
    y: Extent

    @property
    def keywords(self) -> dict[str, tuple[Extent, Extent]]:
        """The aperture as :func:`~osprey.simulation.engines.pyat_turns.write_apertures`'s keyword."""
        return {self.shape: (self.x, self.y)}


@dataclass(frozen=True)
class InjectedTwiss:
    """The optics the injected bunch arrives with; ``None`` is the ring's own at the injection.

    Attributes:
        beta: ``(beta_x, beta_y)`` in metres.
        alpha: ``(alpha_x, alpha_y)``.
        dispersion: ``(eta_x, eta_px, eta_y, eta_py)``.
    """

    beta: tuple[float, float] | None = None
    alpha: tuple[float, float] | None = None
    dispersion: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class ElementAperture:
    """One ``apertures`` item: an aperture and the deck indexes of the elements it selects."""

    aperture: Aperture
    indexes: tuple[int, ...]


@dataclass(frozen=True)
class MonitorLevel:
    """The known signal level of one monitor: the base its errors multiply.

    Attributes:
        sum: The base value of the monitor's sum gain; 1 when unstated.
        buttons: The base value of each button's gain, in the pickup's
            order; ``None`` when unstated, every button at 1.
    """

    sum: float = 1.0
    buttons: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TurnSettings:
    """A turn-by-turn ring's settings block, checked and defaulted.

    Attributes:
        injection_element: The deck element a shot is launched at.
        injection_index: That element's index in the deck.
        turns: The turns one shot tracks.
        trigger_sample: The samples a turn array holds before turn 1.
        samples: The samples of one turn array, ``trigger_sample + turns``
            or more.
        particles: The particles of a tracked bunch.
        processes: The processes a shot's particles are tracked on.
        position_scale: The units of a position array per metre.
        launch: Six launch offsets in pyAT's order ``x px y py delta ct``.
        emittance_x: Horizontal emittance, metre-radians.
        emittance_y: Vertical emittance, metre-radians.
        sigma_delta: Relative energy spread.
        sigma_z: Bunch length, metres.
        jitter: The centroid jitter's sigma per launch coordinate, in the
            launch's order and units.
        aperture: The ring's aperture, or ``None`` for none.
        apertures: The apertures of single elements, in the order stated.
        readout: The monitor readout.
        twiss: The optics the bunch arrives with.
        mismatch: The factor on the arriving beta function in ``x`` and
            ``y``; 1 is the stated optics.
        pickup: The button pickup of every monitor, or ``None`` for none.
        pickups: The pickups of single monitors, each with its deck
            element's name, in the order stated.
        levels: The known signal level of each monitor that states one,
            by its deck element's name.
    """

    injection_element: str
    injection_index: int
    turns: int
    trigger_sample: int
    particles: int
    launch: tuple[float, float, float, float, float, float]
    emittance_x: float
    emittance_y: float
    sigma_delta: float
    sigma_z: float
    jitter: tuple[float, float, float, float, float, float]
    aperture: Aperture | None
    apertures: tuple[ElementAperture, ...]
    readout: TurnReadout
    twiss: InjectedTwiss = InjectedTwiss()
    mismatch: tuple[float, float] = (1.0, 1.0)
    pickup: Pickup | None = None
    pickups: tuple[tuple[str, Pickup], ...] = ()
    levels: tuple[tuple[str, MonitorLevel], ...] = ()
    samples: int = 0
    processes: int = 1
    position_scale: float = 1.0

    def __post_init__(self) -> None:
        """Give an array its shortest length where the block states none."""
        if not self.samples:
            object.__setattr__(self, "samples", self.trigger_sample + self.turns)

    def level_of(self, monitor: str) -> MonitorLevel | None:
        """The known signal level of the monitor at deck element ``monitor``.

        Returns:
            The level the ``levels`` item that names it states, else
            ``None``: a monitor whose sum gain and button gains are its
            errors alone.
        """
        for element, level in self.levels:
            if element == monitor:
                return level
        return None

    def pickup_of(self, monitor: str) -> Pickup | None:
        """The pickup of the monitor at deck element ``monitor``.

        Returns:
            The pickup of the last ``pickups`` item that names it, else the
            ring's, else ``None``.
        """
        for element, pickup in reversed(self.pickups):
            if element == monitor:
                return pickup
        return self.pickup


def _block(settings: Any) -> Any:
    return field(field(settings, "pyat"), BLOCK_KEY)


def is_turn_by_turn(settings: Any) -> bool:
    """Whether a model's settings make its ring a turn-by-turn ring.

    Args:
        settings: The model's settings, as authored.

    Returns:
        ``True`` when the ``pyat`` block states the :data:`BLOCK_KEY` block.
    """
    return _block(settings) is not None


def served_settings(settings: Any, carry: Callable[[str], str]) -> Any:
    """A model's settings as a served view holds them: each table under the name it is carried by.

    A served view holds a copy of the deck and not the directory the deck
    came from, so a file the settings name beside the deck has to travel with
    it. Every ``table`` a pickup statement names is handed to ``carry``, and
    the statement in the answer names what ``carry`` returns.

    Args:
        settings: The model's settings, as authored. They are not changed.
        carry: Takes a table's path as stated, relative to the directory of
            the model's deck, and returns the path the view serves the table
            under, relative to the directory of the view's copy of the deck.

    Returns:
        ``settings`` itself when no pickup names a table, else a copy naming
        the carried tables. A statement that is not a ``table`` with a path
        is left as it is; :func:`normalise` is what refuses a malformed one.
    """
    block = _block(settings)
    if not isinstance(block, Mapping):
        return settings

    def carried(stated: Any) -> Any:
        if (
            isinstance(stated, Mapping)
            and stated.get("shape") == "table"
            and isinstance(stated.get("table"), str)
            and stated["table"]
        ):
            return {**stated, "table": carry(stated["table"])}
        return stated

    changed: dict[str, Any] = {}
    if PICKUP_KEY in block:
        changed[PICKUP_KEY] = carried(block[PICKUP_KEY])
    listed = block.get(PICKUPS_KEY)
    if isinstance(listed, list | tuple):
        changed[PICKUPS_KEY] = [carried(item) for item in listed]
    if all(changed[key] == block[key] for key in changed):
        return settings
    return {**settings, "pyat": {**settings["pyat"], BLOCK_KEY: {**block, **changed}}}


def stated_buttons(stated: Any) -> int | None:
    """How many buttons a pickup statement declares, read without checking the rest.

    A ``round`` pickup has one button per angle of its ``buttons`` list; a
    ``table`` states the count as ``buttons``. ``None`` for a statement that
    declares none, which :func:`~osprey.simulation.engines.pyat_pickup.parse` refuses.
    """
    if not isinstance(stated, Mapping):
        return None
    buttons = stated.get("buttons")
    if stated.get("shape") == "table":
        count = buttons if isinstance(buttons, int) and not isinstance(buttons, bool) else None
    else:
        count = len(buttons) if isinstance(buttons, list | tuple) else None
    return count if count is not None and count >= 2 else None


def stated_counts(settings: Any) -> tuple[int | None, dict[str, int]]:
    """The button counts a turn-by-turn block declares, read without checking the rest.

    Args:
        settings: The model's settings as authored, or anything else.

    Returns:
        ``(ring, by_element)``: the count of the block's :data:`PICKUP_KEY`
        statement, ``None`` where it states none, and the count per monitor
        element its :data:`PICKUPS_KEY` items name, a later item replacing an
        earlier one.
    """
    block = _block(settings)
    if not isinstance(block, Mapping):
        return None, {}
    by_element: dict[str, int] = {}
    listed = block.get(PICKUPS_KEY)
    for item in listed if isinstance(listed, list | tuple) else ():
        count = stated_buttons(item)
        elements = item.get(ELEMENTS_KEY) if isinstance(item, Mapping) else None
        if count is None or not isinstance(elements, list | tuple):
            continue
        by_element.update({element: count for element in elements if isinstance(element, str)})
    return stated_buttons(block.get(PICKUP_KEY)), by_element


def normalise(
    settings: Any,
    deck: str,
    model_id: str,
    index_of: Callable[[str], int],
    select: Callable[[str, Any], tuple[int, ...]],
) -> TurnSettings | None:
    """Check and default a model's turn-by-turn block.

    Args:
        settings: The model's settings.
        deck: The lattice file, which every stop names as its source.
        model_id: The model the stops name.
        index_of: Returns the injection element's deck index, raising when
            the deck does not hold it exactly once.
        select: Returns the deck indexes an ``apertures`` item selects, given
            its selector key and value, raising ``ValueError`` with the reason
            when the deck cannot answer it.

    Returns:
        The block, or ``None`` on a ring that is not a turn-by-turn ring.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the model for a block
            that is not a map, carries an unknown key, lacks or misstates
            ``injection_element``, states a value of the wrong type or range,
            states more than one turn on a ``single_pass`` model, or an
            ``injection_element`` there that is not the deck's first element,
            states an ``apertures`` item that selects no element, or states a
            pickup that
            :func:`~osprey.simulation.engines.pyat_pickup.parse` refuses or
            that names an element the deck does not hold, or states a
            ``levels`` item that names no element of the deck, names a
            monitor a second time, states a level that is not a finite
            number above 0, or states button levels that do not fit the
            monitor's pickup; whatever ``index_of`` raises.
    """
    from osprey.simulation.engines import pyat_pickup
    from osprey.simulation.engines.pyat_turn_readout import TurnReadout

    block = _block(settings)
    if block is None:
        return None
    where = f"settings key pyat.{BLOCK_KEY}"

    def stop(detail: str, remedy: str) -> FacilityBuildError:
        return FacilityBuildError(
            "engine-invalid", model_id, [str(deck)], remedy, record_kind="model", detail=detail
        )

    if not isinstance(block, Mapping):
        raise stop(f"{where} is not a map", f"state {BLOCK_KEY} as a map")
    _known(block, KEYS, where, stop)
    if "injection_element" not in block:
        raise stop(f"{where} lacks injection_element", "name the deck element a shot starts at")
    element = block["injection_element"]
    if not isinstance(element, str) or not element:
        raise stop(
            f"{where}.injection_element is {element!r}", "name the deck element a shot starts at"
        )

    def whole(key: str, default: int, least: int) -> int:
        value = block.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise stop(f"{where}.{key} is {value!r}", f"give {key} as a whole number >= {least}")
        return int(value)

    def number(holder: Mapping[str, Any], key: str, default: float, name: str, *, signed=False):
        value = holder.get(key, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or (not signed and value < 0)
        ):
            kind = "a finite number" if signed else "a finite non-negative number"
            raise stop(f"{where}.{name} is {value!r}", f"give {name} as {kind}")
        return float(value)

    def sub_map(key: str, keys: Iterable[str]) -> Mapping[str, Any]:
        value = block.get(key, {})
        if not isinstance(value, Mapping):
            raise stop(f"{where}.{key} is not a map", f"state {key} as a map of {', '.join(keys)}")
        _known(value, frozenset(keys), f"{where}.{key}", stop)
        return value

    line = field(field(settings, "pyat"), "solve") == "single_pass"
    turns = whole("turns", LINE_TURNS if line else DEFAULT_TURNS, 1)
    if line and turns > LINE_TURNS:
        raise stop(
            f"{where}.turns is {turns} on a single_pass model; the bunch passes a line once, "
            "and a second turn would send it in again from the line's end",
            f"set turns to {LINE_TURNS} or leave it out; samples states a longer record",
        )
    trigger_sample = whole("trigger_sample", DEFAULT_TRIGGER_SAMPLE, 0)
    samples = whole("samples", trigger_sample + turns, trigger_sample + turns)
    particles = whole("particles", DEFAULT_PARTICLES, 1)
    processes = whole("processes", 1, 1)
    tone_period = whole("tone_period", DEFAULT_TONE_PERIOD, 1)
    launch_map = sub_map("launch", LAUNCH_KEYS)
    launch = tuple(
        number(launch_map, key, 0.0, f"launch.{key}", signed=True) for key in LAUNCH_KEYS
    )
    jitter_map = sub_map("jitter", LAUNCH_KEYS)
    jitter = tuple(
        number(jitter_map, key, default, f"jitter.{key}")
        for key, default in zip(LAUNCH_KEYS, DEFAULT_JITTER, strict=True)
    )
    mismatch_map = sub_map("mismatch", PLANES)
    mismatch = tuple(number(mismatch_map, plane, 1.0, f"mismatch.{plane}") for plane in PLANES)
    if 0.0 in mismatch:
        raise stop(
            f"{where}.mismatch is {dict(mismatch_map)!r}",
            "give each mismatch factor as a number above 0; 1 is the stated optics",
        )
    twiss_map = sub_map("twiss", TWISS_KEYS)
    twiss: dict[str, Any] = {}
    for key, length in TWISS_KEYS.items():
        if key not in twiss_map:
            continue
        stated = twiss_map[key]
        if not isinstance(stated, list | tuple) or len(stated) != length:
            raise stop(f"{where}.twiss.{key} is {stated!r}", f"give {key} as {length} numbers")
        numbers = tuple(
            number({key: value}, key, 0.0, f"twiss.{key}", signed=key != "beta") for value in stated
        )
        if key == "beta" and 0.0 in numbers:
            raise stop(
                f"{where}.twiss.beta is {stated!r}", "give each beta function as metres above 0"
            )
        twiss[key] = numbers

    def extent(stated: Mapping[str, Any], axis: str, shape: str, name: str) -> Extent:
        value = stated[axis]
        if isinstance(value, list | tuple):
            if shape != "rectangular":
                raise stop(
                    f"{where}.{name}.{axis} states limits on an ellipse",
                    f"give {name}.{axis} as a half-axis, or set shape to rectangular",
                )
            limits = [
                float(limit)
                for limit in value
                if not isinstance(limit, bool)
                and isinstance(limit, int | float)
                and math.isfinite(limit)
            ]
            if len(value) != 2 or len(limits) != 2 or not limits[0] < limits[1]:
                raise stop(
                    f"{where}.{name}.{axis} is {value!r}",
                    f"give {name}.{axis} as a [low, high] pair of limits in metres, low < high",
                )
            return (limits[0], limits[1])
        half_axis = float(number(stated, axis, 0.0, f"{name}.{axis}"))
        if half_axis == 0:
            raise stop(
                f"{where}.{name}.{axis} is {value!r}",
                f"give {name}.{axis} as a positive half-axis in metres",
            )
        return half_axis

    def stated_aperture(stated: Mapping[str, Any], name: str) -> Aperture:
        for axis in ("x", "y"):
            if axis not in stated:
                raise stop(f"{where}.{name} lacks {axis}", "state both x and y")
        shape = stated.get("shape", APERTURE_SHAPES[0])
        if shape not in APERTURE_SHAPES:
            raise stop(
                f"{where}.{name}.shape is {shape!r}",
                f"set {name}.shape to {' or '.join(APERTURE_SHAPES)}",
            )
        return Aperture(shape, extent(stated, "x", shape, name), extent(stated, "y", shape, name))

    def element_aperture(item: Any, name: str) -> ElementAperture:
        if not isinstance(item, Mapping):
            raise stop(
                f"{where}.{name} is not a map",
                f"state each item as a map of one of {', '.join(APERTURE_SELECTORS)} "
                f"with {', '.join(_APERTURE_KEYS)}",
            )
        _known(item, frozenset((*APERTURE_SELECTORS, *_APERTURE_KEYS)), f"{where}.{name}", stop)
        named = [key for key in APERTURE_SELECTORS if key in item]
        if len(named) != 1:
            stated = " and ".join(named) if named else f"none of {', '.join(APERTURE_SELECTORS)}"
            raise stop(
                f"{where}.{name} names {stated}",
                f"select the item's elements by exactly one of {', '.join(APERTURE_SELECTORS)}",
            )
        selector = named[0]
        value = item[selector]
        if selector == "s":
            ends = (
                [
                    end
                    for end in value
                    if not isinstance(end, bool)
                    and isinstance(end, int | float)
                    and math.isfinite(end)
                ]
                if isinstance(value, list | tuple)
                else []
            )
            if len(ends) != 2 or len(value) != 2 or not 0 <= ends[0] < ends[1]:
                raise stop(
                    f"{where}.{name}.s is {value!r}",
                    f"give {name}.s as a [from, to] pair of metres along the deck, 0 <= from < to",
                )
            value = (float(ends[0]), float(ends[1]))
        elif not isinstance(value, str) or not value:
            raise stop(
                f"{where}.{name}.{selector} is {value!r}", f"give {name}.{selector} as a name"
            )
        aperture = stated_aperture(item, name)
        try:
            indexes = select(selector, value)
        except ValueError as error:
            raise stop(
                f"{where}.{name}: {error}",
                "select elements the deck holds, or drop the item",
            ) from error
        return ElementAperture(aperture, indexes)

    aperture = None
    if "aperture" in block:
        aperture = stated_aperture(sub_map("aperture", _APERTURE_KEYS), "aperture")
    items = block.get("apertures", [])
    if not isinstance(items, list | tuple):
        raise stop(f"{where}.apertures is not a list", "state apertures as a list of items")
    apertures = tuple(
        element_aperture(item, f"apertures[{position}]") for position, item in enumerate(items)
    )
    directory = Path(deck).resolve().parent
    pickup = None
    if PICKUP_KEY in block:
        pickup = pyat_pickup.parse(block[PICKUP_KEY], f"{where}.{PICKUP_KEY}", directory, stop)
    listed = block.get(PICKUPS_KEY, [])
    if not isinstance(listed, list | tuple):
        raise stop(f"{where}.pickups is not a list", "state pickups as a list of items")
    pickups: list[tuple[str, Pickup]] = []
    for position, item in enumerate(listed):
        name = f"{where}.{PICKUPS_KEY}[{position}]"
        monitors = item.get(ELEMENTS_KEY) if isinstance(item, Mapping) else None
        if (
            not isinstance(monitors, list | tuple)
            or not monitors
            or not all(isinstance(monitor, str) and monitor for monitor in monitors)
        ):
            raise stop(
                f"{name}.elements is {monitors!r}",
                "state each item as a pickup with elements, the list of its monitors' "
                "deck element names",
            )
        for monitor in monitors:
            try:
                select("element", monitor)
            except ValueError as error:
                raise stop(
                    f"{name}: {error}", "name monitors the deck holds, or drop the item"
                ) from error
        stated = pyat_pickup.parse(item, name, directory, stop, extra_keys=(ELEMENTS_KEY,))
        pickups.extend((monitor, stated) for monitor in monitors)
    stated_levels = block.get(LEVELS_KEY, [])
    if not isinstance(stated_levels, list | tuple):
        raise stop(f"{where}.{LEVELS_KEY} is not a list", "state levels as a list of items")

    def pickup_of(monitor: str) -> Pickup | None:
        for named, own in reversed(pickups):
            if named == monitor:
                return own
        return pickup

    def level(value: Any, name: str) -> float:
        if not _is_number(value) or value <= 0:
            raise stop(
                f"{where}.{name} is {value!r}",
                f"give {name} as a finite number above 0; 1 is a monitor with no known "
                "level, and a dead button is an error, not a level",
            )
        return float(value)

    levels: dict[str, MonitorLevel] = {}
    for position, item in enumerate(stated_levels):
        name = f"{LEVELS_KEY}[{position}]"
        if not isinstance(item, Mapping):
            raise stop(
                f"{where}.{name} is not a map",
                f"state each item as a map of {ELEMENTS_KEY} with {' or '.join(LEVEL_KEYS)}",
            )
        _known(item, frozenset((ELEMENTS_KEY, *LEVEL_KEYS)), f"{where}.{name}", stop)
        monitors = item.get(ELEMENTS_KEY)
        if (
            not isinstance(monitors, list | tuple)
            or not monitors
            or not all(isinstance(monitor, str) and monitor for monitor in monitors)
        ):
            raise stop(
                f"{where}.{name}.{ELEMENTS_KEY} is {monitors!r}",
                "state each item as a level with elements, the list of its monitors' "
                "deck element names",
            )
        if not any(key in item for key in LEVEL_KEYS):
            raise stop(
                f"{where}.{name} states no level",
                f"state {' or '.join(LEVEL_KEYS)}, or drop the item",
            )
        base_sum = level(item["sum"], f"{name}.sum") if "sum" in item else 1.0
        given = item.get("buttons")
        every: float | None = None
        each: tuple[float, ...] | None = None
        if isinstance(given, list | tuple):
            each = tuple(
                level(value, f"{name}.buttons[{index}]") for index, value in enumerate(given)
            )
        elif "buttons" in item:
            every = level(given, f"{name}.buttons")
        for monitor in monitors:
            try:
                select("element", monitor)
            except ValueError as error:
                raise stop(
                    f"{where}.{name}: {error}", "name monitors the deck holds, or drop the item"
                ) from error
            if monitor in levels:
                raise stop(
                    f"{where}.{name} names element {monitor} a second time",
                    "state the level of a monitor in one item",
                )
            own = pickup_of(monitor)
            if own is None and (every is not None or each is not None):
                raise stop(
                    f"{where}.{name}.buttons states button levels for {monitor}, "
                    "which states no pickup",
                    f"state the monitor's pickup under {PICKUP_KEY} or {PICKUPS_KEY}, "
                    "or drop buttons",
                )
            if each is not None and own is not None and len(each) != own.buttons:
                raise stop(
                    f"{where}.{name}.buttons states {len(each)} levels for {monitor}, "
                    f"whose pickup has {own.buttons} buttons",
                    f"give buttons as one number, or as {own.buttons} numbers in the "
                    "pickup's button order",
                )
            buttons = (every,) * own.buttons if every is not None and own is not None else each
            levels[monitor] = MonitorLevel(sum=base_sum, buttons=buttons)
    position_scale = number(block, "position_scale", 1.0, "position_scale")
    if position_scale == 0.0:
        raise stop(
            f"{where}.position_scale is {block['position_scale']!r}",
            "give position_scale as a number above 0; 1 serves the positions in metres",
        )
    sizes = {key: number(block, key, 0.0, key) for key in _SIZE_KEYS}
    readout = {key: number(block, key, default, key) for key, default in _READOUT_DEFAULTS.items()}
    injection = index_of(element)
    if line and injection != 0:
        raise stop(
            f"{where}.injection_element {element} is not the first element of a single_pass "
            "model's deck; the bunch would wrap around from the line's end to the monitors "
            "upstream of it",
            f"name the deck's first element, or cut the deck to start at {element}",
        )
    return TurnSettings(
        injection_element=element,
        injection_index=injection,
        turns=turns,
        trigger_sample=trigger_sample,
        samples=samples,
        particles=particles,
        processes=processes,
        position_scale=position_scale,
        launch=launch,
        jitter=jitter,
        twiss=InjectedTwiss(**twiss),
        mismatch=mismatch,
        aperture=aperture,
        apertures=apertures,
        readout=TurnReadout(tone_period=tone_period, **readout),
        pickup=pickup,
        pickups=tuple(pickups),
        levels=tuple(levels.items()),
        **sizes,
    )


def _known(
    block: Mapping[str, Any],
    keys: frozenset[str],
    where: str,
    stop: Callable[[str, str], FacilityBuildError],
) -> None:
    unknown = sorted(str(key) for key in set(block) - keys)
    if unknown:
        raise stop(
            f"{where} carries unknown keys {', '.join(unknown)}",
            f"use only {', '.join(sorted(keys))}",
        )


def signal_of(record: Any) -> str | None:
    """The turn-by-turn signal a wiring record's engine block names, or ``None``."""
    signal = field(field(record, "engine"), "signal")
    return None if signal is None else str(signal)


def value_types(signal: str) -> tuple[str, ...]:
    """The value types a signal's channel may have, the usual one first."""
    if signal in ARRAY_SIGNALS:
        return ("waveform",)
    if signal == "arm":
        return ("float", "bool")
    return ("float", "int") if signal in _WHOLE_SIGNALS else ("float",)


def is_whole(record: Any) -> bool:
    """Whether a served record's channel holds whole numbers."""
    return bool(field(record, "value_type") == "int")


def switch_labels(record: Any) -> tuple[str, ...] | None:
    """The labels of a served record on a bool channel, or ``None`` on any other."""
    if field(record, "value_type") != "bool":
        return None
    return tuple(channel_labels({"options": field(record, "options")}))


def switch_number(value: Any, labels: tuple[str, ...]) -> float:
    """The number a bool channel's value stands for: its label's index, 0 or 1.

    Args:
        value: A label, a boolean, or the number itself.
        labels: The channel's labels.

    Raises:
        ValueError: ``value`` is none of these.
    """
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return float(labels.index(coerce(value, "bool", labels)))


def word_words(record: Any) -> tuple[int, int]:
    """An :data:`ARMED_WORD` record's bit and background, checked and defaulted.

    Raises:
        ValueError: naming the address for a bit that is missing or is not a
            whole number below :data:`WORD_BITS`, or a background that is not
            a whole number of that many bits with the bit clear.
    """
    address = field(record, "address")
    block = field(record, "engine")
    bit, background = field(block, "bit"), field(block, "background")
    if bit is None:
        raise ValueError(f"{address}: signal {ARMED_WORD} states no bit; use 0 to {WORD_BITS - 1}")
    if type(bit) is not int or not 0 <= bit < WORD_BITS:
        raise ValueError(f"{address}: bit {bit!r} is not a whole number from 0 to {WORD_BITS - 1}")
    background = 0 if background is None else background
    if type(background) is not int or not 0 <= background < 1 << WORD_BITS:
        raise ValueError(
            f"{address}: background {background!r} is not a whole number from 0 to "
            f"{(1 << WORD_BITS) - 1}"
        )
    if background >> bit & 1:
        raise ValueError(f"{address}: background {background} sets bit {bit}, the armed flag's own")
    return bit, background


def kick_words(record: Any) -> tuple[int, float, tuple[float, ...]]:
    """A :data:`PULSED_KICK` record's plane, scale and pulse, checked and defaulted.

    Returns:
        The plane's index in :data:`PLANES`, the radians per unit of the
        record, and the share of the kick per turn.

    Raises:
        ValueError: naming the address for a plane that is missing or is not
            ``x`` or ``y``, a scale that is not a finite number, or a pulse
            that is not a list of one or more finite numbers.
    """
    address = field(record, "address")
    block = field(record, "engine")
    plane = field(block, "plane")
    if plane is None:
        raise ValueError(f"{address}: signal {PULSED_KICK} states no plane; use x or y")
    if plane not in PLANES:
        raise ValueError(f"{address}: signal {PULSED_KICK} states plane {plane!r}; use x or y")
    scale = field(block, "scale")
    scale = 1.0 if scale is None else scale
    if not _is_number(scale):
        raise ValueError(f"{address}: scale {scale!r} is not a number")
    pulse = field(block, "pulse")
    pulse = [1.0] if pulse is None else pulse
    if not isinstance(pulse, (list, tuple)) or not pulse or not all(map(_is_number, pulse)):
        raise ValueError(f"{address}: pulse {pulse!r} is not a list of numbers")
    return PLANES.index(plane), float(scale), tuple(float(share) for share in pulse)


def kick_start(record: Any) -> float:
    """A :data:`PULSED_KICK` record's setting at boot and after a reset, in its own unit.

    The engine block's ``start``, or the signal's 0 when it states none. The
    record's ``scale`` makes it the kick, as it does a written value.

    Raises:
        ValueError: naming the address for a ``start`` that is not a finite
            number.
    """
    start = field(field(record, "engine"), "start")
    if start is None:
        return SIGNALS[PULSED_KICK]
    if not _is_number(start):
        raise ValueError(f"{field(record, 'address')}: start {start!r} is not a finite number")
    return float(start)


def shot_turns_start(record: Any, turns: int) -> int:
    """A :data:`SHOT_TURNS` record's setting at boot and after a reset.

    The engine block's ``start``, or the block's ``turns`` when it states none.

    Args:
        record: The wiring record.
        turns: The block's ``turns``, the most a shot tracks.

    Raises:
        ValueError: naming the address for a ``start`` that is not a whole
            number from 1 to ``turns``.
    """
    start = field(field(record, "engine"), "start")
    if start is None:
        return int(turns)
    if not _is_number(start) or float(start) != int(start) or not 1 <= int(start) <= turns:
        raise ValueError(
            f"{field(record, 'address')}: start {start!r} is not a whole number of turns "
            f"from 1 to the block's {turns}"
        )
    return int(start)


def _is_number(value: Any) -> bool:
    """Whether ``value`` is a finite number and no boolean."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def describe_signal(record: Any) -> Mapping[str, Any]:
    """Describe a wiring record whose engine block names a ``signal``.

    A setting signal (``arm``, ``rf_switch``, ``pilot_tone``, ``stored``,
    :data:`PULSED_KICK`, :data:`SHOT_TURNS`, :data:`SHOT_FAULT`,
    :data:`DELIVERY_DELAY` and the injected beam's :data:`BEAM_SIGNALS`) is a ``setpoint`` refreshing
    ``pass``; the rest (``armed``, :data:`ARMED_WORD`, :data:`RECORD_COUNT`,
    the turn arrays, :data:`ELEMENT_CHARGE` and the shot read-outs
    :data:`SHOT_SIGNALS`) are ``output`` refreshing ``event``. No signal has a
    plane, so none is taken for an orbit monitor or corrector. The ``kind`` is
    the signal. ``arm`` carries the ``command`` mark: a write to it starts one
    acquisition and holds no value.

    Raises:
        ValueError: naming the address for an unknown signal; any other key
            beside ``signal``, but a pulsed kick's :data:`KICK_WORDS`, a
            status word's :data:`WORD_WORDS` and a :data:`SHOT_TURNS` record's
            ``start``; a
            ``calibration``, which no turn-by-turn record is read or written
            through; a setting not wired ``direction: write``, or another signal that
            is; a monitor signal, an element's charge, a pulsed kick or a
            shot fault naming no single ``element``; a ring signal naming an
            element; whatever :func:`kick_words`, :func:`kick_start` or
            :func:`word_words` refuses.
    """
    address = field(record, "address")
    signal = signal_of(record)
    if signal not in SIGNALS:
        raise ValueError(
            f"{address} names unknown signal {signal!r}; use one of {', '.join(SIGNALS)}"
        )
    block = field(record, "engine")
    words = {PULSED_KICK: KICK_WORDS, ARMED_WORD: WORD_WORDS, SHOT_TURNS: ("start",)}
    allowed = {"signal", *words.get(signal, ())}
    extra = (
        sorted(str(key) for key in block if key not in allowed)
        if isinstance(block, Mapping)
        else []
    )
    if extra:
        raise ValueError(f"{address} names signal {signal} beside {', '.join(extra)}")
    if field(record, "calibration") is not None:
        hint = (
            f"; a monitor's own sum scale is its `sum` under {BLOCK_KEY}.{LEVELS_KEY} "
            "in the model's settings, and its error `gain` under the scenario's `errors`"
            if signal == "turn_sum"
            else ""
        )
        raise ValueError(
            f"{address}: signal {signal} states a calibration, but a turn-by-turn record is "
            f"served as the engine holds it, through no curve; remove the calibration{hint}"
        )
    write = field(record, "direction") == "write"
    if signal in SETTING_SIGNALS and not write:
        raise ValueError(f"{address}: signal {signal} is a setting; wire it under `inputs`")
    if signal not in SETTING_SIGNALS and write:
        raise ValueError(f"{address}: signal {signal} is read only; wire it as a read")
    element = field(record, "element")
    if signal in MONITOR_SIGNALS and (element is None or field(record, "slices")):
        raise ValueError(f"{address}: signal {signal} names no monitor element")
    if signal in (ELEMENT_CHARGE, PULSED_KICK, SHOT_FAULT) and (
        element is None or field(record, "slices")
    ):
        raise ValueError(f"{address}: signal {signal} names no element")
    if signal == ARMED_WORD:
        word_words(record)
    if signal == PULSED_KICK:
        kick_words(record)
        kick_start(record)
    if signal in RING_SIGNALS and (element is not None or field(record, "slices")):
        raise ValueError(f"{address}: signal {signal} is the ring's and names an element")
    if signal in SETTING_SIGNALS:
        setting = {"engine_role": "setpoint", "plane": None, "refresh": "pass", "kind": signal}
        return {**setting, "marks": ["command"]} if signal == "arm" else setting
    return {"engine_role": "output", "plane": None, "refresh": "event", "kind": signal}


def start_value(
    signal: str, block: TurnSettings, record: Any | None = None, value_type: str = "float"
) -> float | list[float]:
    """A signal's start value, a whole number on a channel that is no float.

    Zeros of ``block.samples`` for an array, the block's own factor for a
    mismatch, a pulsed kick's ``start`` (:func:`kick_start`) and a status
    word's background (:func:`word_words`) when the ``record`` is given, the
    turns a shot tracks (:func:`shot_turns_start`), else the signal's scalar.
    """
    if signal in ARRAY_SIGNALS:
        return [0.0] * block.samples
    if signal in MISMATCH_SIGNALS:
        return block.mismatch[MISMATCH_SIGNALS.index(signal)]
    if signal == PULSED_KICK and record is not None:
        return kick_start(record)
    if signal == SHOT_TURNS:
        return float(block.turns if record is None else shot_turns_start(record, block.turns))
    start = SIGNALS[signal]
    if signal == ARMED_WORD and record is not None:
        start = float(word_words(record)[1])
    return start if value_type == "float" else int(start)


def describe_input(input_record: Any) -> Mapping[str, Any]:
    """Check one input's engine block: exactly a ``signal`` among :data:`INPUT_SIGNALS`.

    Returns:
        ``{signal}``.

    Raises:
        ValueError: naming the input's address otherwise.
    """
    address = field(input_record, "address")
    block = field(input_record, "engine")
    if not isinstance(block, Mapping):
        raise ValueError(f"input {address}: the engine block is not a map; state its signal")
    if "signal" not in block:
        raise ValueError(
            f"input {address}: the engine block states no signal; "
            f"use one of {', '.join(INPUT_SIGNALS)}"
        )
    extra = sorted(str(key) for key in block if key != "signal")
    if extra:
        raise ValueError(
            f"input {address}: the engine block carries unknown keys {', '.join(extra)}"
        )
    signal = block["signal"]
    if signal not in INPUT_SIGNALS:
        raise ValueError(
            f"input {address} names unknown signal {signal!r}; "
            f"use one of {', '.join(INPUT_SIGNALS)}"
        )
    return {"signal": signal}


def input_signals(inputs: Iterable[Any]) -> dict[str, str]:
    """Check a model's whole input list and map each signal to its address.

    Each signal is declared at most once, and ``shot`` and ``charge`` both
    once any input is declared. :func:`describe_input` checks each input
    alone; this is the check across them.

    Raises:
        ValueError: for a malformed input, a signal declared twice, or a
            non-empty list lacking ``shot`` or ``charge``.
    """
    found: dict[str, str] = {}
    for record in inputs:
        signal = describe_input(record)["signal"]
        address = str(field(record, "address"))
        if signal in found:
            raise ValueError(f"signal {signal} is declared twice: {found[signal]}, {address}")
        found[signal] = address
    missing = sorted(set(REQUIRED_INPUTS) - set(found))
    if found and missing:
        raise ValueError(
            f"inputs {', '.join(sorted(found))} lack {', '.join(missing)}; "
            "a turn-by-turn ring takes shot and charge together"
        )
    return dict(sorted(found.items()))
