"""What a monitor with errors reads and what a miscalibrated supply delivers.

Two formulas, ported from pySC (Python Simulated Commissioning,
https://github.com/kparasch/pySC) as straight arithmetic, so their sign and
roll conventions are pySC's:

* :func:`bpm_read` -- pySC's ``BPMSystem.capture_orbit`` chain for one
  monitor after the roll, in the unit the monitor publishes: offset,
  calibration error, polarity, noise, gain. :func:`rolled` is the roll, in the
  deck's unit.
* :func:`magnet_cal` -- pySC's ``LinearConv.transform``: the value a supply
  delivers against the one commanded.

**The errors live on the deck elements.** A monitor element carries
``readout_<field>_x`` and ``readout_<field>_y`` for ``offset``, ``gain``,
``noise`` and ``polarity``, and one ``readout_roll``. A magnet setpoint's
supply calibration sits on the first element it binds, under attributes named
for the setpoint (:func:`supply_attribute`), so setpoints that share an
element each keep their own. An attribute the element does not carry is its
identity value, so an unseeded deck reads and writes exactly.

**The reading is split from the solve.** A monitor variable returns the solved
truth; :func:`readout` turns truth -- plus whatever beam motion the caller has
added to it -- into what each monitor reports. It runs once per monitor
element on its (x, y) pair, because a roll mixes the two planes, and its noise
is a pure function of the reading's address and the time it is read at. The
roll turns the beam position before the monitor's conversion to the unit it
publishes; the rest of the chain acts on the published number.

**A monitor has one chain, whatever is read through it.** :func:`readout`
reads the orbit readings a model serves; :func:`monitor_reads` reads beam
positions handed in the deck's unit -- a turn-by-turn ring's turn arrays,
sample by sample -- through the same monitor's same errors. Both run
:func:`_chain`, so an error stated once on a monitor's orbit reading acts on
everything that monitor reports, in one order: roll, offset, polarity, noise,
gain.

**The sum of a turn-by-turn monitor has one error, its own gain.** The
monitor's ``turn_sum`` record carries ``gain`` (:data:`SUM_GAIN_IDENTITY`),
held on the monitor's element as :data:`SUM_GAIN_ATTRIBUTE`: the factor on what that monitor's sum reads of the beam,
injected and stored, so two monitors read one charge differently. It is the
sum's alone: no position reads it, and the position errors never reach the
sum.

**A monitor that states a pickup carries one gain per button.** Its
``turn_sum`` record carries ``button_1`` to ``button_<N>``
(:func:`button_field`, identity :data:`BUTTON_GAIN_IDENTITY`), held on the
monitor's element (:func:`button_attribute`, :func:`button_gains`): the factor
on that button's signal, before the sum and the positions are formed from the
buttons. An imbalance between the buttons so shows as an offset in the
positions, with no offset stated.

**An error multiplies what the model states of the monitor.** A model may
state a monitor's known signal level with its settings (the turn-by-turn
block's ``levels``): a base value of the sum gain and of each button gain.
The base is part of the model, present under every scenario and written by
none; the monitor reads the beam with the base times the error
(:func:`sum_gain`, :func:`button_gains`). An error is so the deviation from
the base, and at its identity the monitor reads its stated level.

**Element errors are keyed by the element, not by an address.** One series
supply address feeds many magnets, so a magnet's own misalignment and its own
multipole error cannot hang off the address. Every element a non-monitor
wiring record binds -- the served deck's element name -- carries ``dx``,
``dy`` and ``roll`` (:data:`MISALIGNMENT_BOUNDS`), and every element bound on
``PolynomB`` or ``PolynomA`` also carries ``dB<n>`` and ``dA<n>`` for the
polynomial index ``n`` (:data:`MULTIPOLE_INDICES`). They are error names like
any other, ``<element>/<field>``, each with its explicit value: drawing a
random realisation is the scenario author's job, and the engine draws nothing.
They are seeded once, when the model is built, never written afterwards: the
misalignment as the element's entrance and exit transforms, the multipole as
an additive delta the element holds (:func:`multipole_attribute`) and every
write of a setpoint on the same coefficient keeps (:func:`multipole_error`).

**A model may declare more error-bearing elements than its wiring binds.** A
magnet whose supply is wired to a deck property -- a bend on the deck energy
-- is bound by no record. The model's ``pyat`` settings name such elements
under ``error_elements`` (:func:`error_elements`), each ``{element: <name>,
multipoles: <bool>}``, and :func:`error_variables` merges them with what the
wiring implies: one roster, whichever way an element came to be on it.

**One error is the lattice's own.** A ring built longer or shorter than its
design belongs to no element and no address, so a ``periodic`` model declares
``lattice/circumference_error`` (:data:`CIRCUMFERENCE_ERROR`), in metres. It
is seeded once, when the model is built, by scaling every drift
(:func:`lengthen`): the beam still makes its harmonic number of RF periods a
turn, so the longer ring is the design ring driven at a higher frequency.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from osprey_connectors.simulation.engines import (
    Linear,
    to_hardware,
    to_physics,
    wired_channels,
)
from osprey_connectors.simulation.engines import field as _slot

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey_connectors.simulation.engines import Calibration

#: The readout fields every monitor readback carries on its own axis, each at
#: its identity: a monitor that reports the true orbit position exactly, and
#: what each readout attribute reads on an element that does not carry it.
#: The key order is the order a monitor's error variables are declared in.
READOUT_IDENTITY: dict[str, float] = {
    "offset": 0.0,
    "gain": 1.0,
    "noise": 0.0,
    "polarity": 1.0,
}

#: The supply fields a magnet setpoint carries, each at its identity: a supply
#: that delivers exactly what it was commanded. ``polarity`` is the way the
#: supply is wired, apart from its calibration error.
SUPPLY_IDENTITY: dict[str, float] = {"cal_factor": 1.0, "cal_offset": 0.0, "polarity": 1.0}

_SUPPLY_PREFIX = "supply_"

#: What separates a wired address from a field in an error name.
ERROR_SEPARATOR = "/"

#: The roll a monitor carries once, at its identity.
ROLL = "roll"
ROLL_IDENTITY = 0.0

#: The wiring signal of a turn-by-turn monitor's sum array, the record that
#: carries the monitor's sum gain.
SUM_SIGNAL = "turn_sum"
#: The one error field a sum record carries, and its identity: a monitor
#: whose sum reads the beam at the ring's own sum per unit charge.
SUM_GAIN = "gain"
SUM_GAIN_IDENTITY = 1.0
#: The element attribute that holds a monitor's sum gain.
SUM_GAIN_ATTRIBUTE = "readout_gain_sum"
#: The error field of a pickup's button gain is this and the button's number,
#: from 1; the sum record of a monitor that states a pickup carries one per
#: button.
BUTTON_GAIN_PREFIX = "button_"
#: A button that reads the beam as its pickup states it.
BUTTON_GAIN_IDENTITY = 1.0
#: The element attribute of a button's gain is this and the button's number.
BUTTON_GAIN_ATTRIBUTE_PREFIX = "readout_gain_button_"

#: Engine attribute -> the supply calibration fields a setpoint on it carries.
#: A magnet supply takes both. A cavity setpoint takes the one that names a
#: real error of it: a frequency offset, a voltage scale error, a phase
#: (time lag) offset.
SUPPLY_FIELDS: dict[str, tuple[str, ...]] = {
    "PolynomB": ("cal_factor", "cal_offset", "polarity"),
    "PolynomA": ("cal_factor", "cal_offset", "polarity"),
    "KickAngle": ("cal_factor", "cal_offset", "polarity"),
    "Frequency": ("cal_offset",),
    "Voltage": ("cal_factor",),
    "TimeLag": ("cal_offset",),
}

MIN_MONITOR_GAIN = 0.1
MAX_MONITOR_GAIN = 10.0
MAX_MONITOR_ROLL_RAD = 0.1
#: A button's gain, inclusive: 0 is a dead button.
BUTTON_GAIN_BOUNDS: tuple[float, float] = (0.0, MAX_MONITOR_GAIN)
#: A factor beyond 5x is never a real calibration error. A factor states no
#: sign: a supply wired the wrong way is its ``polarity``.
MAX_CALIBRATION_FACTOR = 5.0

#: Error field -> its inclusive (min, max). A field absent here is bounded by
#: well-formedness alone.
ERROR_BOUNDS: dict[str, tuple[float, float]] = {
    "gain": (MIN_MONITOR_GAIN, MAX_MONITOR_GAIN),
    "noise": (0.0, math.inf),
    ROLL: (-MAX_MONITOR_ROLL_RAD, MAX_MONITOR_ROLL_RAD),
    "cal_factor": (0.0, MAX_CALIBRATION_FACTOR),
}

#: The misalignment fields of an element error, each at its identity.
MISALIGNMENT_IDENTITY: dict[str, float] = {"dx": 0.0, "dy": 0.0, "roll": 0.0}

#: The largest transverse offset an element error may state, in metres. A guard
#: against a value typed in the wrong unit, not a physical aperture: it leaves
#: room to move a vacuum chamber's wall to the beam.
MAX_ELEMENT_OFFSET_M = 0.02
#: The largest roll an element error may state, in radians.
MAX_ELEMENT_ROLL_RAD = 0.1

#: Misalignment field -> its inclusive (min, max).
MISALIGNMENT_BOUNDS: dict[str, tuple[float, float]] = {
    "dx": (-MAX_ELEMENT_OFFSET_M, MAX_ELEMENT_OFFSET_M),
    "dy": (-MAX_ELEMENT_OFFSET_M, MAX_ELEMENT_OFFSET_M),
    ROLL: (-MAX_ELEMENT_ROLL_RAD, MAX_ELEMENT_ROLL_RAD),
}

#: Multipole error field prefix -> the polynomial it adds to.
MULTIPOLE_PREFIXES: dict[str, str] = {"dB": "PolynomB", "dA": "PolynomA"}

#: The polynomial indices an element error may name: ``dB0`` (dipole) to
#: ``dB9`` (twenty-pole), and the same for ``dA``.
MULTIPOLE_INDICES: range = range(10)

#: A multipole delta is bounded by well-formedness alone (finite); its scale
#: is the polynomial index's own.
MULTIPOLE_BOUNDS: tuple[float, float] = (-math.inf, math.inf)

#: What a slot's ``scope`` says it is keyed by.
ADDRESS_SCOPE = "address"
ELEMENT_SCOPE = "element"
LATTICE_SCOPE = "lattice"
#: The scope of a monitor's ``roll``: keyed by the monitor element, which no
#: element error is keyed by.
MONITOR_SCOPE = "monitor"

#: What stands in for an address in the name of an error of the lattice itself.
LATTICE = "lattice"
#: The ring-length error's field, and its error name.
CIRCUMFERENCE_FIELD = "circumference_error"
CIRCUMFERENCE_ERROR = f"{LATTICE}{ERROR_SEPARATOR}{CIRCUMFERENCE_FIELD}"
#: The largest ring-length error a scenario may state, in metres.
MAX_CIRCUMFERENCE_ERROR_M = 0.1

_MULTIPOLE_PREFIX = "error_"

#: The engine's settings block, and its key that lists the elements carrying
#: element errors whether or not a wiring record binds them.
SETTINGS_BLOCK = "pyat"
ERROR_ELEMENTS_KEY = "error_elements"

#: The keys one ``error_elements`` item may carry.
_ERROR_ELEMENT_KEYS: frozenset[str] = frozenset({"element", "multipoles"})

#: A polarity is a direction: it lands exactly on one of these two values.
POLARITY_OPTIONS: tuple[float, float] = (-1.0, 1.0)

#: The subkey that makes a reading's noise stream its own.
NOISE_SUBKEY = b":readout_noise"

_AXES = ("x", "y")


def rolled(x: Any, y: Any, roll: float) -> tuple[Any, Any]:
    """The beam position ``(x, y)`` as a monitor rolled by ``roll`` sees it.

    The pair is the beam position in the deck's unit. A positive roll, in
    radians about the beam axis, rotates it counterclockwise
    (``[[cos, -sin], [sin, cos]]``), so a roll of pi/2 reads a purely
    horizontal position as purely vertical.

    Args:
        x: Horizontal beam position at the monitor.
        y: Vertical beam position at the monitor.
        roll: The monitor's roll, in radians.

    Returns:
        The turned ``(x, y)``, in the unit of the input; arrays for arrays.
    """
    return (
        math.cos(roll) * x - math.sin(roll) * y,
        math.sin(roll) * x + math.cos(roll) * y,
    )


def bpm_read(
    x: float,
    y: float,
    *,
    offset_x: float,
    offset_y: float,
    gain_x: float,
    gain_y: float,
    polarity_x: float,
    polarity_y: float,
    cal_x: float,
    cal_y: float,
    noise_x: float,
    noise_y: float,
    normal_x: float,
    normal_y: float,
) -> tuple[Any, Any]:
    """One monitor's reading of a true (x, y) position the roll has already turned.

    Subtract the offset, apply the calibration error and the polarity, add
    noise, then apply the gain -- in that order, so the noise is added before
    the gain multiply, as pySC does.

    Every length -- the true position, the offsets, the noise widths and the
    reading -- is in the unit the monitor publishes. The formula is
    scale-free, so one unit throughout is the whole requirement. The roll
    acts before this, on the beam position (:func:`rolled`).

    Args:
        x: True horizontal position at the monitor, after the roll.
        y: True vertical position at the monitor, after the roll.
        offset_x: Horizontal offset.
        offset_y: Vertical offset.
        gain_x: Horizontal gain, multiplied in last.
        gain_y: Vertical gain, multiplied in last.
        polarity_x: Horizontal polarity, +1.0 or -1.0.
        polarity_y: Vertical polarity, +1.0 or -1.0.
        cal_x: Horizontal calibration error, applied as ``1 + cal_x``.
        cal_y: Vertical calibration error, applied as ``1 + cal_y``.
        noise_x: Standard deviation of the horizontal noise.
        noise_y: Standard deviation of the vertical noise.
        normal_x: The standard normal draw the horizontal noise scales.
        normal_y: The standard normal draw the vertical noise scales.

    Returns:
        ``(reading_x, reading_y)`` in the unit the monitor publishes: floats
        for float positions, arrays for arrays of positions.
    """
    reading_x = (x - offset_x) * (1.0 + cal_x) * polarity_x + noise_x * normal_x
    reading_y = (y - offset_y) * (1.0 + cal_y) * polarity_y + noise_y * normal_y

    reading_x *= gain_x
    reading_y *= gain_y

    return reading_x, reading_y


def magnet_cal(
    setpoint: float, *, factor: float = 1.0, offset: float = 0.0, polarity: float = 1.0
) -> float:
    """The value a supply delivers when ``setpoint`` is commanded.

    Args:
        setpoint: The commanded value, in the hardware unit.
        factor: Multiplicative calibration error; ``1.3`` is a 30% error.
        offset: Additive calibration error, in the unit of ``setpoint``.
        polarity: ``-1.0`` for a supply wired the wrong way, else ``1.0``.

    Returns:
        ``(setpoint * factor + offset) * polarity``.
    """
    return (setpoint * factor + offset) * polarity


def supply_attribute(setpoint: str, field: str) -> str:
    """The element attribute that holds one field of a setpoint's supply calibration.

    No pyAT pass method reads it, so a calibration on the element never moves
    the orbit by itself.

    Args:
        setpoint: The setpoint's address.
        field: ``cal_factor``, ``cal_offset`` or ``polarity``.

    Returns:
        ``supply_<field>[<setpoint>]``.
    """
    return f"{_SUPPLY_PREFIX}{field}[{setpoint}]"


def supply_calibration(element: Any, setpoint: str) -> dict[str, float]:
    """:func:`magnet_cal`'s keywords for one setpoint, as ``element`` holds them.

    Args:
        element: The deck element the setpoint's calibration sits on.
        setpoint: The setpoint's address.

    Returns:
        ``factor``, ``offset`` and ``polarity``, each at identity where the
        element carries none.
    """
    return {
        keyword: float(getattr(element, supply_attribute(setpoint, field), SUPPLY_IDENTITY[field]))
        for keyword, field in (
            ("factor", "cal_factor"),
            ("offset", "cal_offset"),
            ("polarity", "polarity"),
        )
    }


def multipole_attribute(attribute: str, index: int) -> str:
    """The element attribute that holds a multipole error on one polynomial coefficient.

    No pyAT pass method reads it; the delta itself sits in the polynomial,
    and this attribute is what lets a setpoint write keep it.

    Args:
        attribute: ``PolynomB`` or ``PolynomA``.
        index: The coefficient's index.

    Returns:
        ``error_<attribute>[<index>]``.
    """
    return f"{_MULTIPOLE_PREFIX}{attribute}[{index}]"


def multipole_error(element: Any, attribute: str, index: int | None) -> float:
    """The multipole delta ``element`` holds on ``attribute[index]``; 0 where it holds none."""
    if index is None or attribute not in MULTIPOLE_PREFIXES.values():
        return 0.0
    return float(getattr(element, multipole_attribute(attribute, index), 0.0))


def multipole_field(field: str) -> tuple[str, int] | None:
    """``(attribute, index)`` a multipole error field names, or ``None`` for any other field.

    ``dB2`` is ``("PolynomB", 2)``; an index outside :data:`MULTIPOLE_INDICES`
    is no multipole field.
    """
    prefix, digits = field[:2], field[2:]
    attribute = MULTIPOLE_PREFIXES.get(prefix)
    if attribute is None or not digits.isdigit() or str(int(digits)) != digits:
        return None
    index = int(digits)
    return (attribute, index) if index in MULTIPOLE_INDICES else None


@dataclass(frozen=True)
class ErrorSlot:
    """One error a model declares: what it perturbs and the field.

    Attributes:
        address: The wired address, or the element name for an element error.
        field: The error field, such as ``offset``, ``cal_factor``, ``dx`` or
            ``dB2``.
        value_range: The inclusive ``(min, max)`` a value must lie in, or
            ``None`` where only well-formedness bounds it.
        options: The exact values a value must equal one of, or ``None``
            where the field is not an enumeration.
        element: The element the address is wired to (its first slice's);
            the element itself for an element error.
        scope: ``address`` for an error keyed by a wired address,
            ``element`` for an element error keyed by the element's name,
            ``monitor`` for a monitor's roll keyed by the monitor element,
            ``lattice`` for an error of the lattice itself.
    """

    address: str
    field: str
    value_range: tuple[float, float] | None
    options: tuple[float, ...] | None = None
    element: str | None = None
    scope: str = ADDRESS_SCOPE


def _first_element(record: Any) -> str | None:
    slices = _slot(record, "slices")
    element = _slot(slices[0], "element") if slices else _slot(record, "element")
    return None if element is None else str(element)


def _bound_elements(record: Any) -> list[str]:
    slices = _slot(record, "slices")
    if slices:
        return [str(_slot(item, "element")) for item in slices if _slot(item, "element")]
    element = _slot(record, "element")
    return [] if element is None else [str(element)]


class ErrorElementsError(ValueError):
    """A model's ``error_elements`` list that no roster can be built from."""


def error_elements(settings: Any) -> tuple[dict[str, bool], list[str]]:
    """The elements a model's settings declare as error-bearing, and what is wrong with the list.

    ``settings`` is the model's, ``{pyat: {error_elements: [...]}}``. Each
    item is ``{element: <name>, multipoles: <bool>}``: the element carries
    ``dx``, ``dy`` and ``roll``, and with ``multipoles: true`` also ``dB<n>``
    and ``dA<n>``. ``multipoles`` is ``false`` when omitted. No deck is read.

    Args:
        settings: The model's settings, or ``None``.

    Returns:
        ``(declared, problems)``: element name -> whether it carries the
        multipole slots, in list order, and one line per item that is not of
        that shape or names an element a second time. A malformed item
        declares nothing; an element named twice carries the multipole slots
        when either item says so.
    """
    declared: dict[str, bool] = {}
    problems: list[str] = []
    block = _slot(settings, SETTINGS_BLOCK)
    items = block.get(ERROR_ELEMENTS_KEY) if isinstance(block, Mapping) else None
    if items is None:
        return declared, problems
    key = f"settings key {SETTINGS_BLOCK}.{ERROR_ELEMENTS_KEY}"
    if not isinstance(items, (list, tuple)):
        return declared, [f"{key} is not a list"]
    for position, item in enumerate(items):
        where = f"{key}[{position}]"
        if not isinstance(item, Mapping):
            problems.append(f"{where} is {item!r}, not a map")
            continue
        if unknown := sorted(str(name) for name in set(item) - _ERROR_ELEMENT_KEYS):
            problems.append(f"{where} carries unknown keys {', '.join(unknown)}")
            continue
        element = item.get("element")
        multipoles = item.get("multipoles", False)
        if not isinstance(element, str) or not element:
            problems.append(f"{where} names element {element!r}, not a name")
            continue
        if not isinstance(multipoles, bool):
            problems.append(f"{where} has multipoles {multipoles!r}, not true or false")
            continue
        if element in declared:
            problems.append(f"{where} names element {element} a second time")
        declared[element] = declared.get(element, False) or multipoles
    return declared, problems


def error_variables(wiring: Iterable[Any], settings: Any = None) -> dict[str, ErrorSlot]:
    """Every error a model built from ``wiring`` and ``settings`` declares, by error name.

    An error name is ``<address>/<field>`` or, for an element error or a
    monitor's roll, ``<element>/<field>``. A monitor readback (an engine
    ``axis`` and no ``attribute``) carries ``offset``, ``gain``, ``noise`` and
    ``polarity`` on its own axis; each monitor element read so carries one
    ``roll``, of ``monitor`` scope and keyed by the element's name. A monitor has one readback per
    axis: a second address of the same reading is stated under the record's
    ``also``, which this engine never sees. A turn-by-turn monitor's sum
    record (an engine ``signal`` of :data:`SUM_SIGNAL`) carries ``gain``, the
    monitor's sum gain; where two records read one monitor's sum, the first
    carries it. Where the settings' turn-by-turn block states a pickup for
    the monitor, that record also carries one gain per button,
    ``button_1`` to ``button_<N>``. A setpoint (``direction: write``) on ``PolynomB`` or
    ``KickAngle`` carries ``cal_factor``, ``cal_offset`` and ``polarity``; a cavity setpoint
    carries one of the two (:data:`SUPPLY_FIELDS`): ``cal_offset`` on
    ``Frequency`` and on ``TimeLag``, ``cal_factor`` on ``Voltage``.

    Every element a record that is no monitor reading binds (its ``element``
    or each of its ``slices``) carries ``dx``, ``dy`` and ``roll``; one bound
    on ``PolynomB`` or ``PolynomA`` also carries ``dB<n>`` and ``dA<n>`` for
    every ``n`` of :data:`MULTIPOLE_INDICES`. An element the settings declare
    (:func:`error_elements`) carries the same slots whether or not a record
    binds it, the multipole ones when its item states ``multipoles: true``; an
    element both bound and declared carries the union. These slots are of
    ``element`` scope and keyed by the element's name. An element whose name
    is also a wired address carries none, so the two keyings never share a
    name, and neither does a wired monitor's element, whether it is read by
    position or turn by turn only (a record whose ``signal`` is one of
    :data:`~osprey.simulation.engines.pyat_turn_settings.MONITOR_SIGNALS`). A record that only
    reads the beam at an element, its charge, gives that element none. A model that is not
    ``single_pass`` also carries the one ``lattice``-scope slot,
    :data:`CIRCUMFERENCE_ERROR`. Nothing is imported and no deck is read.

    Args:
        wiring: The model's wiring records, each with its ``direction``.
        settings: The model's settings, ``{pyat: {...}}``, or ``None``.

    Returns:
        Error name -> its slot, sorted by name.

    Raises:
        ErrorElementsError: the settings' ``error_elements`` list is
            malformed or names an element twice, or it declares an element
            that can carry no element error (a wired monitor's element, or
            one named like a wired address).
        ValueError: two records read the same axis of one monitor element.
    """
    declared, problems = error_elements(settings)
    if problems:
        raise ErrorElementsError(problems[0])
    slots: dict[str, ErrorSlot] = {}
    monitors: dict[str, dict[str, str]] = {}
    sums: dict[str, str] = {}
    magnets: dict[str, bool] = {}
    addresses: set[str] = set()

    def declare(address: str, field: str, element: str) -> None:
        if field == "polarity":
            slot = ErrorSlot(address, field, None, POLARITY_OPTIONS, element)
        else:
            slot = ErrorSlot(address, field, ERROR_BOUNDS.get(field), element=element)
        slots[f"{address}{ERROR_SEPARATOR}{field}"] = slot

    from osprey.simulation.engines.pyat_turn_settings import (
        ELEMENT_CHARGE,
        MONITOR_SIGNALS,
        SHOT_FAULT,
        stated_counts,
    )

    turn_monitors: set[str] = set()
    for record in wired_channels(wiring):
        if _slot(record, "held") or _slot(record, "mixed"):
            continue
        address = str(_slot(record, "address"))
        addresses.add(address)
        block = _slot(record, "engine")
        attribute = _slot(block, "attribute")
        axis = _slot(block, "axis")
        element = _first_element(record)
        if element is None:
            continue
        signal = _slot(block, "signal")
        if signal == SUM_SIGNAL:
            sums.setdefault(element, address)
        if signal in MONITOR_SIGNALS:
            turn_monitors.add(element)
            continue
        if signal in (ELEMENT_CHARGE, SHOT_FAULT):
            continue
        if not (attribute is None and axis in _AXES):
            polynomial = attribute in MULTIPOLE_PREFIXES.values()
            for bound in _bound_elements(record):
                magnets[bound] = magnets.get(bound, False) or polynomial
        if attribute is None and axis in _AXES:
            first = monitors.setdefault(element, {}).setdefault(str(axis), address)
            if first != address:
                raise ValueError(
                    f"{first} and {address} both read {axis} of monitor {element}, which has "
                    f"one reading per axis; state {address} under `also` of {first}'s record"
                )
        elif _slot(record, "direction") == "write":
            for field in SUPPLY_FIELDS.get(attribute, ()):
                declare(address, field, element)
    for element, axes in monitors.items():
        for address in axes.values():
            for field in READOUT_IDENTITY:
                declare(address, field, element)
        slots[f"{element}{ERROR_SEPARATOR}{ROLL}"] = ErrorSlot(
            element, ROLL, ERROR_BOUNDS.get(ROLL), element=element, scope=MONITOR_SCOPE
        )
    ring_buttons, monitor_buttons = stated_counts(settings)
    for element, address in sums.items():
        declare(address, SUM_GAIN, element)
        for number in range(1, (monitor_buttons.get(element, ring_buttons) or 0) + 1):
            slots[f"{address}{ERROR_SEPARATOR}{button_field(number)}"] = ErrorSlot(
                address, button_field(number), BUTTON_GAIN_BOUNDS, element=element
            )
    monitors_seen = {*monitors, *turn_monitors}
    slotless = sorted(e for e in declared if e in addresses or e in monitors_seen)
    if slotless:
        raise ErrorElementsError(
            f"settings key {SETTINGS_BLOCK}.{ERROR_ELEMENTS_KEY} names {', '.join(slotless)}, "
            "which can carry no element error: a wired monitor's element takes its readout "
            "errors, and an element named like a wired address takes none"
        )
    for element, polynomial in declared.items():
        magnets[element] = magnets.get(element, False) or polynomial
    for element, polynomial in magnets.items():
        if element in addresses or element in monitors_seen:
            continue
        for field, bounds in MISALIGNMENT_BOUNDS.items():
            slots[f"{element}{ERROR_SEPARATOR}{field}"] = ErrorSlot(
                element, field, bounds, element=element, scope=ELEMENT_SCOPE
            )
        if not polynomial:
            continue
        for prefix in MULTIPOLE_PREFIXES:
            for index in MULTIPOLE_INDICES:
                field = f"{prefix}{index}"
                slots[f"{element}{ERROR_SEPARATOR}{field}"] = ErrorSlot(
                    element, field, MULTIPOLE_BOUNDS, element=element, scope=ELEMENT_SCOPE
                )
    block = _slot(settings, SETTINGS_BLOCK)
    if not (isinstance(block, Mapping) and block.get("solve") == "single_pass"):
        slots[CIRCUMFERENCE_ERROR] = ErrorSlot(
            LATTICE,
            CIRCUMFERENCE_FIELD,
            (-MAX_CIRCUMFERENCE_ERROR_M, MAX_CIRCUMFERENCE_ERROR_M),
            scope=LATTICE_SCOPE,
        )
    return dict(sorted(slots.items()))


def lengthen(lattice: Any, error_m: float) -> None:
    """Make a ring ``error_m`` longer by scaling every drift by one factor.

    The magnets keep their lengths and their fields, so the optics are the
    design's to first order and the only thing that moves is the ring's
    length against its RF wavelength.

    Args:
        lattice: The model's own lattice, written in place.
        error_m: The ring-length error, in metres; negative shortens.

    Raises:
        ValueError: the lattice holds no drift to take the error.
    """
    import at

    drifts = [element for element in lattice if isinstance(element, at.Drift)]
    total = sum(float(element.Length) for element in drifts)
    if total <= 0.0:
        raise ValueError(f"{CIRCUMFERENCE_ERROR}: the deck holds no drift to take the error")
    factor = 1.0 + error_m / total
    for element in drifts:
        element.Length = float(element.Length) * factor


@dataclass(frozen=True)
class _Plane:
    """One plane of a monitor: its address and its conversion to the published unit.

    Attributes:
        address: The reading's address; ``None`` on a plane no record reads.
        calibration: Published unit to the deck's unit; ``None`` when they
            are the same.
        inverse: The deck's unit back to the published one, or ``None``
            where the record states none.
    """

    address: str | None
    calibration: Calibration | None
    inverse: Calibration | None


#: The plane of a monitor no record reads: no address, published in the deck's unit.
_UNREAD = _Plane(None, None, None)


_MONITORS: weakref.WeakKeyDictionary[Any, dict[str, dict[str, _Plane]]] = (
    weakref.WeakKeyDictionary()
)
""":func:`_monitors` per model. A model's variable set is fixed once it is
built, so the map is too; a rebuilt model is a new key."""


def _monitors(model: Any) -> dict[str, dict[str, _Plane]]:
    """Each monitor element's planes, axis -> plane, from the model's variables."""
    cached = _MONITORS.get(model)
    if cached is not None:
        return cached
    monitors: dict[str, dict[str, _Plane]] = {}
    for address, variable in model.supported_variables.items():
        axis = getattr(variable, "axis", None)
        element = getattr(variable, "element_name", None)
        if not getattr(variable, "read_only", False) or axis not in _AXES or element is None:
            continue
        monitors.setdefault(str(element), {})[axis] = _Plane(
            address,
            getattr(variable, "calibration", None),
            getattr(variable, "inverse", None),
        )
    _MONITORS[model] = monitors
    return monitors


def _readout_errors(element: Any) -> dict[str, float]:
    """:func:`bpm_read`'s error keywords and the roll as ``element`` holds them, identity where absent."""
    errors = {
        f"{field}_{axis}": float(getattr(element, f"readout_{field}_{axis}", identity))
        for field, identity in READOUT_IDENTITY.items()
        for axis in _AXES
    }
    errors[ROLL] = float(getattr(element, f"readout_{ROLL}", ROLL_IDENTITY))
    return errors


def button_field(number: int) -> str:
    """The error field of button ``number``'s gain, the first button 1."""
    return f"{BUTTON_GAIN_PREFIX}{number}"


def button_attribute(number: int) -> str:
    """The element attribute that holds button ``number``'s gain."""
    return f"{BUTTON_GAIN_ATTRIBUTE_PREFIX}{number}"


def button_gains(
    element: Any, buttons: int, base: Sequence[float] | None = None
) -> list[float] | None:
    """The gain each button reads the beam with, or ``None`` where every one is 1.

    Args:
        element: A monitor's deck element, which holds the button gain
            errors.
        buttons: How many buttons its pickup has.
        base: The base value of each button's gain the model states, in
            order; ``None`` for a monitor that states none, every base 1.

    Returns:
        Each button's base times its error in order, the error 1 for a
        button the element holds none for; ``None`` where all are 1.
    """
    gains = [
        float(getattr(element, button_attribute(number), BUTTON_GAIN_IDENTITY))
        for number in range(1, buttons + 1)
    ]
    if base is not None:
        gains = [float(level) * gain for level, gain in zip(base, gains, strict=True)]
    return None if all(gain == BUTTON_GAIN_IDENTITY for gain in gains) else gains


def sum_gain(element: Any, base: float = SUM_GAIN_IDENTITY) -> float:
    """The factor on the beam sum a monitor reads: its base times its error.

    Args:
        element: A monitor's deck element, which holds the sum gain error;
            1 where it holds none.
        base: The base value of the sum gain the model states; 1 for a
            monitor that states none.

    Returns:
        The factor on the beam sum that monitor reads.
    """
    return float(base) * float(getattr(element, SUM_GAIN_ATTRIBUTE, SUM_GAIN_IDENTITY))


def _normal(address: str | None, width: float, t_ms: int | float) -> float:
    """The standard normal draw of ``address``'s noise at ``t_ms``.

    0 where there is no address or no noise to scale, which leaves the
    reading exact.
    """
    if address is None or width == 0.0:
        return 0.0
    import numpy as np

    from osprey_connectors.simulation.series import channel_key_bytes, keyed_normals

    key = channel_key_bytes(address) + NOISE_SUBKEY
    return float(keyed_normals(key, np.asarray([t_ms]))[0])


def _each(convert: Any, curves: tuple[Calibration | None, ...], value: Any) -> Any:
    """``convert`` applied to a float, or to every sample of an array.

    A linear curve converts an array in one step; a table is looked up
    sample by sample.
    """
    import numpy as np

    if np.ndim(value) == 0:
        return convert(float(value))
    if all(curve is None or isinstance(curve, Linear) for curve in curves):
        return np.asarray(convert(np.asarray(value, dtype=np.float64)), dtype=np.float64)
    return np.array([convert(float(sample)) for sample in value], dtype=np.float64)


def _published(plane: _Plane, physics: Any) -> Any:
    """A position in the deck's unit, in the unit ``plane`` publishes."""
    if plane.calibration is None and plane.inverse is None:
        return physics
    return _each(
        lambda value: to_hardware(plane.calibration, plane.inverse, value),
        (plane.calibration, plane.inverse),
        physics,
    )


def _physics(plane: _Plane, published: Any) -> Any:
    """A position in the unit ``plane`` publishes, in the deck's unit."""
    if plane.calibration is None:
        return published
    return _each(
        lambda value: to_physics(plane.calibration, value), (plane.calibration,), published
    )


def _chain(
    planes: Mapping[str, _Plane],
    errors: Mapping[str, float],
    x: Any,
    y: Any,
    normal_x: Any,
    normal_y: Any,
) -> tuple[Any, Any]:
    """One monitor's reading of the pair ``(x, y)``, each in the unit its plane publishes.

    The one chain every reading of a monitor runs. The roll turns the pair in
    the deck's unit, through each plane's own conversion; :func:`bpm_read`
    then subtracts the offset, applies the polarity, adds the noise and
    multiplies by the gain, on the published pair. An unrolled monitor never
    leaves its published unit. Floats or arrays, sample for sample.

    Args:
        planes: The monitor's ``x`` and ``y`` planes; a plane no record reads
            is published in the deck's unit.
        errors: :func:`_readout_errors` of the monitor's element.
        x: The horizontal position, in the unit plane ``x`` publishes.
        y: The vertical position, in the unit plane ``y`` publishes.
        normal_x: The standard normal draw the horizontal noise scales.
        normal_y: The standard normal draw the vertical noise scales.

    Returns:
        ``(reading_x, reading_y)``, each in its plane's published unit.
    """
    plane_x, plane_y = planes.get("x", _UNREAD), planes.get("y", _UNREAD)
    roll = errors[ROLL]
    if roll != ROLL_IDENTITY:
        turned_x, turned_y = rolled(_physics(plane_x, x), _physics(plane_y, y), roll)
        x, y = _published(plane_x, turned_x), _published(plane_y, turned_y)
    return bpm_read(
        x,
        y,
        **{keyword: value for keyword, value in errors.items() if keyword != ROLL},
        cal_x=0.0,
        cal_y=0.0,
        normal_x=normal_x,
        normal_y=normal_y,
    )


def readout(model: Any, values: Mapping[str, float], t_ms: int | float) -> dict[str, float]:
    """What each monitor reports for the positions in ``values``.

    Every monitor element with a reading in ``values`` is read once, on its
    (x, y) pair, through the monitor's chain (:func:`_chain`): the roll turns
    the pair in the deck's unit, through each plane's own conversion, and
    :func:`bpm_read` then applies the element's other readout attributes, no
    calibration error, and noise drawn per address at ``t_ms``, to the
    published pair. A monitor with one reading only reads its other plane as
    exactly on axis. An unrolled monitor never leaves its published unit.

    Args:
        model: The model the readings belong to: its ``supported_variables``
            say which addresses are a monitor's (a read-only variable with an
            ``element_name`` and an ``axis``), and its ``simulator`` holds the
            elements the errors are read from.
        values: Positions by address, in the unit each monitor publishes --
            the solved truth plus any beam motion.
        t_ms: The time of the reading, in epoch milliseconds; the noise is a
            pure function of it.

    Returns:
        One reading per address in ``values``; an address that is no monitor's
        passes through unchanged.

    Raises:
        ValueError: ``values`` holds one reading of a monitor that has two;
            a roll mixes the planes, so the other cannot be guessed.
    """
    read = dict(values)
    for element_name, planes in sorted(_monitors(model).items()):
        addresses = sorted(str(plane.address) for plane in planes.values())
        missing = [address for address in addresses if address not in values]
        if len(missing) == len(planes):
            continue
        if missing:
            raise ValueError(
                f"monitor {element_name!r} is read on {addresses}; "
                f"values hold no reading of {missing}"
            )
        errors = _readout_errors(model.simulator.element(element_name))
        x_address = planes["x"].address if "x" in planes else None
        y_address = planes["y"].address if "y" in planes else None
        reading_x, reading_y = _chain(
            planes,
            errors,
            0.0 if x_address is None else float(values[x_address]),
            0.0 if y_address is None else float(values[y_address]),
            _normal(x_address, errors["noise_x"], t_ms),
            _normal(y_address, errors["noise_y"], t_ms),
        )
        if x_address is not None:
            read[x_address] = float(reading_x)
        if y_address is not None:
            read[y_address] = float(reading_y)
    return read


def monitor_reads(
    model: Any,
    element_name: str,
    x: Any,
    y: Any,
    *,
    normals: Any = None,
) -> tuple[Any, Any]:
    """What one monitor reads of beam positions handed in the deck's unit.

    The monitor's chain (:func:`_chain`) on positions that are no served
    orbit reading -- a turn-by-turn ring's turn arrays. The errors are the
    ones the monitor's orbit readings carry, read off the same element, so a
    error stated once acts on both. Each position goes to the unit its
    plane's orbit reading publishes, where the offset and the noise width
    are stated, through the chain, and back to the deck's unit. A monitor
    with no error reads the positions as given, unconverted.

    Args:
        model: The model the monitor belongs to, as for :func:`readout`.
        element_name: The monitor's element.
        x: The horizontal beam positions, in the deck's unit; a float or an
            array.
        y: The vertical beam positions, shaped like ``x``.
        normals: Called with ``"x"`` or ``"y"``, returns that plane's
            standard normal draws, shaped like ``x``; called only for a plane
            whose noise width is not 0. ``None`` draws no noise.

    Returns:
        ``(reading_x, reading_y)`` in the deck's unit, shaped like the input.
    """
    errors = _readout_errors(model.simulator.element(element_name))
    identity = {
        **{f"{name}_{axis}": value for name, value in READOUT_IDENTITY.items() for axis in _AXES},
        ROLL: ROLL_IDENTITY,
    }
    if errors == identity:
        return x, y
    planes = _monitors(model).get(element_name, {})
    plane_x, plane_y = planes.get("x", _UNREAD), planes.get("y", _UNREAD)

    def normal(axis: str) -> Any:
        if normals is None or errors[f"noise_{axis}"] == 0.0:
            return 0.0
        return normals(axis)

    reading_x, reading_y = _chain(
        planes, errors, _published(plane_x, x), _published(plane_y, y), normal("x"), normal("y")
    )
    return _physics(plane_x, reading_x), _physics(plane_y, reading_y)


__all__ = [
    "BUTTON_GAIN_ATTRIBUTE_PREFIX",
    "BUTTON_GAIN_BOUNDS",
    "BUTTON_GAIN_IDENTITY",
    "BUTTON_GAIN_PREFIX",
    "CIRCUMFERENCE_ERROR",
    "ELEMENT_SCOPE",
    "ERROR_ELEMENTS_KEY",
    "ErrorElementsError",
    "LATTICE_SCOPE",
    "MONITOR_SCOPE",
    "MAX_CIRCUMFERENCE_ERROR_M",
    "MISALIGNMENT_BOUNDS",
    "MULTIPOLE_INDICES",
    "READOUT_IDENTITY",
    "SUM_GAIN",
    "SUM_GAIN_ATTRIBUTE",
    "SUM_GAIN_IDENTITY",
    "SUM_SIGNAL",
    "SUPPLY_FIELDS",
    "SUPPLY_IDENTITY",
    "bpm_read",
    "error_elements",
    "lengthen",
    "magnet_cal",
    "monitor_reads",
    "multipole_attribute",
    "multipole_error",
    "multipole_field",
    "readout",
    "rolled",
    "button_attribute",
    "button_field",
    "button_gains",
    "sum_gain",
    "supply_attribute",
    "supply_calibration",
]
