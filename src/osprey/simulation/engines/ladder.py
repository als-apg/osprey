"""The ladder engine plug-in: a discrete device state its commands set, with no deck.

The plug-in wraps :class:`~osprey.simulation.engines.ladder_model.LadderModel`
for the ``osprey_connectors.simulation.engines`` group. A model using it names
no deck; its wiring records, its settings and its inputs are the whole device.

Each wiring record's engine block is ``{rung, signal}``: the ``rung`` one of
the settings' rungs and the ``signal`` one of:

* ``command`` -- the setpoint whose client write of a non-zero value takes the
  ladder to the rung;
* ``state`` -- the reading that shows the rung's bit, 1 or 0.

A rung has one of each at most, and one at least.

The settings sit under the key ``ladder``: ``rungs``, the rungs' names lowest
first (a view serves wiring records in no stated order, so the order is
stated here); ``bits``, ``cumulative`` (a press sets its rung's bit and every
bit below, and clears those above) or ``one_of`` (its rung's bit alone); and
the optional ``start``, the rung the device starts on, without which no bit
is set.

Each of the model's inputs is a channel that refuses the commands: its engine
block is ``{refused_while: <label>}``, and while the channel reads that label
a press does nothing. Every address, rung name and label is facility data;
this module names none.

The module states:

* :func:`locate` and :func:`prepare` -- refusals: there is no deck to read;
* :func:`describe` -- a record's engine_role and refresh from its ``signal``;
* :func:`describe_input` -- the check of one input's engine block;
* :func:`start_values` -- each command's start value, with no deck;
* :func:`build` -- the :class:`LadderModel` serving one model's wiring;
* :func:`take_inputs` -- what the refusal channels read, stored;
* :func:`advance`, :func:`client_write`, :func:`next_deadline` and
  :func:`emitted` -- the time contract, each delegating to the model;
* :data:`deckless_start_values` -- ``True``.

Per-record defects raise :class:`ValueError` from :func:`describe`; defects
across records or in the settings raise
:class:`~osprey_facility.errors.FacilityBuildError` naming the model from
:func:`start_values`, and again from :func:`build`. The model module imports
LUME, so it is imported inside :func:`build` alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

from osprey_connectors.simulation.engines import field
from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError
from osprey_facility.wiring_records import described_channel, one_input_channels

if TYPE_CHECKING:
    from osprey.simulation.engines.ladder_model import LadderModel

__all__ = [
    "advance",
    "build",
    "client_write",
    "deckless_start_values",
    "describe",
    "describe_input",
    "emitted",
    "locate",
    "next_deadline",
    "prepare",
    "start_values",
    "take_inputs",
]

#: ``start_values`` may be called with no deck.
deckless_start_values = True

ENGINE = "ladder"

COMMAND = "command"
STATE = "state"
SIGNALS = (COMMAND, STATE)

#: The ways the state bits follow the rung; the model module states the same
#: words, and this one is imported without it.
BITS = ("cumulative", "one_of")

REFUSED_WHILE = "refused_while"

_BLOCK_KEYS = frozenset({"rung", "signal"})
_SETTINGS_KEYS = frozenset({"rungs", "bits", "start"})
_SOURCES = (source_tree.path("models"),)
_ZERO = 0.0
_NOTHING_ACTIVE: Mapping[str, Any] = {}
_SETTINGS_REMEDY = (
    "state settings ladder: {rungs: [<lowest>, ...], bits: cumulative | one_of, start: <a rung>}"
)


@dataclass(frozen=True)
class _Entry:
    """One wiring record, read."""

    address: str
    rung: str
    signal: str
    default: Any = None


@dataclass(frozen=True)
class _Ladder:
    """The model's wiring and settings, resolved into the model's arguments."""

    rungs: tuple[tuple[str, str | None, str | None], ...]
    bits: str
    start: str | None


# -- locate and prepare --------------------------------------------------------------


def locate(deck: Any, element: str, *, model: str | None = None) -> tuple[float, float]:  # noqa: ARG001
    """Refuse: the ladder engine reads no deck, so it locates no element.

    Raises:
        FacilityBuildError: Always, ``engine-invalid`` on the model.
    """
    raise _model_stop(
        model or ENGINE,
        f"the ladder engine reads no deck, so it locates no element {element}",
        "wire the device by engine blocks naming a rung and a signal, not by element",
    )


def prepare(deck: Any, settings: Any, *, model: str | None = None) -> Any:  # noqa: ARG001
    """Refuse: the ladder engine reads no deck, so it has none to prepare.

    A deckless model is never prepared; this is reached only by a model that
    names a deck.

    Raises:
        FacilityBuildError: Always, ``engine-invalid`` on the model.
    """
    raise _model_stop(
        model or ENGINE,
        "the ladder engine reads no deck, so it prepares none",
        "drop the model's deck",
    )


# -- describe ------------------------------------------------------------------------


def describe(wiring_record: Any) -> Mapping[str, Any]:
    """Say what a wiring record is, from the ``signal`` of its engine block.

    A ``command`` is a ``setpoint`` refreshed by ``pass`` and carries the
    ``command`` mark: a write to it asks for its rung. A ``state`` is an
    ``output`` refreshed by ``event``. No record has a plane.

    Args:
        wiring_record: One wiring record, read by key or by attribute.

    Returns:
        ``{engine_role, plane, refresh, kind}``, the ``kind`` the signal; a
        ``command`` also carries ``marks``.

    Raises:
        ValueError: Naming the record's address, for an engine block that
            names no known signal or no rung, or carries any other key.
    """
    entry = _read(described_channel(wiring_record))
    if entry.signal == COMMAND:
        return {
            "engine_role": "setpoint",
            "plane": None,
            "refresh": "pass",
            "kind": COMMAND,
            "marks": ["command"],
        }
    return {"engine_role": "output", "plane": None, "refresh": "event", "kind": STATE}


def describe_input(input_record: Any) -> Mapping[str, Any]:
    """Check one input: a channel that refuses the commands while it reads a label.

    Args:
        input_record: The input's ``{address, engine}`` record.

    Returns:
        ``{refused_while: <label>}``, the label a string or a number.

    Raises:
        ValueError: An engine block that is not ``{refused_while: <label>}``
            with a text or a number for the label. A label YAML reads as true
            or false (``On``, ``Off``, ``Yes``, ``No`` unquoted) is neither.
    """
    block = field(input_record, "engine")
    if not isinstance(block, Mapping) or set(block) != {REFUSED_WHILE}:
        raise ValueError(
            f"a ladder input states engine: {{{REFUSED_WHILE}: <label>}} and nothing else"
        )
    label = block[REFUSED_WHILE]
    if isinstance(label, str) and label:
        return {REFUSED_WHILE: label}
    if _is_number(label):
        return {REFUSED_WHILE: float(label)}
    raise ValueError(
        f"{REFUSED_WHILE} must be a label or a number, not {label!r}; quote a label YAML"
        " reads as true or false"
    )


# -- start values --------------------------------------------------------------------


def start_values(
    deck: Any,
    wiring: Any,
    settings: Any,
    *,
    readbacks: Mapping[str, str | None] | None = None,  # noqa: ARG001
    value_types: Mapping[str, str] | None = None,  # noqa: ARG001
    shapes: Mapping[str, Any] | None = None,  # noqa: ARG001
) -> Mapping[str, Any]:
    """Each command's start value: zero.

    Readings have no start value here. The keyword arguments are the
    contract's and are not read.

    Args:
        deck: ``None``; the engine reads no deck.
        wiring: The model's wiring records, each read by key or by attribute.
        settings: The model's settings, the ladder under ``ladder``.

    Returns:
        ``{address: 0.0}`` for every ``command`` record.

    Raises:
        FacilityBuildError: ``engine-invalid``: on a record, for a defect
            :func:`describe` refuses; on the model, for a deck, missing or
            malformed settings, a record whose rung the settings do not
            state, a rung with two commands or two states or with neither, or
            a ``start`` that names no rung.
    """
    name = _model_name(list(wiring or ()))
    records = one_input_channels(wiring, engine=ENGINE)
    entries = []
    for record in records:
        try:
            entries.append(_read(record))
        except ValueError as error:
            raise FacilityBuildError(
                "engine-invalid",
                str(field(record, "id") or name),
                _SOURCES,
                "give the record an engine block the ladder engine describes",
                record_kind="wiring",
                detail=str(error),
            ) from None
    _ladder(name, entries, deck, settings)
    return {entry.address: _ZERO for entry in entries if entry.signal == COMMAND}


# -- build ---------------------------------------------------------------------------


def build(
    model: str,
    wiring: Iterable[Any],
    deck: Any,
    settings: Any,
    active: Mapping[str, Any] = _NOTHING_ACTIVE,
) -> LadderModel:
    """Build the ladder serving one model's wiring.

    Every record becomes one variable named by its address; commands are
    writable, states read-only. The ladder starts on the settings' ``start``
    rung. A command reads ``active[address]`` when ``active`` names it, else
    the record's ``default``, else zero; neither presses anything. The
    refusal channels and their labels arrive with the first
    :func:`take_inputs`, and until then nothing is refused.

    Args:
        model: The model's name.
        wiring: The model's wiring records, each read by key or by attribute.
        deck: ``None``; the engine reads no deck.
        settings: The model's settings, the ladder under ``ladder``.
        active: Start values by command address.

    Returns:
        The :class:`LadderModel`, at its start.

    Raises:
        ValueError: A record :func:`describe` refuses, or a key of ``active``
            that names no command of the wiring.
        FacilityBuildError: Each defect :func:`start_values` refuses on the
            model.
    """
    from osprey.simulation.engines.ladder_model import LadderModel, Rung

    entries = [_read(record) for record in one_input_channels(wiring, engine=ENGINE)]
    ladder = _ladder(model, entries, deck, settings)
    commands = {entry.address for entry in entries if entry.signal == COMMAND}
    stray = sorted(str(key) for key in active if key not in commands)
    if stray:
        raise ValueError(f"a key of active names no command of {model}: {', '.join(stray)}")
    return LadderModel(
        rungs=[Rung(name, command=command, state=state) for name, command, state in ladder.rungs],
        bits=ladder.bits,
        start=ladder.start,
        held={
            entry.address: float(active.get(entry.address, entry.default))
            for entry in entries
            if entry.signal == COMMAND and (entry.address in active or _is_number(entry.default))
        },
    )


# -- inputs and the time contract ----------------------------------------------------


def take_inputs(
    model: LadderModel,
    inputs: Iterable[tuple[Any, Any]],
    t_s: float,  # noqa: ARG001
    *,
    baseline: bool,  # noqa: ARG001
) -> None:
    """Store what each refusal channel reads, with the label it refuses under.

    Raises:
        ValueError: An input whose engine block :func:`describe_input` refuses.
    """
    model.take_inputs(
        (str(field(record, "address")), describe_input(record)[REFUSED_WHILE], value)
        for record, value in inputs
    )


def advance(model: LadderModel, t_s: float) -> None:
    """Nothing: no state of a ladder changes with time."""
    model.advance(t_s)


def client_write(model: LadderModel, values: Mapping[str, Any], t_s: float) -> None:
    """Tell the ladder a client wrote ``values``; a non-zero command is a press."""
    model.client_write(values, t_s)


def next_deadline(model: LadderModel) -> float | None:
    """``None``: a ladder has no step due."""
    return model.next_deadline()


def emitted(model: LadderModel) -> list[str]:
    """The state channels changed since the last call, cleared."""
    return model.emitted()


# -- reading records -----------------------------------------------------------------


def _read(record: Any) -> _Entry:
    """One record's engine block, checked on its own.

    Raises:
        ValueError: Naming the address, for each defect :func:`describe` lists.
    """
    address = str(field(record, "address"))
    block = field(record, "engine")
    if not isinstance(block, Mapping):
        raise ValueError(f"{address}: names no engine block with a rung and a signal")
    signal = block.get("signal")
    if signal not in SIGNALS:
        raise ValueError(f"{address}: signal {signal!r} is not one of {', '.join(SIGNALS)}")
    rung = block.get("rung")
    if not (isinstance(rung, str) and rung):
        raise ValueError(f"{address}: a {signal} needs the name of its rung, not {rung!r}")
    extra = sorted(str(key) for key in block if key not in _BLOCK_KEYS)
    if extra:
        raise ValueError(f"{address}: a {signal} takes no {', '.join(extra)}")
    return _Entry(address=address, rung=rung, signal=signal, default=field(record, "default"))


def _ladder(model: str, entries: Sequence[_Entry], deck: Any, settings: Any) -> _Ladder:
    """The model's ladder, checked across records and against its settings.

    Raises:
        FacilityBuildError: ``engine-invalid`` on the model, for each defect
            :func:`start_values` lists on the model.
    """
    if deck is not None:
        raise _model_stop(
            model, f"the ladder engine reads no deck, not {deck}", "drop the model's deck"
        )
    names, bits, start = _settings(model, settings)
    rungs: dict[str, dict[str, str]] = {name: {} for name in names}
    for entry in entries:
        if entry.rung not in rungs:
            raise _model_stop(
                model,
                f"{entry.address} names rung {entry.rung}; the settings state {', '.join(names)}",
                "name a rung of the settings' rungs, or add the rung to them in its place",
            )
        held = rungs[entry.rung]
        if entry.signal in held:
            raise _model_stop(
                model,
                f"rung {entry.rung} has more than one {entry.signal}:"
                f" {held[entry.signal]}, {entry.address}",
                f"wire one {entry.signal} record per rung at most",
            )
        held[entry.signal] = entry.address
    bare = [name for name, held in rungs.items() if not held]
    if bare:
        raise _model_stop(
            model,
            f"rung {', '.join(bare)} has neither a command nor a state",
            "wire a command or a state record for the rung, or drop it from the rungs",
        )
    return _Ladder(
        rungs=tuple((name, held.get(COMMAND), held.get(STATE)) for name, held in rungs.items()),
        bits=bits,
        start=start,
    )


def _settings(model: str, settings: Any) -> tuple[tuple[str, ...], str, str | None]:
    """``(rungs, bits, start)`` from the settings."""

    def stop(detail: str) -> FacilityBuildError:
        return _model_stop(model, detail, _SETTINGS_REMEDY)

    block = field(settings, ENGINE)
    if block is None:
        raise stop(f"the settings carry no key {ENGINE}")
    if not isinstance(block, Mapping):
        raise stop(f"settings key {ENGINE} is not a map")
    unknown = sorted(str(key) for key in block if key not in _SETTINGS_KEYS)
    if unknown:
        raise stop(f"settings key {ENGINE} carries unknown keys {', '.join(unknown)}")
    rungs = block.get("rungs")
    if isinstance(rungs, str | bytes) or not isinstance(rungs, Sequence) or not rungs:
        raise stop(f"settings key {ENGINE} needs a non-empty list of rungs, not {rungs!r}")
    if not all(isinstance(name, str) and name for name in rungs):
        raise stop(f"every rung is a name; quote one YAML reads otherwise: {list(rungs)!r}")
    twice = sorted({name for name in rungs if rungs.count(name) > 1})
    if twice:
        raise stop(f"rung {', '.join(twice)} is stated twice")
    bits = block.get("bits")
    if bits not in BITS:
        raise stop(f"bits must be one of {', '.join(BITS)}, not {bits!r}")
    start = block.get("start")
    if start is not None and start not in rungs:
        raise stop(f"start names no rung: {start!r}; the rungs are {', '.join(rungs)}")
    return tuple(rungs), bits, start


def _model_name(records: Sequence[Any]) -> str:
    """The model a wiring belongs to, from its first record's ``<model>/<node>/<quantity>`` id."""
    for record in records:
        record_id = field(record, "id")
        if isinstance(record_id, str) and "/" in record_id:
            return record_id.partition("/")[0]
    return ENGINE


def _model_stop(model: str, detail: str, remedy: str) -> FacilityBuildError:
    return FacilityBuildError(
        "engine-invalid", model, _SOURCES, remedy, record_kind="model", detail=detail
    )


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)
