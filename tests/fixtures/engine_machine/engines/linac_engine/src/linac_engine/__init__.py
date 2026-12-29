"""The linac engine plug-in: horizontal steering of a straight linac.

A thin plug-in for the ``osprey_connectors.simulation.engines`` group, registered
as ``linac``. The physics is linac-kernel's: each corrector-to-monitor
response is the ``m12`` of the transfer matrix the compiled kernel multiplies.

The deck is a JSON file ``{"elements": [...]}``, each element a ``name``, a
``kind`` (``corrector``, ``monitor``, ``drift`` or ``quadrupole``), a
``length`` in metres (0 when absent) and, for a quadrupole, ``k1`` in 1/m^2.

A wiring record names its deck ``element`` and its engine block
``{quantity: kick}`` (a corrector's kick in mrad, written or read back) or
``{quantity: position}`` (a monitor's horizontal position in mm). A monitor
reads the sum, over the correctors upstream of it, of ``m12 * kick``.

The facility-build functions (:func:`locate`, :func:`element_index`,
:func:`prepare`, :func:`describe`, :func:`start_values`) read the deck and the
records alone; :func:`build` and :func:`response_matrix` call the kernel.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lume.model import LUMEModel
from lume.variables import ScalarVariable, Variable

from osprey_connectors.simulation.engines import wired_channels

__all__ = [
    "ENGINE",
    "REFUSAL_ERRORS",
    "LinacModel",
    "Prepared",
    "RequestRefused",
    "build",
    "describe",
    "element_index",
    "locate",
    "prepare",
    "response_matrix",
    "start_values",
]

#: The engine's name in the entry-point group.
ENGINE = "linac"

KICK = "kick"
POSITION = "position"
_QUANTITIES = (KICK, POSITION)
_KINDS = ("corrector", "monitor", "drift", "quadrupole")
_ORBIT = "orbit"
#: A linac is passed once: the deck's path does not close on itself.
_SOLVE = "single_pass"


class RequestRefused(ValueError):
    """A request this engine does not answer: its text names what to change."""


#: The exceptions with which this engine says a request is not one it answers.
REFUSAL_ERRORS: tuple[type[Exception], ...] = (RequestRefused,)


@dataclass(frozen=True)
class Prepared:
    """What :func:`prepare` returns: the prepare contract's two facts.

    Attributes:
        solve: ``single_pass``; a linac's path does not close on itself.
        length_m: The deck's length in metres.
    """

    solve: str
    length_m: float


@dataclass(frozen=True)
class _Element:
    name: str
    kind: str
    length: float
    k1: float


# -- the deck ------------------------------------------------------------------------


def _elements(deck: Any) -> list[_Element]:
    document = json.loads(Path(deck).read_text(encoding="utf-8"))
    entries = document.get("elements") if isinstance(document, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"the linac deck {deck} states no `elements` list")
    elements: list[_Element] = []
    for entry in entries:
        kind = entry.get("kind")
        if kind not in _KINDS:
            raise ValueError(
                f"the linac deck {deck} states element {entry.get('name')!r} of kind {kind!r};"
                f" a kind is one of {', '.join(_KINDS)}"
            )
        elements.append(
            _Element(
                str(entry["name"]),
                kind,
                float(entry.get("length", 0.0)),
                float(entry.get("k1", 0.0)),
            )
        )
    names = [element.name for element in elements]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"the linac deck {deck} names {', '.join(twice)} more than once")
    return elements


def _index(elements: list[_Element], element: str, deck: Any) -> int:
    for index, candidate in enumerate(elements):
        if candidate.name == element:
            return index
    raise ValueError(f"the linac deck {deck} holds no element {element}")


def locate(deck: Any, element: str, *, model: str | None = None) -> tuple[float, float]:  # noqa: ARG001
    """An element's entrance and length along the deck, in metres."""
    elements = _elements(deck)
    index = _index(elements, element, deck)
    return sum(e.length for e in elements[:index]), elements[index].length


def element_index(deck: Any, element: str, *, model: str | None = None) -> int:  # noqa: ARG001
    """An element's position in beam order."""
    return _index(_elements(deck), element, deck)


def prepare(deck: Any, settings: Any, *, model: str | None = None) -> Prepared:  # noqa: ARG001
    """The prepare contract: a single pass over the deck's whole length.

    The engine takes no settings; any stated are not read.
    """
    return Prepared(solve=_SOLVE, length_m=sum(e.length for e in _elements(deck)))


# -- the records ---------------------------------------------------------------------


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _quantity(record: Any) -> str:
    quantity = _field(_field(record, "engine"), "quantity")
    if quantity not in _QUANTITIES or _field(record, "element") is None:
        raise ValueError(
            f"{_field(record, 'address')} names no deck element and no engine quantity"
            f" ({' or '.join(_QUANTITIES)})"
        )
    return str(quantity)


def describe(wiring_record: Any) -> Mapping[str, Any]:
    """A corrector's written kick is a setpoint, its read kick a readback, a position a monitor.

    Every record is horizontal and refreshes with each pass.

    Raises:
        ValueError: A record naming no element, or no known quantity, or a
            written position.
    """
    wiring_record = _channel(wiring_record)
    quantity = _quantity(wiring_record)
    if _field(wiring_record, "direction") == "write":
        if quantity != KICK:
            raise ValueError(f"{_field(wiring_record, 'address')} writes a position")
        return {"engine_role": "setpoint", "plane": "x", "refresh": "pass", "kind": KICK}
    if quantity == KICK:
        return {"engine_role": "readback", "plane": "x", "refresh": "pass", "kind": KICK}
    return {"engine_role": "monitor", "plane": "x", "refresh": "pass", "kind": "monitor"}


def _channel(wiring_record: Any) -> Any:
    """The one channel a record is described by: its input, else its first read."""
    if _field(wiring_record, "address") is not None:
        return wiring_record
    return wired_channels([wiring_record])[0]


def start_values(
    deck: Any,  # noqa: ARG001
    wiring: Any,
    settings: Any,  # noqa: ARG001
    *,
    readbacks: Mapping[str, str | None] | None = None,  # noqa: ARG001
    value_types: Mapping[str, str] | None = None,  # noqa: ARG001
    shapes: Mapping[str, Any] | None = None,  # noqa: ARG001
) -> Mapping[str, Any]:
    """Every corrector starts unkicked, so every kick and every position reads 0."""
    return {str(record["address"]): 0.0 for record in wired_channels(wiring or ())}


# -- the model -----------------------------------------------------------------------


class LinacModel(LUMEModel):
    """The linac's correctors, their readbacks and its monitors.

    Args:
        setpoints: Corrector element by setpoint address.
        readbacks: Corrector element by readback address.
        monitors: Monitor element by address.
        response: ``m12`` in metres by ``(monitor element, corrector element)``,
            for every corrector upstream of the monitor.
        held: Start kick in mrad by setpoint address; absent reads 0.
    """

    def __init__(
        self,
        *,
        setpoints: Mapping[str, str],
        readbacks: Mapping[str, str],
        monitors: Mapping[str, str],
        response: Mapping[tuple[str, str], float],
        held: Mapping[str, float] | None = None,
    ) -> None:
        self._setpoints = dict(setpoints)
        self._readbacks = dict(readbacks)
        self._monitors = dict(monitors)
        self._response = dict(response)
        self._held = {name: float(value) for name, value in (held or {}).items()}
        self._variables: dict[str, Variable] = {
            **{name: ScalarVariable(name=name, read_only=False) for name in self._setpoints},
            **{name: ScalarVariable(name=name, read_only=True) for name in self._readbacks},
            **{name: ScalarVariable(name=name, read_only=True) for name in self._monitors},
        }
        self._kicks: dict[str, float] = {}
        self.reset()

    @property
    def supported_variables(self) -> dict[str, Variable]:
        """Every wired channel."""
        return self._variables

    def reset(self) -> None:
        """Every corrector back to its start kick."""
        self._kicks = {name: self._held.get(name, 0.0) for name in self._setpoints}

    def _set(self, values: dict[str, Any]) -> None:
        for name, value in values.items():
            self._kicks[name] = float(value)

    def _get(self, names: list[str]) -> dict[str, Any]:
        by_element = {element: self._kicks[name] for name, element in self._setpoints.items()}
        out: dict[str, Any] = {}
        for name in names:
            if name in self._setpoints:
                out[name] = self._kicks[name]
            elif name in self._readbacks:
                out[name] = by_element.get(self._readbacks[name], 0.0)
            else:
                monitor = self._monitors[name]
                out[name] = sum(
                    self._response.get((monitor, corrector), 0.0) * kick
                    for corrector, kick in by_element.items()
                )
        return out


def _split(wiring: Iterable[Any]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    setpoints: dict[str, str] = {}
    readbacks: dict[str, str] = {}
    monitors: dict[str, str] = {}
    for record in wired_channels(wiring):
        role = describe(record)["engine_role"]
        bucket = {"setpoint": setpoints, "readback": readbacks}.get(role, monitors)
        bucket[str(_field(record, "address"))] = str(_field(record, "element"))
    return setpoints, readbacks, monitors


def _response(
    deck: Any, correctors: Iterable[str], monitors: Iterable[str]
) -> dict[tuple[str, str], float]:
    from linac_kernel import transfer

    elements = _elements(deck)
    response: dict[tuple[str, str], float] = {}
    for monitor in set(monitors):
        downstream = _index(elements, monitor, deck)
        for corrector in set(correctors):
            upstream = _index(elements, corrector, deck)
            if upstream < downstream:
                run = [(e.length, e.k1) for e in elements[upstream + 1 : downstream]]
                response[(monitor, corrector)] = transfer(run)[1]
    return response


def build(
    model: str,  # noqa: ARG001
    wiring: Iterable[Any],
    deck: Any,
    settings: Any,  # noqa: ARG001
    active: Mapping[str, Any] | None = None,
) -> LinacModel:
    """The linac model serving one model's wiring, each corrector at its start kick."""
    setpoints, readbacks, monitors = _split(wiring)
    return LinacModel(
        setpoints=setpoints,
        readbacks=readbacks,
        monitors=monitors,
        response=_response(deck, setpoints.values(), monitors.values()),
        held={name: float(value) for name, value in (active or {}).items() if name in setpoints},
    )


@dataclass(frozen=True)
class ResponseMatrix:
    """The monitors' response to the stepped correctors, in mm per mrad."""

    rows: list[str]
    columns: list[str]
    matrix: list[list[float]]
    unsolved: dict[str, str]
    row_positions: list[int]
    column_positions: list[int]


def response_matrix(
    deck: Any,
    wiring: Iterable[Any],
    settings: Any,
    correctors: list[str],
    step: Mapping[str, float],
    *,
    kind: str = _ORBIT,
) -> ResponseMatrix:
    """Step each corrector by central difference and read every monitor.

    Rows are the monitors in beam order; columns the correctors as asked.

    Raises:
        RequestRefused: A kind other than ``orbit``, a corrector that is no
            wired setpoint or is named twice, or a step that is not finite and
            non-zero.
    """
    if kind != _ORBIT:
        raise RequestRefused(f"the linac engine answers the {_ORBIT} response only, not {kind}")
    records = list(wiring)
    setpoints, _, monitors = _split(records)
    for corrector in correctors:
        if corrector not in setpoints:
            raise RequestRefused(f"{corrector} is not a corrector setpoint of this linac")
        width = step.get(corrector)
        if width is None or not math.isfinite(width) or width == 0:
            raise RequestRefused(f"{corrector} has no finite, non-zero step")
    if len(set(correctors)) != len(correctors):
        raise RequestRefused("a corrector is named more than once")
    elements = _elements(deck)
    rows = sorted(monitors, key=lambda name: _index(elements, monitors[name], deck))
    model = build("", records, deck, settings)
    matrix = [[0.0] * len(correctors) for _ in rows]
    for column, corrector in enumerate(correctors):
        held = model.get(corrector)
        arms = []
        for value in (held + 0.5 * step[corrector], held - 0.5 * step[corrector]):
            model.set({corrector: value})
            arms.append(model.get(rows))
        model.set({corrector: held})
        for row, monitor in enumerate(rows):
            matrix[row][column] = (arms[0][monitor] - arms[1][monitor]) / step[corrector]
    return ResponseMatrix(
        rows=rows,
        columns=list(correctors),
        matrix=matrix,
        unsolved={},
        row_positions=[_index(elements, monitors[name], deck) for name in rows],
        column_positions=[_index(elements, setpoints[name], deck) for name in correctors],
    )
