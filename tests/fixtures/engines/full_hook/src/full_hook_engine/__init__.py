"""The engine ``full_hook``: every name of the engine contract, over the bundled pyat engine.

The module states the five required functions and every name of
:data:`~osprey_connectors.simulation.engines.OPTIONAL_NAMES`. The physics is
pyat's, reached through its entry point as a deployment's own engine would
reach it; the settings block is the engine's own under its name,
``full_hook``, plus the keys it reads itself:

* ``tables``: file names beside the deck, carried into a served view by
  :func:`served_settings`;
* ``refuse_errors``: a text; when given, :func:`error_variables` refuses the
  model with it.

The element :data:`REPEATED` is one the engine holds twice: :func:`locate`
and :func:`start_values` stop on it with :class:`ElementStop`. A model input's
engine block names one ``signal``; any other block is refused. A scenario
error on a record whose engine block holds ``pinned`` is refused.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from importlib import metadata
from typing import Any

from osprey_connectors.simulation.engines import ENGINE_GROUP, record_addresses
from osprey_facility.errors import FacilityBuildError

#: The engine's name, the key of its settings block.
NAME = "full_hook"

#: The settings key naming the files carried beside the deck.
TABLES = "tables"

#: The settings key whose text refuses the model's errors.
REFUSE_ERRORS = "refuse_errors"

#: The element the engine holds twice in any deck.
REPEATED = "FH_TWICE"

#: The engine block key that pins a record against scenario errors.
PINNED = "pinned"

#: The keys of the settings block the engine reads itself, not pyat.
_OWN_KEYS = (TABLES, REFUSE_ERRORS)


def _pyat() -> Any:
    return metadata.entry_points(group=ENGINE_GROUP)["pyat"].load()


class ElementStop(FacilityBuildError):
    """An element the deck holds other than once, carrying the element and its count."""

    def __init__(self, element: str, count: int, record_id: str) -> None:
        super().__init__(
            "engine-invalid",
            record_id,
            ["deck"],
            "give the element a unique name in the deck",
            record_kind="device",
            detail=f"element {element} appears {count} times in the deck",
        )
        self.element = element
        self.count = count


#: The exceptions meaning the request is not one the engine answers: pyat's.
REFUSAL_ERRORS: tuple[type[BaseException], ...] = tuple(_pyat().REFUSAL_ERRORS)

#: The exceptions meaning the request has no solve: pyat's.
SOLVE_ERRORS: tuple[type[BaseException], ...] = tuple(_pyat().SOLVE_ERRORS)

#: The deck is pyat's: a lattice file ``at.load_lattice`` reads.
deck_format: str = _pyat().deck_format

#: A model with no deck still gets start values: zero for every setpoint.
deckless_start_values = True


def _value(record: Any, key: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(key)
    return getattr(record, key, None)


def _block(settings: Any) -> dict[str, Any]:
    return dict((settings or {}).get(NAME) or {})


def _pyat_settings(settings: Any) -> dict[str, Any]:
    block = _block(settings)
    for key in _OWN_KEYS:
        block.pop(key, None)
    return {"pyat": block}


def _repeated(element: str, record_id: str) -> None:
    if element == REPEATED:
        raise ElementStop(element, 2, record_id)


# -- the required functions ----------------------------------------------------------


def locate(deck: Any, element: str, *, model: str | None = None) -> tuple[float, float]:
    """An element's entrance and length, as pyat finds them."""
    _repeated(element, element)
    located: tuple[float, float] = _pyat().locate(deck, element, model=model)
    return located


def prepare(deck: Any, settings: Any, *, model: str | None = None) -> Any:
    """The deck checked against the pyat part of the settings."""
    return _pyat().prepare(deck, _pyat_settings(settings), model=model)


def start_values(
    deck: Any,
    wiring: Iterable[Any],
    settings: Any,
    *,
    readbacks: Mapping[str, str | None] | None = None,
    value_types: Mapping[str, str] | None = None,
    shapes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """pyat's start values; zero for every record of a deckless model."""
    records = list(wiring)
    for record in records:
        _repeated(str(_value(record, "element")), str(_value(record, "id")))
    if deck is None:
        return {address: 0.0 for record in records for address in record_addresses(record)}
    values: dict[str, Any] = dict(
        _pyat().start_values(
            deck,
            records,
            _pyat_settings(settings),
            readbacks=readbacks,
            value_types=value_types,
            shapes=shapes,
        )
    )
    return values


def describe(wiring_record: Any) -> Mapping[str, Any]:
    """What pyat makes of the record."""
    described: Mapping[str, Any] = _pyat().describe(wiring_record)
    return described


def build(
    model: str,
    wiring: Any,
    deck: Any,
    settings: Any,
    active: Mapping[str, Any] | None = None,
) -> Any:
    """The pyat model over the wiring."""
    return _pyat().build(model, wiring, deck, _pyat_settings(settings), active or {})


# -- the time contract ---------------------------------------------------------------


def advance(model: Any, t_s: float) -> None:
    """Apply every step due by ``t_s``, as pyat does."""
    _pyat().advance(model, t_s)


def next_deadline(model: Any) -> float | None:
    """The model's next due step, as pyat states it."""
    deadline: float | None = _pyat().next_deadline(model)
    return deadline


def emitted(model: Any) -> list[str]:
    """The event channels fired since the last call, as pyat states them."""
    return list(_pyat().emitted(model))


def client_write(model: Any, values: Mapping[str, Any], t_s: float) -> None:
    """Start what a client write triggers, as pyat does."""
    _pyat().client_write(model, values, t_s)


# -- the other optional names --------------------------------------------------------


def deck_length(deck: Any, *, model: str | None = None) -> float:
    """The deck's length in metres, as pyat finds it."""
    return float(_pyat().deck_length(deck, model=model))


def element_index(deck: Any, element: str, *, model: str | None = None) -> int:
    """The element's lattice index, as pyat finds it."""
    _repeated(element, element)
    return int(_pyat().element_index(deck, element, model=model))


def describe_input(input_record: Any) -> Mapping[str, Any]:
    """An input's engine block names one ``signal`` and nothing else.

    Raises:
        ValueError: naming the input's address, for any other block.
    """
    block = _value(input_record, "engine")
    if not isinstance(block, Mapping) or set(block) != {"signal"}:
        raise ValueError(
            f"input {_value(input_record, 'address')} names no signal: engine block {block!r}"
        )
    return {"signal": str(block["signal"])}


def take_inputs(
    model: Any, inputs: Iterable[tuple[Any, Any]], t_s: float, *, baseline: bool
) -> None:
    """Store the delivered inputs on the model; the next :func:`advance` sees them."""
    model.full_hook_inputs = (
        {str(_value(record, "address")): value for record, value in inputs},
        t_s,
        baseline,
    )


def error_text(exc: BaseException) -> str:
    """The one line a failed build reports, in pyat's words."""
    return f"{NAME}: {_pyat().error_text(exc)}"


def error_variables(wiring: Iterable[Any], settings: Any) -> Any:
    """pyat's errors; a ``refuse_errors`` text refuses the model.

    Raises:
        ValueError: with the settings' ``refuse_errors`` text.
    """
    refusal = _block(settings).get(REFUSE_ERRORS)
    if refusal:
        raise ValueError(str(refusal))
    return _pyat().error_variables(wiring, _pyat_settings(settings))


def scenario_stops(wiring: Iterable[Any], errors: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Refuse a scenario error on a pinned record."""
    pinned = {
        address
        for record in wiring
        if isinstance(_value(record, "engine"), Mapping) and PINNED in _value(record, "engine")
        for address in record_addresses(record)
    }
    return [
        (
            str(target),
            f"{target} is pinned by engine {NAME}",
            f"drop the error on {target} from the scenario",
        )
        for target in errors
        if str(target) in pinned
    ]


def served_settings(settings: Any, carry: Callable[[str], str]) -> Any:
    """The settings naming each of the block's ``tables`` as ``carry`` serves it."""
    tables = _block(settings).get(TABLES)
    if not tables:
        return settings
    served = copy.deepcopy(dict(settings))
    served[NAME][TABLES] = [carry(str(table)) for table in tables]
    return served


def steered_planes(deck: Any, wiring: Iterable[Any]) -> dict[str, str | None]:
    """The plane of each kick the deck's roll turns, as pyat states it."""
    turned: dict[str, str | None] = _pyat().steered_planes(deck, list(wiring))
    return turned


def polynomial_kicks(deck: Any, elements: Iterable[str]) -> str:
    """The deck with the named kicks as dipole polynomials, as pyat writes it."""
    kicked: str = _pyat().polynomial_kicks(deck, list(elements))
    return kicked


def readout(model: Any, values: Mapping[str, Any], t_ms: int) -> Mapping[str, Any]:
    """What each monitor reads, as pyat states it."""
    read: Mapping[str, Any] = _pyat().readout(model, values, t_ms)
    return read


def undefined(model: Any) -> tuple[str | None, frozenset[str]] | None:
    """Why the built model has no value as it stands, and where, as pyat states it."""
    stated: tuple[str | None, frozenset[str]] | None = _pyat().undefined(model)
    return stated


def response_matrix(
    deck: Any,
    wiring: Iterable[Any],
    settings: Any,
    correctors: list[str],
    step: Mapping[str, float],
    *,
    kind: str = "orbit",
) -> Any:
    """The wired monitors' response, as pyat solves it."""
    return _pyat().response_matrix(
        deck, wiring, _pyat_settings(settings), correctors, step, kind=kind
    )
