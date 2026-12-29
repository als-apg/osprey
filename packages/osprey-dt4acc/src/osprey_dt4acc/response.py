"""The orbit response matrix of a dt4acc model: its wired monitors per stepped corrector.

:func:`response_matrix` builds a model of its own from the wiring, so no simulated
model moves and the deck's shared lattice is never written to. Each corrector
is stepped by central difference about the value the deck holds, in its
hardware unit, and every wired orbit monitor read in its own hardware unit.

Neither pyAT nor dt4acc-lib is imported here at module import.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from osprey_connectors.simulation.engines import field
from osprey_dt4acc.deck import Deck, load_deck, model_id
from osprey_dt4acc.model import (
    Dt4accModel,
    NoClosedOrbit,
    RequestRefused,
    channels,
    error_text,
    refuse_settings,
)
from osprey_dt4acc.vocabulary import AXES, WiredRecord, parse
from osprey_facility.wiring_records import one_input_channels

__all__ = ["ORBIT", "RESPONSE_KINDS", "ResponseMatrix", "response_matrix"]

#: The one response kind this engine answers: the closed orbit's.
ORBIT = "orbit"
#: Every response kind this engine answers.
RESPONSE_KINDS = (ORBIT,)


@dataclass(frozen=True)
class ResponseMatrix:
    """The wired orbit monitors' response to stepped correctors, in hardware units.

    A position is a lattice element index, counted from the deck's first
    element as :func:`~osprey_dt4acc.deck.element_index` counts.

    Attributes:
        rows: Every wired orbit monitor address, ordered by (position, ``x``
            before ``y``).
        columns: The correctors whose two arms both solved, in the order asked.
        matrix: ``len(rows)`` by ``len(columns)``: each monitor's hardware
            reading per hardware unit of the corrector.
        unsolved: Each corrector with an arm the ring has no closed orbit for,
            in the order asked, mapped to the cause followed by ``(while
            stepping <address>)``.
        row_positions: The position of each row's monitor, aligned with ``rows``.
        column_positions: The position of each column's corrector, aligned with
            ``columns``.
    """

    rows: list[str]
    columns: list[str]
    matrix: np.ndarray
    unsolved: dict[str, str]
    row_positions: list[int] | None = None
    column_positions: list[int] | None = None


def _parsed(record: Any) -> WiredRecord | None:
    """The record in the engine's words, or ``None`` for one outside the vocabulary."""
    try:
        return parse(record)
    except ValueError:
        return None


def _is_corrector(entry: WiredRecord | None) -> bool:
    return entry is not None and entry.engine_role == "setpoint" and entry.kind == "kick"


def _width(value: Any) -> float | None:
    """A step width as a float when it is finite and non-zero, else ``None``."""
    try:
        width = float(value)
    except (TypeError, ValueError):
        return None
    return width if math.isfinite(width) and width != 0.0 else None


def response_matrix(
    deck: Deck,
    wiring: Iterable[Any],
    settings: Any,
    correctors: list[str],
    step: Mapping[str, float],
    *,
    kind: str = ORBIT,
) -> ResponseMatrix:
    """Step each corrector by central difference and read every wired orbit monitor.

    A model of its own is built from the deck and the wiring. Each corrector
    is held at ``held + step/2`` and ``held - step/2`` in its hardware unit,
    ``held`` being the value the deck holds, the closed orbit solved for each
    arm, and the corrector put back before the next one is stepped. Each
    reading is mapped to its monitor's hardware unit through its calibration,
    so an entry is hardware reading per hardware setpoint. A corrector with an
    arm the ring has no closed orbit for has no column and is named in
    ``unsolved``; on a deck with no closed orbit every corrector is, and the
    matrix has no column. Nothing raises for a missing solve.

    Args:
        deck: The lattice file.
        wiring: The model's wiring records.
        settings: The model's settings; the engine takes none.
        correctors: The corrector setpoint addresses to step, each once, one
            column each, in this order.
        step: Each corrector's full step width in its hardware unit.
        kind: The response asked for; only ``orbit``.

    Returns:
        The :class:`ResponseMatrix`, every row and column with its position.

    Raises:
        RequestRefused: a kind other than ``orbit``; a corrector that is not a
            wired ``x_kick`` or ``y_kick`` setpoint, or is named twice; a step
            that is missing, not finite, or zero.
        FacilityBuildError: ``engine-invalid`` for settings, a deck or a
            wiring record the engine refuses; ``engine-missing`` when
            dt4acc-lib is absent.
        ElementStop: a record's element id is held by no element or several.
    """
    if kind not in RESPONSE_KINDS:
        raise RequestRefused(
            f"response kind {kind!r} is not one this engine answers; ask for {ORBIT}"
        )
    records = one_input_channels(wiring, engine="dt4acc")
    by_address = {str(field(record, "address")): record for record in records}
    widths: dict[str, float] = {}
    for address in correctors:
        if not _is_corrector(_parsed(by_address.get(address))):
            raise RequestRefused(f"corrector {address} is not a wired corrector setpoint")
        if address in widths:
            raise RequestRefused(f"corrector {address} is named twice")
        width = _width(step.get(address))
        if width is None:
            raise RequestRefused(
                f"corrector {address} has step {step.get(address)!r}; give a finite non-zero step"
            )
        widths[address] = width

    loaded = load_deck(deck)
    refuse_settings(loaded, settings, model_id(deck, None))
    wired = channels(wiring, loaded)
    monitors = sorted(
        (
            channel.record
            for channel in wired
            if channel.record.result == ORBIT and channel.record.index is not None
        ),
        key=lambda entry: (entry.index, AXES.index(str(entry.axis))),
    )
    rows = [entry.address for entry in monitors]
    places = {
        channel.address: channel.record.index
        for channel in wired
        if channel.record.index is not None
    }
    # The model solves a deep copy of the deck's lattice, never the lattice itself.
    model = Dt4accModel(lattice=loaded.lattice, channels=wired)

    def measure() -> np.ndarray:
        model.require_solve()
        readings = model.get(rows) if rows else {}
        return np.array([readings[row] for row in rows], dtype=np.float64)

    matrix = np.empty((len(rows), len(widths)), dtype=np.float64)
    solved: list[int] = []
    unsolved: dict[str, str] = {}
    for column, (address, width) in enumerate(widths.items()):
        held = float(model.get([address])[address])
        arms: list[np.ndarray] = []
        try:
            for value in (held + 0.5 * width, held - 0.5 * width):
                model.set({address: value})
                arms.append(measure())
        except NoClosedOrbit as exc:
            unsolved[address] = f"{error_text(exc)} (while stepping {address})"
            continue
        finally:
            model.set({address: held})
        matrix[:, column] = (arms[0] - arms[1]) / width
        solved.append(column)
    columns = list(widths)
    return ResponseMatrix(
        rows=rows,
        columns=[columns[column] for column in solved],
        matrix=matrix[:, solved],
        unsolved=unsolved,
        row_positions=[places[row] for row in rows],
        column_positions=[places[columns[column]] for column in solved],
    )
