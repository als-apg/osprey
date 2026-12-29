"""Load a pyAT deck once and name its elements.

A deck is a lattice file ``at.load_lattice`` reads, and it states the beam
energy. It is loaded once per (path, modification time, size): every call on
the same file content shares one lattice, and a changed file is loaded again.
The cached lattice is never changed; a model deep-copies it.

An element's id is its ``UUID`` attribute when it has one, else its
``FamName``, as dt4acc-lib names elements. A wiring record's ``element`` is
that id, and it must name exactly one element of the deck.

pyAT (``at``) is imported only where a deck is loaded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from osprey_facility.errors import FacilityBuildError

__all__ = [
    "Deck",
    "ElementStop",
    "LoadedDeck",
    "deck_length",
    "element_id",
    "element_index",
    "invalid",
    "is_6d",
    "load_deck",
    "locate",
    "model_id",
]

#: A deck as a caller names it.
Deck = str | os.PathLike[str]

_NO_ENERGY_REMEDY = "state the beam energy in the deck (the lattice's energy)"


class ElementStop(FacilityBuildError):
    """An element id the deck does not hold exactly once.

    Attributes:
        element: The element id.
        count: How many elements of the deck carry the id: 0 when none does,
            above 1 when several do.
    """

    def __init__(
        self,
        deck: Deck,
        element: str,
        count: int,
        record_id: str,
        record_kind: str,
    ) -> None:
        if count == 0:
            detail = f"element {element} is not in the deck"
            remedy = "name an element the deck holds, by its UUID or else its FamName"
        else:
            detail = f"element {element} appears {count} times in the deck"
            remedy = "give the element a unique id in the deck (a UUID, else its FamName)"
        super().__init__(
            "engine-invalid",
            record_id,
            [str(deck)],
            remedy,
            record_kind=record_kind,
            detail=detail,
        )
        self.element = element
        self.count = count


def element_id(element: Any) -> str:
    """An element's id: its ``UUID`` attribute when it has one, else its ``FamName``."""
    uuid = getattr(element, "UUID", None)
    return str(uuid) if uuid else str(element.FamName)


@dataclass(frozen=True)
class LoadedDeck:
    """A loaded deck and what is read from it once.

    Attributes:
        path: The deck file, resolved.
        lattice: The deck's ``at.Lattice``; shared by every caller, never
            changed. A model deep-copies it.
        ids: Each element's id, in ring order.
        indices: The lattice indices of each id, in ring order.
        s_pos: The entrance of each element along the deck, in metres.
        length_m: The length of the lattice in metres: a ring's circumference.
    """

    path: Path
    lattice: Any
    ids: tuple[str, ...]
    indices: MappingProxyType[str, tuple[int, ...]]
    s_pos: tuple[float, ...]
    length_m: float

    def index(self, element: str, *, record_id: str, record_kind: str) -> int:
        """The lattice index of the one element with id *element*.

        Raises:
            ElementStop: when no element or several carry the id; the stop
                names *record_id* of kind *record_kind*.
        """
        found = self.indices.get(element, ())
        if len(found) != 1:
            raise ElementStop(self.path, element, len(found), record_id, record_kind)
        return found[0]


def load_deck(deck: Deck, *, model: str | None = None) -> LoadedDeck:
    """The deck at *deck*, loaded once per file content on disk.

    Args:
        deck: The lattice file.
        model: The model the deck serves, which a stop names; the deck's file
            stem when omitted.

    Raises:
        FacilityBuildError: ``engine-invalid`` when the file cannot be read,
            pyAT cannot load it, or it states no beam energy.
    """
    path = Path(deck).resolve()
    record_id = model_id(deck, model)
    try:
        stat = path.stat()
    except OSError as error:
        raise invalid(
            path,
            record_id,
            f"the deck cannot be read: {error.strerror or error}",
            "name a deck file that exists",
        ) from error
    try:
        return _load_cached(str(path), stat.st_mtime_ns, stat.st_size)
    except _NoEnergy as error:
        raise invalid(
            path, record_id, f"the deck states no beam energy: {error}", _NO_ENERGY_REMEDY
        ) from error
    except _Unloadable as error:
        raise invalid(
            path,
            record_id,
            f"pyAT cannot load the deck: {error}",
            "write the deck in a format at.load_lattice reads",
        ) from error


def locate(deck: Deck, element: str, *, model: str | None = None) -> tuple[float, float]:
    """An element's entrance and length along the deck, in metres.

    Args:
        deck: The lattice file.
        element: The element id, carried by exactly one element of the deck.
        model: The model the stop names; the deck's file stem when omitted.

    Returns:
        ``(s_entrance_m, length_m)``.

    Raises:
        ElementStop: ``engine-invalid`` when no element or several carry the id.
    """
    loaded = load_deck(deck, model=model)
    index = loaded.index(element, record_id=model_id(deck, model), record_kind="model")
    return loaded.s_pos[index], float(loaded.lattice[index].Length)


def element_index(deck: Deck, element: str, *, model: str | None = None) -> int:
    """An element's index in the deck's lattice, its place in ring order.

    Co-located elements (a corrector and a monitor at one ``s``) differ here
    where :func:`locate` places them together.

    Raises:
        ElementStop: ``engine-invalid`` when no element or several carry the id.
    """
    loaded = load_deck(deck, model=model)
    return loaded.index(element, record_id=model_id(deck, model), record_kind="model")


def deck_length(deck: Deck, *, model: str | None = None) -> float:
    """The length of the deck's lattice in metres: a ring's circumference."""
    return load_deck(deck, model=model).length_m


def is_6d(lattice: Any) -> bool:
    """Whether *lattice* is solved in 6D: an active cavity, longitudinal motion."""
    return bool(lattice.is_6d)


class _NoEnergy(Exception):
    """The deck states no beam energy."""


class _Unloadable(Exception):
    """pyAT refuses the deck for another reason."""


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime_ns: int, size: int) -> LoadedDeck:
    """Load a deck once per (path, modification time, size) triple."""
    del mtime_ns, size
    import at

    try:
        lattice = at.load_lattice(path)
    except at.AtError as error:
        if "energy" in str(error).lower():
            raise _NoEnergy(str(error)) from error
        raise _Unloadable(str(error)) from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _Unloadable(str(error) or type(error).__name__) from error
    try:
        float(lattice.energy)
    except (AttributeError, at.AtError) as error:
        raise _NoEnergy(str(error) or "the lattice has no energy") from error
    ids = tuple(element_id(element) for element in lattice)
    indices: dict[str, list[int]] = {}
    for index, name in enumerate(ids):
        indices.setdefault(name, []).append(index)
    s_pos = lattice.get_s_pos(range(len(lattice)))
    return LoadedDeck(
        path=Path(path),
        lattice=lattice,
        ids=ids,
        indices=MappingProxyType({name: tuple(found) for name, found in indices.items()}),
        s_pos=tuple(float(s) for s in s_pos),
        length_m=float(lattice.get_s_pos(len(lattice))[0]),
    )


def model_id(deck: Deck, model: str | None) -> str:
    """The record a stop about *deck* names: *model*, else the deck's file stem as given."""
    return model if model is not None else Path(deck).stem


def invalid(
    path: Path, record_id: str, detail: str, remedy: str, *, record_kind: str = "model"
) -> FacilityBuildError:
    """An ``engine-invalid`` stop naming *record_id* of kind *record_kind* and the deck at *path*."""
    return FacilityBuildError(
        "engine-invalid", record_id, [str(path)], remedy, record_kind=record_kind, detail=detail
    )
