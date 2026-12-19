"""The V2 data model: the bases every record at an interface is built on.

A record that crosses one of the package's interfaces (what a connector
returns, what the write path reads and keeps, a document read from disk, an
IPC frame) is a :class:`FrozenModel`, so every such record is validated the
same way, at the moment it is built:

* **strict:** a field takes a value of its own type, never one that merely
  converts to it (``"1"`` is not an ``int``, ``1`` is not a ``str``). A field
  whose source really does carry another type says so on the field, with
  ``Field(strict=False)`` or a validator, rather than loosening the model;
* **closed:** a name that is not a field is refused, so a misspelt key in a
  document is an error rather than a value silently dropped;
* **frozen:** a record does not change once built. A caller who needs a
  changed record makes a new one, with the constructor or :func:`evolve`;
* **by name:** a field with an alias is also accepted under its own name, so
  :func:`evolve` can rebuild any record from its fields.

A collection a frozen record holds is frozen too, or the record could change
under a reader who was handed it: a sequence is a :data:`FrozenTuple`, a set a
``frozenset``, and a mapping a :data:`ReadOnlyMapping`. Both take the mutable
form on input (a list, a dict), because that is what JSON decodes to.

An instant a record holds is an :data:`Instant`: a timezone-aware ``datetime``,
held in UTC, read from an ISO-8601 string that states its offset
(:func:`parse_instant`) and written with an explicit ``+00:00``. A naive
``datetime`` is refused, never given a zone.

The module imports only pydantic, typing_extensions and the standard library.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, NoReturn, Self, TypeAlias, TypeVar

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    WrapSerializer,
)
from typing_extensions import override

__all__ = [
    "FrozenModel",
    "FrozenTuple",
    "Instant",
    "ReadOnlyMapping",
    "empty_mapping",
    "evolve",
    "parse_instant",
]

_T = TypeVar("_T")
_K = TypeVar("_K")
_V = TypeVar("_V")


class _FrozenDict(dict[_K, _V]):
    """A ``dict`` that refuses every change once built: the mapping a frozen record holds.

    It is a ``dict``, so it compares equal to one with the same items, passes an
    ``isinstance(value, dict)`` check and is written by :func:`json.dumps`; every
    method that would change it raises :class:`TypeError`, as a ``tuple`` does.
    A copy (:mod:`copy`, :mod:`pickle`) is a new one with the same items.
    """

    def _refuse(self, *_args: object, **_kwargs: object) -> NoReturn:
        raise TypeError(f"{type(self).__name__} does not support item assignment")

    __setitem__ = _refuse
    __delitem__ = _refuse
    clear = _refuse
    pop = _refuse
    popitem = _refuse
    setdefault = _refuse
    update = _refuse
    __ior__ = _refuse

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[dict[_K, _V]]]:
        return type(self), (dict(self),)


def _as_tuple(value: object) -> object:
    """A list as the tuple a field holds; any other value as it is, for the field to judge."""
    return tuple(value) if isinstance(value, list) else value


def _frozen(value: Mapping[_K, _V]) -> Mapping[_K, _V]:
    """A validated mapping, held as a read-only ``dict``."""
    return _FrozenDict(value)


def _as_dict(value: Mapping[_K, _V], handler: SerializerFunctionWrapHandler) -> object:
    """A read-only mapping, written as the plain dict it holds."""
    return handler(dict(value))


#: A sequence field of a frozen record: a ``tuple``, which a list given to it
#: becomes. The record dumps it as a list in JSON mode, as for any tuple.
FrozenTuple: TypeAlias = Annotated[tuple[_T, ...], BeforeValidator(_as_tuple)]

#: A mapping field of a frozen record: any mapping on input, held as a ``dict``
#: that refuses every change, and dumped as a plain ``dict``. Read-only one level
#: deep: a mapping nested in it is frozen only when its own type says so
#: (``ReadOnlyMapping[str, ReadOnlyMapping[str, int]]``).
ReadOnlyMapping: TypeAlias = Annotated[
    Mapping[_K, _V], AfterValidator(_frozen), WrapSerializer(_as_dict)
]


def empty_mapping() -> Mapping[_K, _V]:
    """An empty read-only mapping: the default of a :data:`ReadOnlyMapping` field."""
    return _FrozenDict()


def parse_instant(text: str) -> datetime:
    """*text*, an ISO-8601 instant that states its UTC offset, as an aware ``datetime`` in UTC.

    ``Z`` and a numeric offset (``+00:00``, ``-07:00``) are both read. A stamp
    that states no offset is refused rather than given a zone: a reader in
    another zone would place it somewhere else.

    Raises:
        ValueError: *text* is not an ISO-8601 instant with an offset.
    """
    moment = datetime.fromisoformat(text)
    if moment.utcoffset() is None:
        raise ValueError(f"{text!r} states no UTC offset")
    try:
        return moment.astimezone(UTC)
    except OverflowError:
        raise ValueError(f"{text!r} is outside the years a datetime holds in UTC") from None


def _instant_from_text(value: object) -> object:
    """A stored stamp as the instant it states; any other value as it is, for the field to judge."""
    return parse_instant(value) if isinstance(value, str) else value


def _in_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


def _stored_instant(value: datetime) -> str:
    """An instant as a file stores it: ISO-8601 with an explicit ``+00:00``, never ``Z``."""
    return value.astimezone(UTC).isoformat()


#: An instant field: a timezone-aware ``datetime`` (a naive one is refused), held
#: in UTC. A string is read through :func:`parse_instant`; any other value, a
#: number among them, is refused. JSON mode writes it as ISO-8601 with ``+00:00``.
Instant: TypeAlias = Annotated[
    AwareDatetime,
    BeforeValidator(_instant_from_text),
    AfterValidator(_in_utc),
    PlainSerializer(_stored_instant, when_used="json"),
]


class FrozenModel(BaseModel):
    """A record that does not change once built: strict, closed, frozen."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        validate_by_name=True,
    )


_Model = TypeVar("_Model", bound=BaseModel)


def evolve(model: _Model, /, **changes: object) -> _Model:
    """A copy of *model* with *changes*, validated like a new one.

    Not ``model.model_copy(update=changes)``, which skips validation and would
    let a copy hold what construction refuses: this one runs the model's field
    and model validators on the result.
    """
    return type(model).model_validate({**dict(model), **changes})
