"""The V2 record: the base of every value that crosses one of the package's interfaces.

What a connector returns, what the write path reads and keeps, a document read
from disk and an IPC frame are each a :class:`Record`, validated the same way at
the moment it is built:

* **strict:** a field takes a value of its own type, never one that merely
  converts to it (``"1"`` is not an ``int``, ``1`` is not a ``str``). A field
  whose source really does carry another type says so on the field, with
  ``Field(strict=False)`` or a validator;
* **closed:** a name that is not a field is refused, so a misspelt key in a
  document is an error rather than a value silently dropped. A document another
  program defines is a :class:`ForeignRecord`, which skips such names instead;
* **frozen:** a record does not change once built, and neither does a collection
  it holds: a sequence is a :data:`FrozenTuple`, a set a ``frozenset``, a mapping
  a :data:`FrozenDict`. ``record.model_copy(update=...)`` makes a changed one;
* **by name:** a field with an alias is also accepted under its own name, except in
  a :class:`ForeignRecord`, where our name for a field may be another key of theirs.

An error names the field at fault and does not repeat the value given, which may be
a secret written where it does not belong.

The rules hold by construction. A subclass that changes one, or declares a field
of a mutable collection, raises :class:`TypeError` when pydantic builds it (at
the class statement, unless an annotation names a class not defined yet); a copy
is validated like a new record; ``model_construct``, which would skip
validation, is refused. What a field typed ``object`` holds is not looked into.

An instant a record holds is an :data:`Instant`: a timezone-aware ``datetime``,
held in UTC, read from an ISO-8601 string that states its offset
(:func:`parse_instant`) and written with an explicit ``+00:00``. A naive
``datetime`` is refused, never given a zone.

The module imports only pydantic, typing_extensions and the standard library.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence, Set
from datetime import UTC, datetime
from typing import Annotated, NoReturn, Self, TypeAlias, TypeVar, get_args, get_origin

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    GetCoreSchemaHandler,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    WrapSerializer,
)
from pydantic_core import CoreSchema
from typing_extensions import override

__all__ = [
    "ForeignRecord",
    "FrozenDict",
    "FrozenTuple",
    "Instant",
    "Record",
    "parse_instant",
]

_T = TypeVar("_T")
_K = TypeVar("_K")
_V = TypeVar("_V")


class _ReadOnlyDict(dict[_K, _V]):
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
    return _ReadOnlyDict(value)


def _as_dict(value: Mapping[_K, _V], handler: SerializerFunctionWrapHandler) -> object:
    """A read-only mapping, written as the plain dict it holds."""
    return handler(dict(value))


#: Marks a mapping type as one a record holds read-only.
_HELD_READ_ONLY = AfterValidator(_frozen)

#: A sequence field of a record: a ``tuple``, which a list given to it
#: becomes. The record dumps it as a list in JSON mode, as for any tuple.
FrozenTuple: TypeAlias = Annotated[tuple[_T, ...], BeforeValidator(_as_tuple)]

#: A mapping field of a record: any mapping on input, held as a ``dict`` that
#: refuses every change, and dumped as a plain ``dict``.
FrozenDict: TypeAlias = Annotated[Mapping[_K, _V], _HELD_READ_ONLY, WrapSerializer(_as_dict)]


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


#: The settings that make a record what it is. One a base sets, no subclass changes.
_RULES = (
    "strict",
    "extra",
    "frozen",
    "validate_default",
    "validate_by_name",
    "hide_input_in_errors",
)


def _mutable_collection(annotation: object, metadata: Sequence[object] = ()) -> object | None:
    """The first collection type in *annotation* that a holder could change, or None."""
    if get_origin(annotation) is Annotated:
        annotation, *metadata = get_args(annotation)
    kind = get_origin(annotation) or annotation
    if (
        isinstance(kind, type)
        and issubclass(kind, (Sequence, Set, Mapping))
        and not issubclass(kind, (tuple, frozenset, str, bytes))
        and _HELD_READ_ONLY not in metadata
    ):
        return annotation
    return next(filter(None, map(_mutable_collection, get_args(annotation))), None)


class _Sealed(BaseModel):
    """What :class:`Record` and :class:`ForeignRecord` share, and the checks that keep it so."""

    model_config = ConfigDict(
        strict=True, frozen=True, validate_default=True, hide_input_in_errors=True
    )

    @classmethod
    @override
    def __get_pydantic_core_schema__(
        cls, source: type[BaseModel], handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        """The class's schema, refused when the class breaks a rule of its base.

        Checked here, not in ``__init_subclass__``, because pydantic builds the
        schema only once every annotation of the class is resolved.
        """
        schema = handler(source)
        for base in cls.__bases__:
            inherited = getattr(base, "model_config", {})
            for rule in _RULES:
                if rule in inherited and cls.model_config.get(rule) != inherited[rule]:
                    raise TypeError(f"{cls.__name__} changes {rule!r}, a rule of {base.__name__}")
        for name, field in cls.__pydantic_fields__.items():
            mutable = _mutable_collection(field.annotation, field.metadata)
            if mutable is not None:
                raise TypeError(
                    f"{cls.__name__}.{name} holds {mutable}, which can change: "
                    "use FrozenTuple, frozenset or FrozenDict"
                )
        return schema

    @override
    def model_copy(self, *, update: Mapping[str, object] | None = None, deep: bool = False) -> Self:
        """A copy with the fields in *update* changed, validated like a new record."""
        changes = update or {}
        source = copy.deepcopy(self) if deep else self
        copied = type(self).model_validate({**dict(source), **changes}, by_name=True)
        # Validation marks every field as set; a copy keeps the marks of its original.
        copied.model_fields_set.intersection_update(self.model_fields_set | changes.keys())
        return copied

    @classmethod
    @override
    def model_construct(  # type: ignore[override]  # the mypy plugin gives each model its own
        cls, _fields_set: set[str] | None = None, **values: object
    ) -> NoReturn:
        """Refused: it would build a record without validating it."""
        raise TypeError(f"{cls.__name__} is always validated: call it, or model_validate")


class Record(_Sealed):
    """A value that is right when built and does not change: strict, closed, frozen."""

    model_config = ConfigDict(extra="forbid", validate_by_name=True)


class ForeignRecord(_Sealed):
    """A record of a document another program defines: a name that is not a field is skipped.

    Such a program may add a key at any time, so a field with an alias is read only
    under it: a key of theirs that happens to be our name is not that field. In
    every other way it is as strict as a :class:`Record`.
    """

    model_config = ConfigDict(extra="ignore", validate_by_name=False)
