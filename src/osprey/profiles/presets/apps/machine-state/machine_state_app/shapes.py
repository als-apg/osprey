"""What the application reads, keeps and answers.

Every shape is a :class:`~osprey_connectors.v2.record.Record`: strict, frozen, and
closed, so a request with a field that is not named here is refused. A shape also
refuses a value that contradicts itself, so what loads is what was meant.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Literal, Self, TypeAlias, get_args

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from osprey_connectors.v2.record import FrozenDict, FrozenTuple, Instant, Record, parse_instant

Text: TypeAlias = Annotated[str, StringConstraints(min_length=1)]
#: A finite number. JSON has no other, and a reader answers ``not_a_value`` for one.
Number: TypeAlias = int | Annotated[float, Field(allow_inf_nan=False)]
Count: TypeAlias = Annotated[int, Field(ge=0)]

#: The id of a saved state. It names a file, so it holds no path.
STATE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
StateId: TypeAlias = Annotated[str, StringConstraints(pattern=STATE_ID_PATTERN)]
#: The name a person gives a state: one line.
StateName: TypeAlias = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=120, pattern=r"^\P{Cc}*$"),
]
Comment: TypeAlias = Annotated[str, StringConstraints(max_length=4000)]

Kind: TypeAlias = Literal["setting", "switch", "reading"]
#: Where the values of a moment were read.
Source: TypeAlias = Literal["live", "archive"]
#: Why a cell holds no value it could be compared by.
Missing: TypeAlias = Literal[
    "no_answer",
    "not_archived",
    "no_value_then",
    "archive_unclear",
    "not_in_list",
    "not_a_value",
]
Result: TypeAlias = Literal["different", "same", "not_comparable", "no_value"]
#: Where a row is counted, and the name of that group wherever one is chosen.
Group: TypeAlias = Literal[
    "different",
    "readings_different",
    "same",
    "not_comparable",
    "no_answer",
    "not_archived",
    "no_value_then",
    "archive_unclear",
    "not_in_list",
]
GROUPS: tuple[Group, ...] = get_args(Group)


# --- the list -----------------------------------------------------------------


class AbsoluteLimit(Record):
    """Two values further apart than *absolute*, in the channel's unit, differ."""

    absolute: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class RelativeLimit(Record):
    """Two values further apart than this fraction of the larger one differ."""

    relative: Annotated[float, Field(gt=0, allow_inf_nan=False)]


Limit: TypeAlias = AbsoluteLimit | RelativeLimit


class ListEntry(Record):
    """One channel of the facility's list."""

    channel: Text
    system: Text | None = None
    kind: Kind = "setting"
    limit: Limit | None = None


# --- a value ------------------------------------------------------------------


class Cell(Record):
    """What one channel was at one moment: a value, or why there is none.

    ``label`` is an enum's option text, for display only. ``at`` is the sample's own
    time and ``severity`` its alarm severity: 0 no alarm, 1 minor, 2 major, 3 invalid.
    """

    value: Number | str | None = None
    label: str | None = None
    at: Instant | None = None
    severity: int | None = None
    missing: Missing | None = None

    @model_validator(mode="after")
    def _value_or_reason(self) -> Self:
        if (self.value is None) == (self.missing is None):
            raise ValueError("a cell holds a value or says why there is none")
        return self

    @property
    def absent(self) -> bool:
        """The channel gave nothing at all: ``not_a_value`` is an answer."""
        return self.missing not in (None, "not_a_value")


# --- a comparison -------------------------------------------------------------


def check_side(text: str) -> str:
    """*text*, if it names a side of a comparison.

    A side is ``now``, ``reference``, ``state:<id>`` or ``at:<ISO time with zone>``.

    Raises:
        ValueError: *text* is none of these.
    """
    kind, colon, rest = text.partition(":")
    if colon and kind == "at":
        parse_instant(rest)
    elif colon and kind == "state":
        if not re.fullmatch(STATE_ID_PATTERN, rest):
            raise ValueError(f"{rest!r} is not the id of a saved state")
    elif text not in ("now", "reference"):
        raise ValueError(
            f"{text!r} is not a side; a side is now, reference, state:<id> "
            "or at:<ISO time with zone>"
        )
    return text


Side: TypeAlias = Annotated[str, AfterValidator(check_side)]


class ComparedSide(Record):
    """One side of a comparison as it was read.

    ``name`` and ``saved_by`` are those of a saved state. ``marked_by`` and
    ``marked_at`` say who made it the reference, on the side ``reference``.
    """

    side: Side
    name: StateName | None = None
    at: Instant
    source: Source
    saved_by: Text | None = None
    marked_by: Text | None = None
    marked_at: Instant | None = None

    @model_validator(mode="after")
    def _the_reference_says_who_marked_it(self) -> Self:
        is_reference = self.side == "reference"
        if (self.marked_by is not None, self.marked_at is not None) != (is_reference,) * 2:
            raise ValueError("the side reference, and no other, says who marked it and when")
        return self


class Row(Record):
    """One channel of a comparison. ``name`` is the facility's label for it."""

    channel: Text
    system: Text | None
    kind: Kind
    name: str | None
    unit: str | None
    limit: Limit | None
    a: Cell
    b: Cell
    change: Number | None
    result: Result
    reason: Text | None

    @model_validator(mode="after")
    def _result_follows_the_cells(self) -> Self:
        if (self.result == "no_value") != (self.a.absent or self.b.absent):
            raise ValueError("the result is no_value exactly when a side has no value")
        if (self.result == "not_comparable") != (self.reason is not None):
            raise ValueError("a row states a reason exactly when it is not comparable")
        return self

    @property
    def group(self) -> Group:
        """The one group the row is counted in.

        A row without a value counts under its reason, side ``a``'s when both lack one.
        """
        for cell in (self.a, self.b):
            if cell.missing is not None and cell.missing != "not_a_value":
                return cell.missing
        if self.result == "different" and self.kind == "reading":
            return "readings_different"
        assert self.result != "no_value"  # refused above without an absent side
        return self.result


class Counts(Record):
    """How many rows are in each group. Every row is in one."""

    different: Count
    readings_different: Count
    same: Count
    not_comparable: Count
    no_answer: Count
    not_archived: Count
    no_value_then: Count
    archive_unclear: Count
    not_in_list: Count

    @classmethod
    def of(cls, rows: Iterable[Row]) -> Self:
        """The counts of *rows*."""
        found = Counter(row.group for row in rows)
        return cls.model_validate({group: found[group] for group in GROUPS})


class Comparison(Record):
    """Two moments compared. ``systems`` is ``None`` when the whole list was."""

    a: ComparedSide
    b: ComparedSide
    systems: FrozenTuple[Text] | None
    counts: Counts
    #: Every channel compared, in the order it is shown.
    rows: FrozenTuple[Row]

    @model_validator(mode="after")
    def _counts_are_of_the_rows(self) -> Self:
        if self.counts != Counts.of(self.rows):
            raise ValueError("the counts are not those of the rows")
        return self


# --- a saved state ------------------------------------------------------------


class SavedChannel(Record):
    """One channel of a saved state, with its list entry as it was then."""

    entry: ListEntry
    unit: str | None
    cell: Cell


class Summary(Record):
    """One line of the list of saved states.

    ``unusable`` says why a state's file could not be read. Then only ``id`` and
    ``reference`` are certain, and a field that is not known is ``None``.
    """

    id: Text
    name: StateName | None = None
    comment: Comment | None = None
    at: Instant | None = None
    source: Source | None = None
    saved_at: Instant | None = None
    saved_by: Text | None = None
    by_agent: bool | None = None
    missing_count: Count | None = None
    reference: bool
    unusable: Text | None = None

    @model_validator(mode="after")
    def _a_usable_state_is_complete(self) -> Self:
        if self.unusable is None:
            unknown = [name for name, value in self if value is None and name != "unusable"]
            if unknown:
                raise ValueError(f"a usable state states its {', '.join(unknown)}")
        return self


class SavedState(Record):
    """The values of the whole list at one moment. It never changes."""

    id: StateId
    name: StateName
    comment: Comment
    #: The moment the values are of.
    at: Instant
    source: Source
    saved_at: Instant
    saved_by: Text
    #: The person asked the agent to save it.
    by_agent: bool
    #: By channel address.
    channels: FrozenDict[Text, SavedChannel]
    missing_count: Count

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if any(address != saved.entry.channel for address, saved in self.channels.items()):
            raise ValueError("a channel is kept under the address of its list entry")
        if self.missing_count != sum(saved.cell.absent for saved in self.channels.values()):
            raise ValueError("missing_count is not the number of channels without a value")
        return self

    def summary(self, *, reference: bool) -> Summary:
        """The state's line in the list; *reference* says whether it is the reference."""
        return Summary(
            id=self.id,
            name=self.name,
            comment=self.comment,
            at=self.at,
            source=self.source,
            saved_at=self.saved_at,
            saved_by=self.saved_by,
            by_agent=self.by_agent,
            missing_count=self.missing_count,
            reference=reference,
        )


# --- the status ---------------------------------------------------------------


class Availability(Record):
    """Whether something can be asked for, and in one sentence why not."""

    available: bool
    reason: Text | None = None

    @model_validator(mode="after")
    def _a_refusal_says_why(self) -> Self:
        if self.available != (self.reason is None):
            raise ValueError("a reason is stated exactly when it is not available")
        return self


class Status(Availability):
    """What the calling login can do here. ``archive`` is about past moments."""

    channel_count: Count
    #: The systems of the list, in its order.
    systems: FrozenTuple[Text]
    archive: Availability
    reference: Summary | None


# --- the requests -------------------------------------------------------------


class SaveRequest(Record):
    """Save a state. ``at`` is a past moment to read from the archive; without it, now."""

    name: StateName
    comment: Comment
    at: Instant | None = None


class ReferenceRequest(Record):
    """Mark the state *id* as the reference; with ``marked`` false, take the mark from it."""

    id: StateId
    marked: bool = True


class DeleteRequest(Record):
    """Delete the state *id*."""

    id: StateId
