"""The facility's limits: what may be written to each channel, whoever allows it.

The file is the channel limits database V1 reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Self, TypeAlias

from pydantic import Field, FiniteFloat, TypeAdapter, model_validator

from osprey_connectors.v2.record import FrozenDict, Record

__all__ = ["ChannelLimits", "Limits", "read_limits"]


class ChannelLimits(Record):
    """The limits of one channel. ``confirm`` is whether a write is read back."""

    writable: bool
    min_value: FiniteFloat | None = None
    max_value: FiniteFloat | None = None
    max_step: Annotated[FiniteFloat, Field(ge=0)] | None = None
    confirm: bool = True

    @model_validator(mode="before")
    @classmethod
    def _without_notes(cls, entry: object) -> object:
        """The entry without its comments, whose names start with ``_``."""
        if not isinstance(entry, Mapping):
            return entry
        return {name: value for name, value in entry.items() if not str(name).startswith("_")}

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if None not in (self.min_value, self.max_value) and self.min_value > self.max_value:  # type: ignore[operator]
            raise ValueError("min_value is above max_value")
        return self

    def refusal(self, setting: int | float | str) -> str | None:
        """Why *setting* may not be written, without its step, which needs a reading."""
        if not self.writable:
            return "the facility's limits do not let it be written"
        if isinstance(setting, str):
            numeric = (self.min_value, self.max_value, self.max_step) != (None, None, None)
            return "the facility's limits are numbers, and this is a text" if numeric else None
        if self.min_value is not None and setting < self.min_value:
            return f"{setting:g} is below the facility's limit of {self.min_value:g}"
        if self.max_value is not None and setting > self.max_value:
            return f"{setting:g} is above the facility's limit of {self.max_value:g}"
        return None


#: The limits by channel. A channel that is not there may not be written.
Limits: TypeAlias = Mapping[str, ChannelLimits]


def read_limits(path: Path) -> Limits:
    """The limits in the file at *path*.

    Raises:
        OSError: It cannot be read.
        ValueError: An entry is not right, and then none holds.
    """
    raw = TypeAdapter(dict[str, object]).validate_json(path.read_bytes())
    entries = {name: entry for name, entry in raw.items() if not name.startswith("_")}
    return TypeAdapter(FrozenDict[str, ChannelLimits]).validate_python(entries)
