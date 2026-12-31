"""The saved states, each in one file that is written once and never changed.

A state is ``<id>.json``. Beside the states is the record of who saved, marked and
deleted them, which is also the lock on them (:mod:`machine_state_app.record`).

A process killed between a line of the record and its change leaves the two apart, and
the files decide: a state on record whose file is missing is listed as unusable, and one
whose file is still there after its deletion is listed as before.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import ValidationError

from machine_state_app.record import (
    HeldRecord,
    RecordLine,
    StoreUnavailableError,
    first_fault,
    hold_record,
)
from machine_state_app.shapes import (
    STATE_ID_PATTERN,
    SavedChannel,
    SavedState,
    Source,
    Summary,
)
from osprey_connectors.safety_file import SHARED_FILE_MODE, atomic_replace

#: Where the deployment lists the application's state directories, colon-separated.
STATE_DIRS_ENV = "OSPREY_APP_STATE_DIRS"
_SUFFIX = ".json"


class UnknownStateError(Exception):
    """No saved state has the id asked for."""


class StateRefusedError(Exception):
    """The saved states do not allow what was asked; the message says why."""


class Reference(NamedTuple):
    """The state everybody compares with, and who marked it when."""

    state: SavedState
    marked_by: str
    marked_at: datetime


def state_directory() -> Path:
    """The directory the deployment keeps for the application's saved states.

    Raises:
        StoreUnavailableError: the deployment names none. There is no other place:
            what is saved anywhere else would not outlive the container.
    """
    directory = Path(os.environ.get(STATE_DIRS_ENV, "").partition(":")[0])
    if not directory.is_absolute():
        raise StoreUnavailableError(
            f"No state can be saved: {STATE_DIRS_ENV} does not name an absolute directory"
        )
    return directory


class StateStore:
    """The saved states in *directory*, which must exist.

    Every method reads the disk, may wait for another request's change, and raises
    :class:`StoreUnavailableError` when the files cannot be read or written.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def summaries(self) -> tuple[Summary, ...]:
        """Every saved state, newest first, unusable ones included.

        Of an unusable state the record still tells the name and who saved it when.
        """
        with hold_record(self._directory, alone=False) as record:
            found = self._summaries(record)
        oldest = datetime.min.replace(tzinfo=UTC)
        return tuple(sorted(found, key=lambda each: each.saved_at or oldest, reverse=True))

    def state(self, state_id: str) -> SavedState:
        """The saved state *state_id*.

        Raises:
            UnknownStateError: there is no such state.
            StateRefusedError: it is unusable.
        """
        with hold_record(self._directory, alone=False) as record:
            return self._usable(state_id, record)

    def reference(self) -> Reference | None:
        """The reference, or ``None`` when no state is marked.

        Raises:
            StateRefusedError: the state marked is unusable.
        """
        with hold_record(self._directory, alone=False) as record:
            mark = record.mark
            if mark is None or mark.id is None:
                return None
            return Reference(self._usable(mark.id, record), mark.person, mark.at)

    def save(
        self,
        *,
        name: str,
        comment: str,
        at: datetime,
        source: Source,
        channels: Mapping[str, SavedChannel],
        person: str,
        by_agent: bool,
    ) -> Summary:
        """Save the values of *channels* as a new state. It cannot be changed afterwards.

        Args:
            name: Its name, which no other state has.
            comment: What the person says about it.
            at: The moment the values are of.
            source: Where they were read.
            channels: Each channel by address, as it was read.
            person: Who saves it.
            by_agent: The person asked the agent to save it.

        Raises:
            StateRefusedError: another state has the name.
        """
        with hold_record(self._directory, alone=True) as record:
            state = SavedState(
                id=uuid.uuid4().hex,
                name=name,
                comment=comment,
                at=at,
                source=source,
                saved_at=datetime.now(UTC),
                saved_by=person,
                by_agent=by_agent,
                channels=channels,
                missing_count=sum(saved.cell.absent for saved in channels.values()),
            )
            if any(state.name == other.name for other in self._summaries(record)):
                raise StateRefusedError(f"A saved state is already named {state.name!r}")
            line = RecordLine(
                at=state.saved_at,
                person=person,
                by_agent=by_agent,
                action="save",
                id=state.id,
                name=state.name,
            )
            data = state.model_dump_json(indent=1).encode()
            record.append(
                line,
                lambda: atomic_replace(self._file(state.id), data, mode=SHARED_FILE_MODE),
            )
        return state.summary(reference=False)

    def mark_reference(self, state_id: str, *, person: str, by_agent: bool) -> None:
        """Make *state_id* the reference in place of the one marked now.

        Raises:
            UnknownStateError: there is no such state.
            StateRefusedError: it is unusable.
        """
        with hold_record(self._directory, alone=True) as record:
            self._usable(state_id, record)
            now = datetime.now(UTC)
            record.append(
                RecordLine(at=now, person=person, by_agent=by_agent, action="mark", id=state_id),
            )

    def unmark_reference(self, state_id: str, *, person: str, by_agent: bool) -> None:
        """Take the mark from *state_id*, usable or not; no state is the reference then.

        Raises:
            UnknownStateError: there is no such state.
            StateRefusedError: it is not the reference, so another state may be by now.
        """
        with hold_record(self._directory, alone=True) as record:
            self._require(state_id, record)
            marked = record.marked
            if marked != state_id:
                now_marked = "none" if marked is None else repr(self._name(marked, record))
                raise StateRefusedError(
                    f"This state is not the reference; {now_marked} is marked now"
                )
            now = datetime.now(UTC)
            record.append(
                RecordLine(at=now, person=person, by_agent=by_agent, action="mark", id=None),
            )

    def delete(self, state_id: str, *, person: str) -> None:
        """Delete the state *state_id*, usable or not. An agent never does.

        Raises:
            UnknownStateError: there is no such state.
            StateRefusedError: it is the reference.
        """
        with hold_record(self._directory, alone=True) as record:
            self._require(state_id, record)
            if record.marked == state_id:
                raise StateRefusedError(
                    "This state is the reference; mark another one, or none, before deleting it"
                )
            now = datetime.now(UTC)
            record.append(
                RecordLine(at=now, person=person, by_agent=False, action="delete", id=state_id),
                lambda: self._file(state_id).unlink(missing_ok=True),
            )

    def _file(self, state_id: str) -> Path:
        return self._directory / f"{state_id}{_SUFFIX}"

    def _summaries(self, record: HeldRecord) -> list[Summary]:
        """Every saved state, in no order."""
        ids = {
            path.stem
            for path in self._directory.iterdir()
            if path.suffix == _SUFFIX and re.fullmatch(STATE_ID_PATTERN, path.stem)
        }
        found = []
        for state_id in ids | record.saves.keys():
            state = self._read(state_id)
            if isinstance(state, SavedState):
                found.append(state.summary(reference=state_id == record.marked))
                continue
            save = record.saves.get(state_id)
            known: dict[str, Any] = {}
            if save is not None:
                known = {
                    "name": save.name,
                    "saved_at": save.at,
                    "saved_by": save.person,
                    "by_agent": save.by_agent,
                }
            found.append(
                Summary(id=state_id, reference=state_id == record.marked, unusable=state, **known)
            )
        return found

    def _require(self, state_id: str, record: HeldRecord) -> None:
        """Refuse an id no state has, which one that is not an id at all never does."""
        if not re.fullmatch(STATE_ID_PATTERN, state_id) or not (
            self._file(state_id).exists() or state_id in record.saves
        ):
            raise UnknownStateError(f"There is no saved state with the id {state_id!r}")

    def _usable(self, state_id: str, record: HeldRecord) -> SavedState:
        self._require(state_id, record)
        state = self._read(state_id)
        if isinstance(state, SavedState):
            return state
        raise StateRefusedError(
            f"The saved state {self._name(state_id, record)!r} is unusable: {state}"
        )

    def _name(self, state_id: str, record: HeldRecord) -> str:
        """The name of a state, usable or not; its id when neither file nor record tells it."""
        state = self._read(state_id)
        if isinstance(state, SavedState):
            return state.name
        save = record.saves.get(state_id)
        return save.name if save and save.name else state_id

    def _read(self, state_id: str) -> SavedState | str:
        """The state in the file of *state_id*, or why it holds none."""
        try:
            state = SavedState.model_validate_json(self._file(state_id).read_bytes())
        except FileNotFoundError:
            return "its file is missing"
        except OSError as e:
            return f"its file cannot be read: {e.strerror}"
        except ValidationError as e:
            return f"its file does not hold a saved state: {first_fault(e)}"
        if state.id != state_id:
            return f"its file holds the state with the id {state.id!r}"
        return state
