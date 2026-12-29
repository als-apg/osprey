"""The saved states on disk: kept whole, listed all, changed one at a time, on record."""

from __future__ import annotations

import fcntl
import inspect
import json
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import pytest
from machine_state_app import record as record_module
from machine_state_app import store as store_module
from machine_state_app.record import StoreUnavailableError
from machine_state_app.shapes import (
    AbsoluteLimit,
    Cell,
    ListEntry,
    Missing,
    RelativeLimit,
    SavedChannel,
    SavedState,
    Summary,
)
from machine_state_app.store import (
    StateRefusedError,
    StateStore,
    UnknownStateError,
    state_directory,
)

from osprey_connectors.v2.record import parse_instant

NOON = parse_instant("2027-01-05T12:00:00.123456+00:00")
#: An id no state is ever given.
NO_ID = "0" * 32

CHANNELS = {
    "TEST:ONE": SavedChannel(
        entry=ListEntry(channel="TEST:ONE", system="Ring", limit=AbsoluteLimit(absolute=0.5)),
        unit="A",
        cell=Cell(value=1.5, at=NOON, severity=0),
    ),
    "TEST:TWO": SavedChannel(
        entry=ListEntry(channel="TEST:TWO", kind="reading"),
        unit=None,
        cell=Cell(missing="no_answer"),
    ),
}


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    return StateStore(tmp_path)


def _save(
    store: StateStore,
    name: str = "good",
    channels: Mapping[str, SavedChannel] = CHANNELS,
    **changes: Any,
) -> Summary:
    fields: dict[str, Any] = {
        "comment": "after the shutdown",
        "at": NOON,
        "source": "live",
        "person": "ann",
        "by_agent": False,
    }
    return store.save(name=name, channels=channels, **{**fields, **changes})


def _record(directory: Path) -> list[dict[str, Any]]:
    path = directory / "record.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.json"))


def _names(store: StateStore) -> list[str | None]:
    return [summary.name for summary in store.summaries()]


def _marked(store: StateStore) -> list[str]:
    return [summary.id for summary in store.summaries() if summary.reference]


def _full(*_: object, **__: object) -> None:
    raise OSError(28, "No space left on device")


# -- where ----------------------------------------------------------------


def test_the_states_are_kept_where_the_deployment_says(monkeypatch):
    monkeypatch.setenv("OSPREY_APP_STATE_DIRS", "/app/var/machine-state")
    assert state_directory() == Path("/app/var/machine-state")


@pytest.mark.parametrize("configured", [None, "", "var/machine-state"])
def test_without_a_state_directory_nothing_is_saved_elsewhere(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv("OSPREY_APP_STATE_DIRS", raising=False)
    else:
        monkeypatch.setenv("OSPREY_APP_STATE_DIRS", configured)
    with pytest.raises(StoreUnavailableError, match="OSPREY_APP_STATE_DIRS"):
        state_directory()


def test_a_directory_that_does_not_exist_is_not_an_empty_store(tmp_path):
    store = StateStore(tmp_path / "gone")
    for ask in (store.summaries, store.reference, lambda: _save(store)):
        with pytest.raises(StoreUnavailableError, match="No such file or directory"):
            ask()


# -- save and read --------------------------------------------------------


def test_a_saved_state_is_listed_and_read_back_whole(store, tmp_path):
    assert store.summaries() == ()
    before = datetime.now(UTC)
    saved = _save(store, "  good  ", at=NOON - timedelta(days=3), source="archive", by_agent=True)
    assert (saved.name, saved.comment, saved.source) == ("good", "after the shutdown", "archive")
    assert (saved.saved_by, saved.by_agent, saved.missing_count) == ("ann", True, 1)
    assert saved.at == NOON - timedelta(days=3)
    assert saved.saved_at is not None
    assert before <= saved.saved_at <= datetime.now(UTC)
    assert not saved.reference

    again = StateStore(tmp_path)  # the service starts again
    assert again.summaries() == (saved,)
    state = again.state(saved.id)
    assert state.summary(reference=False) == saved
    assert state.channels == CHANNELS
    assert list(state.channels) == list(CHANNELS)
    assert [path.name for path in _files(tmp_path)] == [f"{saved.id}.json"]


CELLS = {
    "integer": Cell(value=5000001, at=NOON, severity=0),
    "beyond 64 bits": Cell(value=2**70),
    "number": Cell(value=499643876.9, at=NOON, severity=1),
    "whole float": Cell(value=3.0),
    "single precision": Cell(value=0.10000000149011612),
    "smallest": Cell(value=5e-324),
    "largest": Cell(value=-1.7976931348623157e308),
    "option": Cell(value=1, label="On", at=NOON, severity=3),
    "text": Cell(value='two\nlines, "quotes", µ and \x00'),
    "empty text": Cell(value=""),
    "number as text": Cell(value="1.0"),
    "text that JSON lacks a number for": Cell(value="NaN"),
    **{reason: Cell(missing=reason) for reason in get_args(Missing)},
    "not_a_value with its time": Cell(missing="not_a_value", at=NOON, severity=2),
}


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_every_kind_of_cell_survives_a_reload(store, tmp_path, cell):
    channel = SavedChannel(entry=ListEntry(channel="TEST:ONE"), unit=None, cell=cell)
    saved = _save(store, channels={"TEST:ONE": channel})
    read = StateStore(tmp_path).state(saved.id).channels["TEST:ONE"].cell
    assert read == cell
    assert type(read.value) is type(cell.value)
    assert saved.missing_count == cell.absent


def test_every_kind_of_list_entry_survives_a_reload(store):
    entries = [
        ListEntry(channel="A"),
        ListEntry(channel="B", system="Ring", kind="switch"),
        ListEntry(channel="C", kind="reading", limit=RelativeLimit(relative=0.01)),
        ListEntry(channel="D", limit=AbsoluteLimit(absolute=5)),
    ]
    channels = {
        entry.channel: SavedChannel(entry=entry, unit="mm", cell=Cell(value=1)) for entry in entries
    }
    state = store.state(_save(store, channels=channels).id)
    assert [saved.entry for saved in state.channels.values()] == entries


def test_the_newest_state_is_listed_first(store):
    # The moment of the values does not decide: the first one saved has the latest.
    for days, name in enumerate(("first", "second", "third")):
        _save(store, name, at=NOON - timedelta(days=days))
    assert _names(store) == ["third", "second", "first"]


@pytest.mark.parametrize("unknown", [NO_ID, "", "../record", "x" * 65, "a/b", "good\n"])
def test_an_id_no_state_has_is_unknown(store, unknown):
    _save(store)
    for ask in (
        store.state,
        lambda each: store.mark_reference(each, person="ann", by_agent=False),
        lambda each: store.unmark_reference(each, person="ann", by_agent=False),
        lambda each: store.delete(each, person="ann"),
    ):
        with pytest.raises(UnknownStateError, match="no saved state"):
            ask(unknown)


# -- names ----------------------------------------------------------------


def test_a_name_in_use_is_refused_and_nothing_is_written(store, tmp_path):
    saved = _save(store)
    record, files = _record(tmp_path), _files(tmp_path)
    with pytest.raises(StateRefusedError, match="already named 'good'"):
        _save(store, " good ", person="bob")
    assert (_record(tmp_path), _files(tmp_path)) == (record, files)
    assert store.summaries() == (saved,)


def test_a_deleted_state_frees_its_name(store):
    first = _save(store)
    store.delete(first.id, person="ann")
    assert _save(store).id != first.id


# -- the reference --------------------------------------------------------


def test_the_last_mark_is_the_reference(store, tmp_path):
    first, second = _save(store, "first"), _save(store, "second")
    assert store.reference() is None
    store.mark_reference(first.id, person="bob", by_agent=False)
    store.mark_reference(second.id, person="carol", by_agent=True)

    store = StateStore(tmp_path)
    reference = store.reference()
    assert reference is not None
    assert reference.state == store.state(second.id)
    assert reference.marked_by == "carol"
    assert parse_instant(_record(tmp_path)[-1]["at"]) == reference.marked_at
    assert _marked(store) == [second.id]

    store.unmark_reference(second.id, person="bob", by_agent=False)
    assert store.reference() is None
    assert _marked(store) == []


def test_only_the_reference_loses_the_mark(store, tmp_path):
    first, second = _save(store, "first"), _save(store, "second")
    store.mark_reference(first.id, person="ann", by_agent=False)
    # Someone marks another state while the first is still shown as the reference.
    store.mark_reference(second.id, person="bob", by_agent=False)
    record = _record(tmp_path)
    with pytest.raises(StateRefusedError) as refused:
        store.unmark_reference(first.id, person="ann", by_agent=False)
    assert str(refused.value) == "This state is not the reference; 'second' is marked now"
    assert _record(tmp_path) == record
    assert _marked(store) == [second.id]

    store.unmark_reference(second.id, person="ann", by_agent=False)
    with pytest.raises(StateRefusedError) as refused:
        store.unmark_reference(second.id, person="ann", by_agent=False)
    assert str(refused.value) == "This state is not the reference; none is marked now"


def test_an_unusable_reference_can_lose_the_mark(store, tmp_path):
    first, second = _save(store, "first"), _save(store, "second")
    store.mark_reference(first.id, person="ann", by_agent=False)
    (tmp_path / f"{first.id}.json").write_text("{}")
    with pytest.raises(StateRefusedError, match="'first' is marked now"):
        store.unmark_reference(second.id, person="ann", by_agent=False)
    store.unmark_reference(first.id, person="ann", by_agent=False)
    assert _marked(store) == []


def test_a_mark_made_at_the_same_time_is_never_taken(store, tmp_path, monkeypatch):
    first, second = _save(store, "first"), _save(store, "second")
    store.mark_reference(first.id, person="ann", by_agent=False)

    # Bob marks the second state right after Ann's unmark has seen the first one marked.
    # He waits for her lock, or gets in wherever she does not hold it.
    ann = threading.get_ident()
    bob: list[Future[None]] = []
    waits = threading.Event()
    read_mark, lock = record_module._mark, fcntl.flock

    def mark_seen(lines: Any) -> Any:
        mark = read_mark(lines)
        if threading.get_ident() == ann and not bob:
            bob.append(pool.submit(store.mark_reference, second.id, person="bob", by_agent=False))
            bob[0].add_done_callback(lambda _: waits.set())
            assert waits.wait(10)
        return mark

    def flock(file: Any, how: int) -> None:
        if threading.get_ident() == ann and bob:
            bob[0].result(10)
        try:
            lock(file, how)
        except BlockingIOError:
            waits.set()
            raise

    with ThreadPoolExecutor(1) as pool, monkeypatch.context() as patch:
        patch.setattr(record_module, "_mark", mark_seen)
        patch.setattr(fcntl, "flock", flock)
        store.unmark_reference(first.id, person="ann", by_agent=False)
        bob[0].result(10)
    assert [(line["person"], line["id"]) for line in _record(tmp_path)[-2:]] == [
        ("ann", None),
        ("bob", second.id),
    ]
    assert _marked(store) == [second.id]


def test_the_reference_is_not_deleted(store, tmp_path):
    first, second = _save(store, "first"), _save(store, "second")
    store.mark_reference(first.id, person="ann", by_agent=False)
    record = _record(tmp_path)
    with pytest.raises(StateRefusedError, match="is the reference"):
        store.delete(first.id, person="ann")
    assert _record(tmp_path) == record
    assert store.state(first.id).name == "first"

    store.mark_reference(second.id, person="ann", by_agent=False)
    store.delete(first.id, person="ann")
    assert _names(store) == ["second"]


# -- nothing changes a state ----------------------------------------------


def test_no_operation_changes_a_saved_state(store, tmp_path):
    kept, other = _save(store, "kept"), _save(store, "other")
    [path] = [path for path in _files(tmp_path) if path.stem == kept.id]
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    store.mark_reference(kept.id, person="ann", by_agent=False)
    store.unmark_reference(kept.id, person="ann", by_agent=False)
    store.delete(other.id, person="ann")
    with pytest.raises(StateRefusedError):
        _save(store, "kept", comment="better")
    _save(store, "more")
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


def test_the_store_offers_no_way_to_change_a_state():
    offered = {
        name
        for name, _ in inspect.getmembers(StateStore, inspect.isfunction)
        if not name.startswith("_")
    }
    assert offered == {
        "summaries",
        "state",
        "reference",
        "save",
        "mark_reference",
        "unmark_reference",
        "delete",
    }


# -- the record -----------------------------------------------------------


def test_every_change_is_on_record_with_who_and_when(store, tmp_path):
    saved = _save(store, by_agent=True)
    store.mark_reference(saved.id, person="bob", by_agent=False)
    store.unmark_reference(saved.id, person="bob", by_agent=True)
    store.delete(saved.id, person="carol")
    record = _record(tmp_path)
    assert [
        (line["action"], line["id"], line["name"], line["person"], line["by_agent"])
        for line in record
    ] == [
        ("save", saved.id, "good", "ann", True),
        ("mark", saved.id, None, "bob", False),
        ("mark", None, None, "bob", True),
        ("delete", saved.id, None, "carol", False),
    ]
    times = [parse_instant(line["at"]) for line in record]
    assert times[0] == saved.saved_at
    assert times == sorted(times)
    assert _files(tmp_path) == []


def test_a_change_that_fails_is_not_on_record(store, tmp_path, monkeypatch):
    saved = _save(store)
    record = _record(tmp_path)
    monkeypatch.setattr(store_module, "atomic_replace", _full)
    monkeypatch.setattr(Path, "unlink", _full)
    with pytest.raises(StoreUnavailableError, match="No space left"):
        _save(store, "other")
    with pytest.raises(StoreUnavailableError, match="No space left"):
        store.delete(saved.id, person="ann")
    monkeypatch.undo()
    assert _record(tmp_path) == record
    assert store.summaries() == (saved,)


def test_no_change_is_made_when_it_cannot_be_recorded(store, tmp_path, monkeypatch):
    saved = _save(store)
    record = _record(tmp_path)
    monkeypatch.setattr(record_module.os, "fsync", _full)
    for change in (
        lambda: _save(store, "other"),
        lambda: store.delete(saved.id, person="ann"),
        lambda: store.mark_reference(saved.id, person="ann", by_agent=False),
    ):
        with pytest.raises(StoreUnavailableError, match="No space left"):
            change()
    monkeypatch.undo()
    assert _record(tmp_path) == record
    assert store.summaries() == (saved,)
    assert len(_files(tmp_path)) == 1


@pytest.mark.parametrize("newline_missing_only", [False, True])
def test_a_line_cut_short_by_a_crash_never_counted(store, tmp_path, newline_missing_only):
    first, second = _save(store, "first"), _save(store, "second")
    store.mark_reference(first.id, person="ann", by_agent=False)
    path = tmp_path / "record.jsonl"
    whole = path.read_bytes()
    line = whole.splitlines()[-1].replace(first.id.encode(), second.id.encode())
    path.write_bytes(whole + (line if newline_missing_only else line[:20]))

    assert _marked(store) == [first.id]
    store.delete(second.id, person="bob")
    assert path.read_bytes().startswith(whole)
    assert [line["action"] for line in _record(tmp_path)] == ["save", "save", "mark", "delete"]


def test_a_record_that_cannot_be_read_never_gives_an_older_reference(store, tmp_path):
    first = _save(store)
    store.mark_reference(first.id, person="ann", by_agent=False)
    path = tmp_path / "record.jsonl"
    whole = path.read_bytes() + b'{"action": "mark"}\n'
    path.write_bytes(whole)
    for ask in (
        store.reference,
        store.summaries,
        lambda: _save(store, "other"),
        lambda: store.unmark_reference(first.id, person="ann", by_agent=False),
    ):
        with pytest.raises(StoreUnavailableError, match=r"Line 3 of the record .*record\.jsonl"):
            ask()
    assert path.read_bytes() == whole


# -- a process killed between the line and the change ---------------------


class _Killed(BaseException):
    """Stands for the end of the process: nothing after it runs."""


def _killed(*_: object, **__: object) -> None:
    raise _Killed


def test_a_save_cut_off_after_its_line_is_listed_and_can_be_deleted(store, monkeypatch):
    monkeypatch.setattr(store_module, "atomic_replace", _killed)
    with pytest.raises(_Killed):
        _save(store)
    monkeypatch.undo()

    [summary] = store.summaries()
    assert (summary.name, summary.saved_by, summary.by_agent) == ("good", "ann", False)
    assert summary.unusable == "its file is missing"
    with pytest.raises(StateRefusedError, match="'good' is unusable: its file is missing"):
        store.state(summary.id)
    with pytest.raises(StateRefusedError, match="already named"):
        _save(store)
    store.delete(summary.id, person="ann")
    assert store.summaries() == ()
    _save(store)


def test_a_deletion_cut_off_after_its_line_can_be_repeated(store, monkeypatch):
    saved = _save(store)
    monkeypatch.setattr(Path, "unlink", _killed)
    with pytest.raises(_Killed):
        store.delete(saved.id, person="ann")
    monkeypatch.undo()

    assert store.summaries() == (saved,)
    store.delete(saved.id, person="ann")
    assert store.summaries() == ()


# -- unusable files -------------------------------------------------------


def _without_a_field(path: Path) -> None:
    state = json.loads(path.read_text())
    del state["channels"]
    path.write_text(json.dumps(state))


def _of_another_state(path: Path) -> None:
    path.write_text(path.read_text().replace(path.stem, NO_ID))


DAMAGE: dict[str, tuple[Callable[[Path], object], str]] = {
    "cut short": (lambda path: path.write_bytes(path.read_bytes()[:100]), "does not hold"),
    "empty": (lambda path: path.write_bytes(b""), "does not hold"),
    "not text": (lambda path: path.write_bytes(b"\xff\xfe\x00"), "does not hold"),
    "field missing": (_without_a_field, "channels: Field required"),
    "another state's": (_of_another_state, f"the id '{NO_ID}'"),
    "gone": (lambda path: path.unlink(), "is missing"),
}


@pytest.mark.parametrize(("damage", "reason"), DAMAGE.values(), ids=DAMAGE.keys())
def test_a_file_that_no_longer_loads_is_listed_as_unusable(store, tmp_path, damage, reason):
    damaged, other = _save(store, "damaged", person="bob"), _save(store, "other")
    damage(tmp_path / f"{damaged.id}.json")

    first, last = store.summaries()
    assert first == other
    assert reason in (last.unusable or "")
    # What the record says of it, and nothing only its file could say.
    assert last == Summary(
        id=damaged.id,
        name="damaged",
        saved_at=damaged.saved_at,
        saved_by="bob",
        by_agent=False,
        reference=False,
        unusable=last.unusable,
    )
    with pytest.raises(StateRefusedError, match="'damaged' is unusable"):
        store.state(damaged.id)
    with pytest.raises(StateRefusedError, match="'damaged' is unusable"):
        store.mark_reference(damaged.id, person="ann", by_agent=False)
    with pytest.raises(StateRefusedError, match="already named"):
        _save(store, "damaged")
    store.delete(damaged.id, person="ann")
    assert store.summaries() == (other,)


def test_a_file_that_cannot_be_opened_is_listed_as_unusable(store, tmp_path):
    (tmp_path / f"{NO_ID}.json").mkdir()  # and is not on record
    saved = _save(store)
    first, last = store.summaries()
    assert first == saved
    assert last == Summary(
        id=NO_ID, reference=False, unusable="its file cannot be read: Is a directory"
    )


def test_a_reference_that_no_longer_loads_is_said_and_not_replaced(store, tmp_path):
    first, second = _save(store, "first"), _save(store, "second")
    store.mark_reference(first.id, person="ann", by_agent=False)
    store.mark_reference(second.id, person="ann", by_agent=False)
    (tmp_path / f"{second.id}.json").write_text("{")
    assert _marked(store) == [second.id]
    with pytest.raises(StateRefusedError, match="'second' is unusable"):
        store.reference()
    with pytest.raises(StateRefusedError, match="is the reference"):
        store.delete(second.id, person="ann")


def test_other_files_in_the_directory_are_not_states(store, tmp_path):
    saved = _save(store)
    content = (tmp_path / f"{saved.id}.json").read_text()
    for name in ("my notes.json", f".{saved.id}.json.x1.tmp", f"{NO_ID}.yaml"):
        (tmp_path / name).write_text(content)
    assert store.summaries() == (saved,)


# -- one change at a time -------------------------------------------------


def _at_once(count: int, ask: Callable[[int], object]) -> list[object]:
    """What *ask* returned or raised for each number, all asked at the same time."""
    start = threading.Barrier(count)

    def each(number: int) -> object:
        start.wait()
        try:
            return ask(number)
        except StateRefusedError as e:
            return e

    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(each, range(count)))


def test_a_name_is_given_once_when_several_ask_at_once(tmp_path):
    outcomes = _at_once(8, lambda _: _save(StateStore(tmp_path)))
    [saved] = [outcome for outcome in outcomes if isinstance(outcome, Summary)]
    assert StateStore(tmp_path).summaries() == (saved,)
    assert [line["id"] for line in _record(tmp_path)] == [saved.id]


def test_no_line_is_lost_when_several_save_at_once(store, tmp_path):
    saved = _at_once(8, lambda number: _save(store, f"state {number}"))
    listed = store.summaries()
    assert set(listed) == set(saved)
    assert [line["id"] for line in reversed(_record(tmp_path))] == [each.id for each in listed]


def test_a_state_is_not_deleted_while_it_is_marked(store):
    for number in range(10):
        saved = _save(store, f"state {number}")

        def change(which: int, state_id: str = saved.id) -> None:
            if which:
                store.mark_reference(state_id, person="ann", by_agent=False)
            else:
                try:
                    store.delete(state_id, person="bob")
                except StateRefusedError:
                    assert _marked(store) == [state_id]

        try:
            _at_once(2, change)
        except UnknownStateError:  # deleted first, so never marked
            assert _marked(store) != [saved.id]
        if _marked(store) == [saved.id]:
            store.unmark_reference(saved.id, person="ann", by_agent=False)


def test_a_reader_never_sees_half_a_change(store):
    done = threading.Event()

    def change() -> None:
        try:
            for number in range(20):
                store.delete(_save(store, f"state {number}").id, person="ann")
        finally:
            done.set()

    with ThreadPoolExecutor(1) as pool:
        changing = pool.submit(change)
        while not done.is_set():
            assert [each.unusable for each in store.summaries() if each.unusable] == []
        changing.result()


def test_a_change_that_never_ends_refuses_the_next_instead_of_hanging_it(
    store, tmp_path, monkeypatch
):
    saved = _save(store)
    monkeypatch.setattr(record_module, "_LOCK_TIMEOUT_S", 0.05)
    with (tmp_path / "record.jsonl").open() as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        for ask in (store.summaries, lambda: _save(store, "other")):
            with pytest.raises(StoreUnavailableError, match="does not finish"):
                ask()
        fcntl.flock(held, fcntl.LOCK_SH)  # another reader hinders no reader
        assert store.summaries() == (saved,)
    _save(store, "other")


def test_a_state_of_hundreds_of_channels_is_kept_whole(store):
    channels = {
        f"TEST:{number}": SavedChannel(
            entry=ListEntry(channel=f"TEST:{number}", system=f"System {number % 7}"),
            unit="A",
            cell=Cell(value=number / 7, at=NOON, severity=0),
        )
        for number in range(700)
    }
    state = store.state(_save(store, channels=channels).id)
    assert isinstance(state, SavedState)
    assert list(state.channels.items()) == list(channels.items())
