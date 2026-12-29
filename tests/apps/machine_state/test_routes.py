"""The routes: who may ask, what is read for one answer, and what a refusal leaves undone."""

from __future__ import annotations

import asyncio
import fcntl
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from machine_state_app import (
    COMPARE_ROUTE,
    DELETE_ROUTE,
    REFERENCE_ROUTE,
    STATE_ROUTE,
    STATES_ROUTE,
    STATUS_ROUTE,
    routes,
    server,
)
from machine_state_app.compare import ListedChannel
from machine_state_app.record import RECORD_NAME
from machine_state_app.shapes import (
    Availability,
    Cell,
    Comparison,
    ListEntry,
    SavedState,
    Status,
    Summary,
)
from machine_state_app.store import STATE_DIRS_ENV

from osprey.apps.sdk import CALLER_HEADER, LAUNCH_TOKEN_HEADER
from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.utils.owner_header import OWNER_HEADER
from osprey_connectors.v2.record import parse_instant
from tests.apps.machine_state._backend import (
    AGENT,
    EIGHT,
    LISTED,
    LOGIN,
    UNNAMED_SECRET,
    Reader,
    files,
    lines,
    record,
    serve,
)

# Each client presents its own credential, as the terminal proxy does.
pytestmark = [
    pytest.mark.no_auth_seam,
    pytest.mark.usefixtures("container"),
]

ADDRESSES = [channel.entry.channel for channel in LISTED]


@pytest.fixture
def page(container: Path) -> Iterator[TestClient]:
    """The page of a login on the real machine."""
    record(container, "live")
    with serve() as client:
        yield client


def _refused(answer: Any, status: int) -> str:
    """The one sentence of a refusal."""
    assert answer.status_code == status, answer.text
    assert list(answer.json()) == ["detail"]
    detail = answer.json()["detail"]
    assert isinstance(detail, str)
    assert detail
    assert "\n" not in detail
    return detail


def _save(client: TestClient, name: str = "Morning", **body: Any) -> dict[str, Any]:
    answer = client.post(STATES_ROUTE, json={"name": name, "comment": "", **body})
    assert answer.status_code == 200, answer.text
    return answer.json()


def _compare(client: TestClient, a: str, b: str, *systems: str) -> Comparison:
    answer = client.get(COMPARE_ROUTE, params={"a": a, "b": b, "system": list(systems)})
    assert answer.status_code == 200, answer.text
    return Comparison.model_validate(answer.json())


# --- who may ask --------------------------------------------------------------

GATED = [
    ("GET", STATES_ROUTE, None),
    ("GET", f"{STATE_ROUTE}?id=x", None),
    ("GET", f"{COMPARE_ROUTE}?a=now&b=at:2026-01-05T08:00:00Z", None),
    ("POST", STATES_ROUTE, {"name": "Morning", "comment": ""}),
    ("POST", REFERENCE_ROUTE, {"id": "s1", "marked": False}),
    ("POST", DELETE_ROUTE, {"id": "x"}),
]


def test_the_backend_serves_the_contracts_routes_and_no_other(page: TestClient) -> None:
    paths = page.app.openapi()["paths"]  # type: ignore[attr-defined]
    served = {(method.upper(), path) for path, methods in paths.items() for method in methods}
    gated = {(method, path.partition("?")[0]) for method, path, _ in GATED}
    assert served == gated | {("GET", "/health"), ("GET", STATUS_ROUTE)}


@pytest.mark.parametrize(("method", "path", "body"), GATED)
def test_no_route_answers_a_login_that_is_not_on_the_real_machine(
    page: TestClient,
    tree: Path,
    live: Reader,
    past: Reader,
    states: Path,
    method: str,
    path: str,
    body: Any,
) -> None:
    # The same backend a moment ago served this login.
    assert page.get(STATES_ROUTE).status_code == 200
    record(tree, "standin")
    detail = _refused(page.request(method, path, json=body), 403)
    assert "this login is on the stand-in" in detail
    assert (live.asked, past.asked, files(states), lines(states)) == ([], [], [], [])


@pytest.mark.parametrize(("method", "path", "body"), GATED)
def test_the_gate_comes_before_everything_else_that_can_be_refused(
    page: TestClient, tree: Path, method: str, path: str, body: Any
) -> None:
    record(tree, "va")
    wrong = {**body, "extra": 1} if body else None
    answer = page.request(method, path.partition("?")[0], json=wrong, headers={CALLER_HEADER: ""})
    assert "this login is on the simulator" in _refused(answer, 403)


def test_a_person_the_request_names_itself_is_nobody(page: TestClient, states: Path) -> None:
    headers = {OPERATOR_SECRET_HEADER: UNNAMED_SECRET, OWNER_HEADER: LOGIN}
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": ""}, headers=headers)
    assert "names no login" in _refused(answer, 403)
    assert files(states) == []


@pytest.mark.parametrize(("path", "body"), [(p, b) for m, p, b in GATED if m == "POST"])
@pytest.mark.parametrize("mark", ["", "Agent", "person"])
def test_a_change_without_the_proxys_mark_is_refused(
    page: TestClient, live: Reader, states: Path, path: str, body: Any, mark: str
) -> None:
    answer = page.post(path, json=body, headers={CALLER_HEADER: mark})
    assert "whether the person or the agent" in _refused(answer, 403)
    del page.headers[CALLER_HEADER]
    _refused(page.post(path, json=body), 403)
    assert (live.asked, files(states), lines(states)) == ([], [], [])


def test_the_agent_saves_and_marks_without_a_launch_token(page: TestClient, states: Path) -> None:
    # A login that may not write gets none, and may still save through the agent.
    assert LAUNCH_TOKEN_HEADER not in page.headers
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": ""}, headers=AGENT)
    saved = Summary.model_validate(answer.json())
    assert (saved.saved_by, saved.by_agent) == (LOGIN, True)
    marked = page.post(REFERENCE_ROUTE, json={"id": saved.id}, headers=AGENT)
    assert marked.status_code == 204
    assert [(line["action"], line["person"], line["by_agent"]) for line in lines(states)] == [
        ("save", LOGIN, True),
        ("mark", LOGIN, True),
    ]


def test_the_agent_cannot_delete(page: TestClient, states: Path) -> None:
    saved = _save(page)
    answer = page.post(DELETE_ROUTE, json={"id": saved["id"]}, headers=AGENT)
    assert "agent cannot delete" in _refused(answer, 403)
    assert files(states) == [f"{saved['id']}.json"]


# --- the status ---------------------------------------------------------------


def _status(client: TestClient) -> Status:
    answer = client.get(STATUS_ROUTE)
    assert answer.status_code == 200, answer.text
    return Status.model_validate(answer.json())


def test_the_status_of_a_login_on_the_real_machine(
    page: TestClient, live: Reader, past: Reader
) -> None:
    saved = _save(page)
    page.post(REFERENCE_ROUTE, json={"id": saved["id"]})
    live.asked.clear()
    past.availability = Availability(available=False, reason="Past moments are not available.")
    status = _status(page)
    assert (status.available, status.reason) == (True, None)
    assert (status.channel_count, status.systems) == (3, ("Magnets", "Water"))
    assert status.archive == past.availability
    assert status.reference == Summary.model_validate({**saved, "reference": True})
    # It says what can be asked and reads nothing.
    assert (live.asked, past.asked) == ([], [])


def test_the_status_says_why_a_login_is_refused_and_shows_no_saved_state(
    page: TestClient, tree: Path
) -> None:
    page.post(REFERENCE_ROUTE, json={"id": _save(page)["id"]})
    record(tree, "standin")
    status = _status(page)
    assert not status.available
    assert status.reason is not None
    assert "this login is on the stand-in" in status.reason
    assert (status.channel_count, status.reference) == (3, None)


def test_a_store_that_cannot_be_read_is_said(
    page: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(STATE_DIRS_ENV)
    status = _status(page)
    assert not status.available
    assert status.reason is not None
    assert STATE_DIRS_ENV in status.reason
    assert _refused(page.get(STATES_ROUTE), 503) == status.reason


def test_a_facility_without_a_list(tree: Path, live: Reader, past: Reader, states: Path) -> None:
    record(tree, "live")
    with serve(()) as client:
        status = _status(client)
        assert (status.available, status.channel_count, status.systems) == (False, 0, ())
        assert status.reason is not None
        for answer in (
            client.post(STATES_ROUTE, json={"name": "Morning", "comment": ""}),
            client.get(COMPARE_ROUTE, params={"a": "now", "b": f"at:{EIGHT}"}),
        ):
            assert _refused(answer, 409) == status.reason
    assert (live.asked, past.asked, files(states)) == ([], [], [])


# --- saving -------------------------------------------------------------------


def test_a_save_of_now_reads_the_whole_list_in_that_request(
    page: TestClient, live: Reader, past: Reader
) -> None:
    before = datetime.now(UTC)
    for values, name in ((2.5, "First"), (2.6, "Second")):
        live.cells["TEST:FIELD"] = Cell(value=values, severity=0)
        saved = _save(page, name, comment="after the shutdown")
        state = SavedState.model_validate(page.get(STATE_ROUTE, params={"id": saved["id"]}).json())
        assert state.summary(reference=False) == Summary.model_validate(saved)
        assert (state.name, state.comment) == (name, "after the shutdown")
        assert (state.source, state.saved_by, state.by_agent) == ("live", LOGIN, False)
        assert before <= state.at <= state.saved_at <= datetime.now(UTC)
        assert list(state.channels) == ADDRESSES
        field = state.channels["TEST:FIELD"]
        assert (field.entry, field.unit) == (LISTED[0].entry, "A")
        assert field.cell == live.cells["TEST:FIELD"]
    assert live.asked == [ADDRESSES, ADDRESSES]
    assert past.asked == []
    assert [each["name"] for each in page.get(STATES_ROUTE).json()] == ["Second", "First"]


def test_now_is_when_the_last_channel_was_read(page: TestClient, live: Reader) -> None:
    live.takes = 0.02
    saved = Summary.model_validate(_save(page))
    assert live.ended is not None
    assert saved.at is not None
    assert saved.at >= live.ended
    found = _compare(page, f"at:{EIGHT}", "now")
    assert found.b.at >= live.ended


def test_a_save_of_a_past_moment_reads_the_archive_at_that_moment(
    page: TestClient, live: Reader, past: Reader
) -> None:
    past.cells["TEST:LOOSE"] = Cell(missing="not_archived")
    saved = _save(page, at="2026-01-05T09:00:00+01:00")
    assert (saved["at"], saved["source"], saved["missing_count"]) == (EIGHT, "archive", 1)
    assert (past.asked, past.moments) == ([ADDRESSES], [parse_instant(EIGHT)])
    assert live.asked == []


@pytest.mark.parametrize("at", [None, EIGHT])
def test_a_failed_source_saves_nothing(
    page: TestClient, live: Reader, past: Reader, states: Path, at: str | None
) -> None:
    source = past if at else live
    source.error = "None of the 3 channels answered: timeout"
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": "", "at": at})
    assert _refused(answer, 424) == source.error
    assert (files(states), lines(states)) == ([], [])


def test_a_moment_without_a_single_value_is_not_saved(
    page: TestClient, past: Reader, states: Path
) -> None:
    past.cells = {address: Cell(missing="no_value_then") for address in ADDRESSES}
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": "", "at": EIGHT})
    assert "None of the 3 channels has a value" in _refused(answer, 409)
    assert (files(states), lines(states)) == ([], [])


@pytest.mark.parametrize(
    ("extra", "named"),
    [
        ({"channels": {"TEST:FIELD": 5}}, "channels"),
        ({"values": [1]}, "values"),
        ({"saved_by": "bob"}, "saved_by"),
        ({"person": "bob"}, "person"),
        ({"by_agent": False}, "by_agent"),
        ({"source": "live"}, "source"),
        ({"at": "2026-01-05T08:00:00"}, "at"),
        ({"at": 5}, "at"),
        ({"name": ""}, "name"),
        ({"name": "two\nlines"}, "name"),
        ({"comment": None}, "comment"),
    ],
)
def test_a_save_states_a_name_a_comment_and_a_time_and_nothing_else(
    page: TestClient, live: Reader, states: Path, extra: dict[str, Any], named: str
) -> None:
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": "", **extra})
    assert f"`{named}`" in _refused(answer, 422)
    assert (live.asked, files(states), lines(states)) == ([], [], [])


@pytest.mark.parametrize("path", [REFERENCE_ROUTE, DELETE_ROUTE])
def test_a_mark_and_a_deletion_name_their_state_and_nothing_else(
    page: TestClient, states: Path, path: str
) -> None:
    saved = _save(page)["id"]
    before = lines(states)
    for body, named in (({"id": saved, "saved_by": "bob"}, "saved_by"), ({}, "id")):
        assert f"`{named}`" in _refused(page.post(path, json=body), 422)
    torn = page.post(path, content=b"{not json", headers={"Content-Type": "application/json"})
    assert _refused(torn, 422) == "The request is not JSON."
    assert (files(states), lines(states)) == ([f"{saved}.json"], before)


def test_a_name_in_use_is_refused(page: TestClient, states: Path) -> None:
    _save(page)
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": ""})
    assert "already named 'Morning'" in _refused(answer, 409)
    assert len(files(states)) == 1


# --- the reference and deleting -----------------------------------------------


def test_the_reference_is_marked_unmarked_and_deleted_by_the_person(
    page: TestClient, states: Path
) -> None:
    saved = _save(page)["id"]
    answer = page.post(REFERENCE_ROUTE, json={"id": saved})
    assert (answer.status_code, answer.content) == (204, b"")
    assert [each["reference"] for each in page.get(STATES_ROUTE).json()] == [True]
    assert "is the reference" in _refused(page.post(DELETE_ROUTE, json={"id": saved}), 409)

    answer = page.post(REFERENCE_ROUTE, json={"id": saved, "marked": False})
    assert (answer.status_code, answer.content) == (204, b"")
    answer = page.post(DELETE_ROUTE, json={"id": saved})
    assert (answer.status_code, answer.content) == (204, b"")
    assert page.get(STATES_ROUTE).json() == []
    assert [(line["action"], line["person"], line["by_agent"]) for line in lines(states)] == [
        ("save", LOGIN, False),
        ("mark", LOGIN, False),
        ("mark", LOGIN, False),
        ("delete", LOGIN, False),
    ]


def test_the_mark_is_taken_from_the_state_named_alone(page: TestClient) -> None:
    first, second = _save(page, "First")["id"], _save(page, "Second")["id"]
    for state in (first, second):
        assert page.post(REFERENCE_ROUTE, json={"id": state}).status_code == 204
    answer = page.post(REFERENCE_ROUTE, json={"id": first, "marked": False})
    assert _refused(answer, 409) == "This state is not the reference; 'Second' is marked now"
    # A request that names no state would take the mark from whichever has it.
    for body in ({"id": None}, {"id": None, "marked": False}, {"marked": False}):
        _refused(page.post(REFERENCE_ROUTE, json=body), 422)
    listed = page.get(STATES_ROUTE).json()
    assert [each["id"] for each in listed if each["reference"]] == [second]


def test_a_state_there_is_not(page: TestClient) -> None:
    for answer in (
        page.get(STATE_ROUTE, params={"id": "gone"}),
        page.get(COMPARE_ROUTE, params={"a": "state:gone", "b": "now"}),
        page.post(REFERENCE_ROUTE, json={"id": "gone"}),
        page.post(REFERENCE_ROUTE, json={"id": "gone", "marked": False}),
        page.post(DELETE_ROUTE, json={"id": "gone"}),
    ):
        assert "'gone'" in _refused(answer, 404)


# --- comparing ----------------------------------------------------------------


def test_the_reference_compared_with_now(page: TestClient, live: Reader, past: Reader) -> None:
    saved = _save(page, "Good beam")
    page.post(REFERENCE_ROUTE, json={"id": saved["id"]})
    live.cells["TEST:FIELD"] = Cell(value=4.0, severity=0)
    before = datetime.now(UTC)
    found = _compare(page, "reference", "now")
    assert (found.a.side, found.a.name, found.a.source) == ("reference", "Good beam", "live")
    assert (found.a.at, found.a.saved_by) == (parse_instant(saved["at"]), LOGIN)
    assert found.a.marked_by == LOGIN
    assert found.a.marked_at is not None
    assert parse_instant(saved["saved_at"]) <= found.a.marked_at <= before
    assert (found.b.side, found.b.source, found.b.name) == ("now", "live", None)
    assert before <= found.b.at <= datetime.now(UTC)
    assert found.systems is None
    assert (found.counts.different, found.counts.same) == (1, 2)
    assert (found.rows[0].channel, found.rows[0].change) == ("TEST:FIELD", 1.0)
    assert live.asked == [ADDRESSES, ADDRESSES]
    assert past.asked == []


def test_a_saved_state_compared_with_a_past_moment(page: TestClient) -> None:
    saved = _save(page)
    side = "at:2026-01-05T09:00:00+01:00"
    found = _compare(page, side, f"state:{saved['id']}")
    assert (found.a.side, found.a.at, found.a.source) == (side, parse_instant(EIGHT), "archive")
    assert (found.b.side, found.b.name) == (f"state:{saved['id']}", "Morning")
    assert (found.b.marked_by, found.b.marked_at) == (None, None)
    assert found.counts.different == 2


def test_a_comparison_of_some_systems_shows_only_their_channels(
    page: TestClient, live: Reader, past: Reader
) -> None:
    found = _compare(page, f"at:{EIGHT}", "now", "Water", "Magnets")
    assert found.systems == ("Water", "Magnets")
    assert [row.channel for row in found.rows] == ["TEST:FIELD", "TEST:VALVE"]
    # The whole list is read all the same: whether a source failed does not depend on
    # the systems chosen.
    assert live.asked == past.asked == [ADDRESSES]


@pytest.mark.parametrize(
    ("silent", "missing"), [("live", "no_answer"), ("past", "archive_unclear")]
)
def test_a_silent_system_compared_alone_has_rows_with_the_reason(
    page: TestClient, live: Reader, past: Reader, silent: str, missing: Any
) -> None:
    {"live": live, "past": past}[silent].cells["TEST:VALVE"] = Cell(missing=missing)
    found = _compare(page, f"at:{EIGHT}", "now", "Water")
    (row,) = found.rows
    assert (row.channel, row.result) == ("TEST:VALVE", "no_value")
    without, other = (row.b, row.a) if silent == "live" else (row.a, row.b)
    assert without == Cell(missing=missing)
    assert other == Cell(value=1, severity=0)


def test_a_system_no_channel_is_in_is_refused(page: TestClient) -> None:
    answer = page.get(COMPARE_ROUTE, params={"a": f"at:{EIGHT}", "b": "now", "system": "Rings"})
    assert "'Rings'" in _refused(answer, 422)


@pytest.mark.parametrize(
    ("a", "b"), [(f"at:{EIGHT}", "now"), ("at:2026-01-04T08:00:00Z", f"at:{EIGHT}")]
)
def test_the_two_sides_are_read_at_the_same_time(
    page: TestClient, live: Reader, past: Reader, a: str, b: str
) -> None:
    live.together = past.together = asyncio.Barrier(2)
    assert _compare(page, a, b).counts.same >= 1


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("at:{tomorrow}", "now"),
        ("now", "at:{tomorrow}"),
        (f"at:{EIGHT}", "at:{tomorrow}"),
        ("state:gone", "at:{tomorrow}"),
    ],
)
def test_a_side_in_the_future_is_refused_before_anything_is_read(
    page: TestClient, live: Reader, past: Reader, a: str, b: str
) -> None:
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    sides = {"a": a.format(tomorrow=tomorrow), "b": b.format(tomorrow=tomorrow)}
    answer = page.get(COMPARE_ROUTE, params=sides)
    assert f"{tomorrow} is in the future" in _refused(answer, 422)
    assert (live.asked, past.asked) == ([], [])


def test_a_save_of_the_future_is_refused_before_anything_is_read(
    page: TestClient, live: Reader, past: Reader, states: Path
) -> None:
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    answer = page.post(STATES_ROUTE, json={"name": "Morning", "comment": "", "at": tomorrow})
    assert f"{tomorrow} is in the future" in _refused(answer, 422)
    assert (live.asked, past.asked) == ([], [])
    assert (files(states), lines(states)) == ([], [])


def test_two_sides_now_are_refused(page: TestClient, live: Reader) -> None:
    answer = page.get(COMPARE_ROUTE, params={"a": "now", "b": "now"})
    assert "Both sides are now" in _refused(answer, 422)
    assert live.asked == []


def test_no_reference_is_marked(page: TestClient, live: Reader) -> None:
    _save(page)
    live.asked.clear()
    answer = page.get(COMPARE_ROUTE, params={"a": "reference", "b": "now"})
    assert _refused(answer, 409) == "no reference is marked; name a state or a time"
    # What the saved states refuse is found out before the machine is read.
    assert live.asked == []


@pytest.mark.parametrize(
    ("params", "named"),
    [
        ({"a": "now"}, "`b`"),
        ({"a": "yesterday", "b": "now"}, "'yesterday' is not a side"),
        ({"a": "state:../x", "b": "now"}, "not the id of a saved state"),
        ({"a": "at:2026-01-05T08:00:00", "b": "now"}, "states no UTC offset"),
        ({"a": f"at:{EIGHT}", "b": "now", "system": ""}, "`system"),
    ],
)
def test_a_side_that_is_none_is_refused_before_anything_is_read(
    page: TestClient, live: Reader, past: Reader, params: dict[str, str], named: str
) -> None:
    detail = _refused(page.get(COMPARE_ROUTE, params=params), 422)
    assert named in detail
    assert "Value error" not in detail
    assert (live.asked, past.asked) == ([], [])


@pytest.mark.parametrize("failing", ["live", "past"])
def test_a_source_that_fails_fails_the_comparison(
    page: TestClient, live: Reader, past: Reader, failing: str
) -> None:
    source = {"live": live, "past": past}[failing]
    source.error = "It could not be read: timeout"
    answer = page.get(COMPARE_ROUTE, params={"a": f"at:{EIGHT}", "b": "now"})
    assert _refused(answer, 424) == source.error


def test_a_fault_of_the_comparison_does_not_blame_the_request(
    page: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        Comparison.model_validate({})

    monkeypatch.setattr(routes, "compare", broken)
    answer = page.get(COMPARE_ROUTE, params={"a": f"at:{EIGHT}", "b": "now"})
    assert answer.status_code == 500


# --- the process --------------------------------------------------------------


def test_hundreds_of_channels_are_saved_and_compared(tree: Path, live: Reader) -> None:
    listed = tuple(
        ListedChannel(entry=ListEntry(channel=f"TEST:{n}", system="Ring"), name=None, unit="A")
        for n in range(800)
    )
    live.cells = {f"TEST:{n}": Cell(value=float(n), severity=0) for n in range(800)}
    record(tree, "live")
    with serve(listed) as client:
        saved = _save(client)
        found = _compare(client, f"state:{saved['id']}", "now")
    assert (len(found.rows), found.counts.same) == (800, 800)


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", f"{COMPARE_ROUTE}?a=state:gone&b=now", None),
        ("POST", STATES_ROUTE, {"name": "Morning", "comment": ""}),
    ],
)
def test_a_request_that_waits_for_the_saved_states_holds_up_no_other(
    page: TestClient,
    states: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: Any,
) -> None:
    at_the_store = threading.Event()
    store = routes._store

    def reached() -> Any:
        at_the_store.set()
        return store()

    monkeypatch.setattr(routes, "_store", reached)
    with (states / RECORD_NAME).open("a+") as held, ThreadPoolExecutor(1) as threads:
        fcntl.flock(held, fcntl.LOCK_EX)
        waiting = threads.submit(page.request, method, path, json=body)
        assert at_the_store.wait(5)
        assert page.get("/health").status_code == 200
        assert not waiting.done()
        fcntl.flock(held, fcntl.LOCK_UN)
        assert waiting.result().status_code in (200, 404)


def test_the_reader_is_closed_with_the_process(live: Reader) -> None:
    with serve():
        assert not live.closed
    assert live.closed


def test_the_process_serves_the_facilitys_list(monkeypatch: pytest.MonkeyPatch) -> None:
    given: list[Any] = []
    monkeypatch.setattr(server, "read_list", lambda: LISTED)
    monkeypatch.setattr(server, "create_app", lambda listed: given.append(listed))
    monkeypatch.setattr(server.uvicorn, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("OSPREY_APP_PORT", "1")
    server.main()
    assert given == [LISTED]
