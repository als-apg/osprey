"""The feature as two logins use it: from a machine and an archive to the rows they see.

The real machine is a test control system on this host. Every request goes through a
real web terminal to the application's own process, which reads that machine through
OSPREY's connector and a small archive over HTTP.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest
from machine_state_app import (
    COMPARE_ROUTE,
    REFERENCE_ROUTE,
    STATE_ROUTE,
    STATES_ROUTE,
    STATUS_ROUTE,
    tools,
)
from machine_state_app.shapes import GROUPS

from osprey.audit.call import call_scope
from osprey_connectors_tests._soft_ioc import RecordSpec
from tests._live import wait_until
from tests.apps.machine_state._agent import CALL_ID, Session, agent_session, call, projected
from tests.apps.machine_state._backend import record
from tests.apps.machine_state._deployment import (
    EARLIER,
    LATER,
    PAST,
    Archive,
    Deployment,
    Terminal,
    archived,
    deployed,
)

# The terminals and the backend check each login's own credential here.
pytestmark = pytest.mark.no_auth_seam

Values = dict[str, float | int]

# --- the machine: two servers, each with numbers, switches and a reading --------------

SERVERS = ("A", "B")
#: Every channel's value at the start, which is also what the archive holds for ``PAST``.
START: Values = {
    f"TEST:{server}:{name}": value
    for server in SERVERS
    for name, value in {
        **{f"NUMBER{i}": 10.5 + i for i in range(6)},
        "LOOSE": 100.0,
        "COUNT": 5_000_000,
        **{f"SWITCH{i}": i % 2 for i in range(4)},
        "MODE": 1,
        "READING": 1.5,
    }.items()
}
#: What a person changes: five numbers and five switches.
CHANGED: Values = {
    "TEST:A:NUMBER0": 10.75,
    "TEST:B:NUMBER3": -13.5,
    "TEST:B:NUMBER5": 0.0,
    "TEST:B:COUNT": 5_000_001,
    "TEST:A:LOOSE": 102.0,
    "TEST:A:SWITCH0": 1,
    "TEST:A:SWITCH1": 0,
    "TEST:B:SWITCH2": 1,
    "TEST:B:SWITCH3": 0,
    "TEST:B:MODE": 2,
}
#: What moves without a setting being changed: one within its limit, and one reading.
MOVED: Values = {"TEST:B:LOOSE": 100.5, "TEST:A:READING": 7.25}


def _record(channel: str, value: float | int) -> RecordSpec:
    name = channel.rpartition(":")[2]
    fields = {"VAL": str(value), "PINI": "YES"}
    if name.startswith("SWITCH"):
        return RecordSpec(channel, "bo", {"ZNAM": "Off", "ONAM": "On", **fields})
    if name == "MODE":
        states = {"ZRVL": "0", "ONVL": "1", "TWVL": "2"}
        labels = {"ZRST": "Off", "ONST": "Slow", "TWST": "Fast"}
        return RecordSpec(channel, "mbbo", {**states, **labels, **fields})
    return RecordSpec(channel, "longout" if name == "COUNT" else "ao", fields)


def _entry(channel: str) -> dict[str, Any]:
    _, server, name = channel.split(":")
    entry: dict[str, Any] = {"channel": channel, "system": f"System {server}"}
    if name.startswith(("SWITCH", "MODE")):
        entry["kind"] = "switch"
    elif name == "READING":
        entry["kind"] = "reading"
    elif name == "LOOSE":
        entry["limit"] = {"absolute": 1.0}
    return entry


def _of(server: str) -> Values:
    return {channel: value for channel, value in START.items() if f":{server}:" in channel}


@pytest.fixture
def archive() -> Archive:
    return archived(START)


@pytest.fixture
def deployment(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    archive: Archive,
) -> Iterator[Deployment]:
    """Two logins that may write to the machine, or on the tier a test names."""
    root = tmp_path / "deployment"
    root.mkdir()
    with deployed(
        root,
        monkeypatch,
        projected=projected(),
        servers=[[_record(*each) for each in _of(server).items()] for server in SERVERS],
        listed=[_entry(channel) for channel in START],
        archive=archive,
        writes=getattr(request, "param", "allowed"),
    ) as running:
        yield running


@pytest.fixture
def alice(deployment: Deployment) -> Terminal:
    return deployment.terminals["alice"]


@pytest.fixture
def bob(deployment: Deployment) -> Terminal:
    return deployment.terminals["bob"]


# --- what a test does and sees --------------------------------------------------------


def _change(deployment: Deployment, values: Values) -> None:
    """Set *values* at the machine, past the application, and wait until it has them."""
    for channel, value in values.items():
        deployment.iocs[SERVERS.index(channel.split(":")[1])].shell(f"dbpf {channel} {value}")
    terminal = deployment.terminals["bob"]

    def arrived() -> bool:
        now = _cells(terminal.get(COMPARE_ROUTE, a=PAST, b="now"), "b")
        return all(now[channel]["value"] == value for channel, value in values.items())

    wait_until(arrived, timeout=60.0, what="the changed values at the machine")


def _cells(comparison: dict[str, Any], side: str) -> dict[str, dict[str, Any]]:
    return {row["channel"]: row[side] for row in comparison["rows"]}


def _values(comparison: dict[str, Any], result: str) -> dict[str, tuple[Any, Any]]:
    """Both values of each row with *result*, by channel."""
    return {
        row["channel"]: (row["a"]["value"], row["b"]["value"])
        for row in comparison["rows"]
        if row["result"] == result
    }


def _counts(comparison: dict[str, Any]) -> dict[str, int]:
    """The counts that are not zero."""
    return {group: count for group, count in comparison["counts"].items() if count}


def _save(terminal: Terminal, name: str = "Morning", **more: Any) -> str:
    """The side of a comparison that is the state *terminal*'s person saves."""
    saved = terminal.post(STATES_ROUTE, name=name, comment="", **more)
    assert saved["missing_count"] == 0
    return f"state:{saved['id']}"


# --- the comparison -------------------------------------------------------------------


def test_exactly_the_ten_changed_settings_are_listed(deployment: Deployment, bob: Terminal) -> None:
    before = _save(bob)
    for side in (before, PAST):
        unchanged = bob.get(COMPARE_ROUTE, a=side, b="now")
        assert _counts(unchanged) == {"same": len(START)}, side

    _change(deployment, CHANGED | MOVED)

    assert len(CHANGED) == 10
    expected = {channel: (START[channel], value) for channel, value in CHANGED.items()}
    for side in (before, PAST):
        comparison = bob.get(COMPARE_ROUTE, a=side, b="now")
        listed = {row["channel"] for row in comparison["rows"] if row["result"] == "different"}
        # The reading differs as well, and is counted apart from the settings.
        assert listed == {*CHANGED, "TEST:A:READING"}, side
        assert _values(comparison, "different") == {**expected, "TEST:A:READING": (1.5, 7.25)}
        assert _counts(comparison) == {
            "different": 10,
            "readings_different": 1,
            "same": len(START) - 11,
        }
    # Neither side is the machine, so what was changed since is in neither.
    assert _counts(bob.get(COMPARE_ROUTE, a=PAST, b=before)) == {"same": len(START)}
    # Every channel was something else at both, so it is the moment asked for that is read.
    for moment in (EARLIER, LATER):
        assert set(_counts(bob.get(COMPARE_ROUTE, a=moment, b=PAST))) == {
            "different",
            "readings_different",
        }, moment


def test_a_stopped_server_moves_only_its_own_channels(
    deployment: Deployment, alice: Terminal
) -> None:
    before = _save(alice)
    _change(deployment, {"TEST:A:NUMBER0": 11.0, "TEST:B:NUMBER0": 12.0})
    stopped = deployment.iocs[SERVERS.index("B")]
    stopped.kill()

    comparison = alice.get(COMPARE_ROUTE, a=before, b="now")

    now = _cells(comparison, "b")
    silent = {channel for channel, cell in now.items() if cell["missing"] is not None}
    assert silent == set(_of("B"))
    assert {now[channel]["missing"] for channel in silent} == {"no_answer"}
    assert {channel: now[channel]["value"] for channel in now.keys() - silent} == {
        **_of("A"),
        "TEST:A:NUMBER0": 11.0,
    }
    assert _values(comparison, "different") == {"TEST:A:NUMBER0": (10.5, 11.0)}
    assert _counts(comparison) == {
        "different": 1,
        "same": len(_of("A")) - 1,
        "no_answer": len(_of("B")),
    }

    stopped.start()  # with the values it started with the first time

    def back() -> bool:
        return "no_answer" not in _counts(alice.get(COMPARE_ROUTE, a=before, b="now"))

    wait_until(back, timeout=120.0, what="an answer from the server that came back")
    again = alice.get(COMPARE_ROUTE, a=before, b="now")
    assert _values(again, "different") == {"TEST:A:NUMBER0": (10.5, 11.0)}


# --- the logins -----------------------------------------------------------------------


def test_a_login_on_the_stand_in_reads_nothing(
    deployment: Deployment, archive: Archive, alice: Terminal, bob: Terminal
) -> None:
    # Saved from the archive, so that nothing has read the machine yet.
    saved = _save(alice, at=PAST.removeprefix("at:"))
    alice.post(REFERENCE_ROUTE, id=saved.removeprefix("state:"))
    files = {path.name: path.read_bytes() for path in deployment.states.iterdir()}
    record(deployment.control_tree, "standin", "bob")
    archive.asked.clear()

    refused = [
        bob.ask("GET", COMPARE_ROUTE, params={"a": PAST, "b": "now"}),
        bob.ask("GET", COMPARE_ROUTE, params={"a": saved, "b": "now"}),
        bob.ask("GET", COMPARE_ROUTE, params={"a": "reference", "b": PAST}),
        bob.ask("GET", STATES_ROUTE),
        bob.ask("GET", STATE_ROUTE, params={"id": saved.removeprefix("state:")}),
        bob.ask("POST", STATES_ROUTE, json={"name": "Evening", "comment": ""}),
        bob.ask(
            "POST",
            REFERENCE_ROUTE,
            json={"id": saved.removeprefix("state:"), "marked": False},
        ),
    ]

    assert {answer.status_code for answer in refused} == {403}
    [sentence] = {answer.json()["detail"] for answer in refused}
    assert "for the real machine only, and this login is on the stand-in" in sentence
    status = bob.get(STATUS_ROUTE)
    assert (status["available"], status["reason"]) == (False, sentence)
    assert status["reference"] is None
    # The connector is a child of the backend, and none was started.
    backend = psutil.Process(deployment.backend.pid)
    assert backend.children(recursive=True) == []
    assert archive.asked == []
    assert {path.name: path.read_bytes() for path in deployment.states.iterdir()} == files
    # It is the login that is refused, not the deployment.
    assert _counts(alice.get(COMPARE_ROUTE, a=saved, b="now")) == {"same": len(START)}
    assert backend.children(recursive=True)


def test_a_saved_state_is_everybodys_and_survives_a_restart(
    deployment: Deployment, alice: Terminal, bob: Terminal
) -> None:
    side = _save(alice)
    state_id = side.removeprefix("state:")
    bob.post(REFERENCE_ROUTE, id=state_id)

    def seen(terminal: Terminal) -> tuple[Any, Any]:
        return terminal.get(STATES_ROUTE), terminal.get(STATE_ROUTE, id=state_id)

    listed, held = seen(bob)
    [summary] = listed
    assert (summary["id"], summary["name"]) == (state_id, "Morning")
    assert (summary["saved_by"], summary["by_agent"], summary["reference"]) == (
        "alice",
        False,
        True,
    )
    assert (held["saved_by"], held["source"]) == ("alice", "live")
    assert {channel: saved["cell"]["value"] for channel, saved in held["channels"].items()} == START

    first = deployment.backend.pid
    deployment.backend.stop()
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{deployment.backend.url}/health")
    deployment.backend.start()

    assert deployment.backend.pid != first
    assert seen(bob) == seen(alice) == (listed, held)
    comparison = bob.get(COMPARE_ROUTE, a="reference", b="now")
    assert (comparison["a"]["saved_by"], comparison["a"]["marked_by"]) == ("alice", "bob")
    assert _counts(comparison) == {"same": len(START)}


# --- the agent ------------------------------------------------------------------------


@pytest.fixture
def agent(
    deployment: Deployment,
    alice: Terminal,
    hook_runner: Callable[..., Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Session]:
    """Alice's agent: its tools ask her terminal, with the credential it hands them."""
    monkeypatch.setattr(tools, "web_terminal_url", lambda: alice.url)
    monkeypatch.setattr(
        tools, "agent_panel_headers", lambda: {"authorization": f"Bearer {alice.panel_token}"}
    )
    with agent_session(hook_runner, deployment.config, tmp_path, monkeypatch) as opened:
        yield opened


# The tier on which the page itself cannot save.
@pytest.mark.parametrize("deployment", ["never"], indirect=True)
def test_the_agents_tools_give_the_rows_of_the_view(
    deployment: Deployment, archive: Archive, alice: Terminal, bob: Terminal, agent: Session
) -> None:
    _, confirmed = agent.asked(
        "machine_state_save", {"name": "Morning", "comment": "", "at": "now"}
    )
    with call_scope(CALL_ID, "conversation"):
        saved = call("machine_state_save", **confirmed)
    assert (saved["channel_count"], saved["missing_count"]) == (len(START), 0)
    [summary] = bob.get(STATES_ROUTE)
    assert (summary["saved_by"], summary["by_agent"]) == ("alice", True)

    del archive.samples["TEST:A:NUMBER1"]
    _change(deployment, CHANGED | MOVED)
    for side in (f"state:{saved['id']}", PAST):
        view = alice.get(COMPARE_ROUTE, a=side, b="now")
        # What it is given unless it asks for more: the settings that differ.
        assert {row["channel"] for row in _tool_rows(side)["different"]} == set(CHANGED)
        rows = _tool_rows(side, groups=list(GROUPS), max_rows=len(START))
        assert {group: len(found) for group, found in rows.items() if found} == _counts(view)
        assert {row["channel"]: row for found in rows.values() for row in found} == {
            row["channel"]: row for row in view["rows"]
        }
    assert _counts(view)["not_archived"] == 1


def _tool_rows(side: str, **more: Any) -> dict[str, list[dict[str, Any]]]:
    answer = call("machine_state_compare", a=side, b="now", **more)
    assert answer["rows_shown"] == answer["rows_total"]
    return answer["rows"]


# --- the size of a real list ----------------------------------------------------------


@pytest.mark.wallclock
def test_a_thousand_channels_are_compared_within_thirty_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    channels = {f"TEST:{i:04}": 0.5 + i for i in range(1000)}
    served = dict(list(channels.items())[:960])
    halves = [dict(list(served.items())[half::2]) for half in (0, 1)]
    with deployed(
        tmp_path,
        monkeypatch,
        projected=projected(),
        servers=[[_record(*each) for each in half.items()] for half in halves],
        listed=[{"channel": channel} for channel in channels],
        archive=archived(channels),
        as_shipped=True,
    ) as deployment:
        started = time.monotonic()
        # The first read: the backend has not started its connector yet.
        comparison = deployment.terminals["alice"].get(COMPARE_ROUTE, a=PAST, b="now")
        took = time.monotonic() - started

    now = _cells(comparison, "b")
    answered = {channel: cell["value"] for channel, cell in now.items() if not cell["missing"]}
    assert answered == served
    assert _counts(comparison) == {"same": 960, "no_answer": 40}
    assert took < 30.0, f"{took:.1f} s"
